import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

TR_TZ = timezone(timedelta(hours=3))
DB_PATH = "data/metacast_logs.db"
LAT_ERHAC = 38.4312
LON_ERHAC = 38.0898


def to_finite_float(value):
    """Değeri sonlu float'a çevirir; eksik veya geçersiz değerleri None korur."""
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if np.isfinite(converted) else None


def init_db():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS validation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            mode TEXT,
            model_gust REAL,
            obs_gust REAL,
            delta_wind REAL,
            model_temp REAL,
            obs_temp REAL,
            delta_temp REAL,
            reliability_score REAL,
            active_hazards TEXT
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS user_feedback_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            submitted_at_utc TEXT NOT NULL,
            location_key TEXT,
            location_display_name TEXT,
            lat REAL,
            lon REAL,
            reported_event TEXT NOT NULL,
            model_predicted_event TEXT,
            model_predicted_risk_pct REAL,
            note TEXT
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS phase_diagnosis_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            location_key TEXT NOT NULL,
            predicted_phase TEXT,
            observed_phase TEXT,
            phase_match INTEGER,
            wet_bulb_c REAL,
            temp_850hpa_c REAL,
            freezing_level_m REAL,
            surface_temp_c REAL,
            cloud_cover_pct REAL,
            humidity_pct REAL,
            diagnosis_note TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def parse_metar_hazards(raw_ob: str) -> list[str]:
    """METAR ham metninden dolu, oraj ve tüm kar/karla karışık yağmur kodlarını çıkarır."""
    tokens = set(str(raw_ob or "").upper().split())
    hazards = []
    if tokens & {"GR", "+GR", "-GR", "GS", "+GS", "-GS", "SHGR", "SHGS"}:
        hazards.append("Dolu")
    if any("TS" in tok for tok in tokens):
        hazards.append("Oraj")
    if tokens & {"SN", "-SN", "+SN", "SHSN", "-SHSN", "+SHSN", "BLSN", "DRSN", "RASN", "SNRA", "-RASN", "+RASN"}:
        hazards.append("Kar")
    return hazards


def parse_metar_observed_phase(raw_ob: str) -> str:
    """METAR ham metninden GERÇEKTE gözlemlenen yağış fazını tek bir kategoriye indirger.
    Yalnızca METAR'ın kendi standart kodlarına dayanır; hiçbir değer tahmin edilmez."""
    tokens = set(str(raw_ob or "").upper().split())

    snow_mix_tokens = {"RASN", "SNRA", "-RASN", "+RASN", "-SNRA", "+SNRA"}
    snow_only_tokens = {"SN", "-SN", "+SN", "SHSN", "-SHSN", "+SHSN", "BLSN", "DRSN"}
    rain_tokens = {"RA", "-RA", "+RA", "SHRA", "-SHRA", "+SHRA", "DZ", "-DZ", "+DZ"}
    hail_tokens = {"GR", "+GR", "-GR", "GS", "+GS", "-GS", "SHGR", "SHGS"}

    if tokens & hail_tokens:
        return "Dolu"
    if tokens & snow_mix_tokens:
        return "Karla Karışık Yağmur"
    if tokens & snow_only_tokens:
        return "Kar"
    if tokens & rain_tokens:
        return "Yağmur"
    return "Yok"


def classify_predicted_phase(wet_bulb_c, temp_850hpa_c, freezing_level_m, precip_mm, station_elev_m=862.0):
    """app.py'deki ile aynı mantıkla, NWP verisinden beklenen yağış fazını sınıflandırır.
    Yağış yoksa (precip_mm çok düşükse) 'Yok' döner."""
    if precip_mm is None or precip_mm <= 0.05:
        return "Yok"
    if wet_bulb_c is None:
        return None
    if wet_bulb_c <= 0.5 or (temp_850hpa_c is not None and temp_850hpa_c <= -5.0 and freezing_level_m is not None and freezing_level_m <= (station_elev_m + 250)):
        return "Kar"
    if wet_bulb_c <= 1.8 and temp_850hpa_c is not None and temp_850hpa_c <= -3.0:
        return "Karla Karışık Yağmur"
    return "Yağmur"


def run_phase_diagnosis():
    """Erhaç için: NWP'nin o saatteki faz tahminini METAR'ın gerçek gözlemiyle karşılaştırır.
    Uyuşmazlık varsa, o anki tüm fiziksel değerlere bakarak olası nedeni açıklayan bir
    teşhis notu üretir. Hiçbir değer uydurulmaz; yalnızca mevcut sayısal verilerden
    kural tabanlı bir açıklama kurulur."""
    try:
        metar_resp = requests.get(
            "https://aviationweather.gov/api/data/metar?ids=LTAT&format=json",
            timeout=8,
        )
        metar_payload = metar_resp.json() if metar_resp.status_code == 200 else []
        if not (isinstance(metar_payload, list) and metar_payload):
            return
        raw_ob = metar_payload[0].get("rawOb", "")
        observed_phase = parse_metar_observed_phase(raw_ob)
    except Exception as error:
        print(f"[Faz Teşhisi] METAR alınamadı: {error}")
        return

    try:
        nwp_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": LAT_ERHAC,
                "longitude": LON_ERHAC,
                "hourly": [
                    "wet_bulb_temperature_2m",
                    "temperature_850hPa",
                    "freezing_level_height",
                    "precipitation",
                    "cloud_cover",
                    "relative_humidity_2m",
                    "temperature_2m",
                ],
                "models": "ecmwf_ifs",
                "forecast_days": 1,
                "timezone": "Europe/Istanbul",
            },
            timeout=10,
        )
        nwp_resp.raise_for_status()
        hourly = nwp_resp.json().get("hourly", {})
        if not hourly.get("time"):
            return
        now_hour = datetime.now(TR_TZ).hour
        idx = now_hour if now_hour < len(hourly["time"]) else len(hourly["time"]) - 1

        def _val(key):
            arr = hourly.get(key) or hourly.get(f"{key}_ecmwf_ifs")
            if arr is None:
                return None
            v = arr[idx]
            return float(v) if v is not None else None

        wet_bulb = _val("wet_bulb_temperature_2m")
        t850 = _val("temperature_850hPa")
        frz_level = _val("freezing_level_height")
        precip = _val("precipitation")
        cloud = _val("cloud_cover")
        humidity = _val("relative_humidity_2m")
        surf_temp = _val("temperature_2m")
    except Exception as error:
        print(f"[Faz Teşhisi] NWP verisi alınamadı: {error}")
        return

    predicted_phase = classify_predicted_phase(wet_bulb, t850, frz_level, precip)
    if predicted_phase is None:
        return

    phase_match = 1 if predicted_phase == observed_phase else 0
    diagnosis_note = None

    if phase_match == 0 and observed_phase != "Yok":
        reasons = []
        if predicted_phase == "Kar" and observed_phase in ("Yağmur", "Karla Karışık Yağmur"):
            if wet_bulb is not None and wet_bulb > -0.5:
                reasons.append(
                    f"Islak hazne sıcaklığı ({wet_bulb:.1f}°C) kar eşiğine yakın ama üzerindeydi; "
                    f"soğuma beklenen seviyeye tam yerleşememiş olabilir."
                )
            if t850 is not None and t850 > -5.0:
                reasons.append(f"850 hPa sıcaklığı ({t850:.1f}°C) kar için yeterince soğuk değildi.")
            if cloud is not None and cloud >= 70:
                reasons.append(f"Yüksek bulut örtüsü (%{cloud:.0f}) gece radyasyonel soğumayı engellemiş olabilir.")
            if not reasons:
                reasons.append("Mevcut değerlerle net bir fiziksel sebep tespit edilemedi.")
        elif predicted_phase == "Yağmur" and observed_phase in ("Kar", "Karla Karışık Yağmur"):
            if wet_bulb is not None and wet_bulb <= 1.8:
                reasons.append(
                    f"Islak hazne sıcaklığı ({wet_bulb:.1f}°C) tahmin edilenden daha düşük gerçekleşmiş; "
                    f"beklenenden fazla soğuma olmuş olabilir."
                )
            if not reasons:
                reasons.append("Mevcut değerlerle net bir fiziksel sebep tespit edilemedi.")
        else:
            reasons.append(f"Tahmin '{predicted_phase}' iken gerçekte '{observed_phase}' gözlemlendi.")
        diagnosis_note = " ".join(reasons)

    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO phase_diagnosis_log
            (timestamp_utc, location_key, predicted_phase, observed_phase, phase_match,
             wet_bulb_c, temp_850hpa_c, freezing_level_m, surface_temp_c, cloud_cover_pct,
             humidity_pct, diagnosis_note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "erhac",
                predicted_phase,
                observed_phase,
                phase_match,
                wet_bulb,
                t850,
                frz_level,
                surf_temp,
                cloud,
                humidity,
                diagnosis_note,
            ),
        )
        conn.commit()
        conn.close()
        if diagnosis_note:
            print(f"[Faz Teşhisi] UYUŞMAZLIK: tahmin={predicted_phase}, gerçek={observed_phase} | {diagnosis_note}")
        else:
            print(f"[Faz Teşhisi] Eşleşti: {predicted_phase}")
    except Exception as error:
        print(f"[Faz Teşhisi] Kayıt hatası: {error}")


def run_hourly_logging():
    init_db()

    # 0. Malatya genelindeki 24 MGM istasyonunu aynı SQLite veritabanına arşivle
    try:
        from mgm_observation_collector import fetch_and_archive

        mgm_summary = fetch_and_archive(Path(DB_PATH))
        if mgm_summary:
            print(
                f"MGM Arşiv: {mgm_summary['malatya_records']} istasyon tarandı, "
                f"{mgm_summary['inserted_observations']} yeni gözlem eklendi."
            )
    except Exception as error:
        print(f"MGM Arşiv Uyarısı: {error}")

    # 1. Canlı METAR gözlemi (Erhaç LTAT)
    obs_gust = None
    obs_temp = None
    hazards = []
    metar_received = False

    try:
        url_metar = "https://aviationweather.gov/api/data/metar?ids=LTAT&format=json"
        response = requests.get(url_metar, timeout=8)
        metar_payload = response.json() if response.status_code == 200 else []

        if isinstance(metar_payload, list) and metar_payload:
            metar_data = metar_payload[0]
            metar_received = True

            # METAR wgst knot cinsinden hamledir; sürekli rüzgâr (wspd) yerine ikame edilmez.
            gust_kt = to_finite_float(metar_data.get("wgst"))
            if gust_kt is not None:
                obs_gust = round(gust_kt * 1.852, 1)

            obs_temp = to_finite_float(metar_data.get("temp"))
            hazards = parse_metar_hazards(metar_data.get("rawOb", ""))

    except Exception as error:
        print(f"METAR Hatası: {error}")

    # 2. Sayısal NWP referans çıktısı (Open-Meteo)
    model_gust = None
    model_temp = None

    try:
        url_model = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": 38.4312,
            "longitude": 38.0898,
            "hourly": ["wind_gusts_10m", "temperature_2m"],
            "models": ["ecmwf_ifs", "gfs_seamless", "icon_seamless"],
            "forecast_days": 1,
            "timezone": "Europe/Istanbul",
        }
        response = requests.get(url_model, params=params, timeout=10)
        response.raise_for_status()
        hourly_data = response.json()["hourly"]
        model_df = pd.DataFrame(hourly_data)

        if not model_df.empty:
            current_hour = datetime.now(TR_TZ).hour
            now_index = current_hour if current_hour < len(model_df) else 0

            gust_columns = [
                "wind_gusts_10m_ecmwf_ifs",
                "wind_gusts_10m_gfs_seamless",
                "wind_gusts_10m_icon_seamless",
            ]

            if all(column in model_df.columns for column in gust_columns):
                gust_values = [
                    to_finite_float(model_df[column].iloc[now_index])
                    for column in gust_columns
                ]
                if all(value is not None for value in gust_values):
                    model_gust = round(sum(gust_values) / len(gust_values), 1)

            temp_column = "temperature_2m_ecmwf_ifs"
            if temp_column in model_df.columns:
                ecmwf_temp = to_finite_float(model_df[temp_column].iloc[now_index])
                if ecmwf_temp is not None:
                    model_temp = round(ecmwf_temp, 1)

    except Exception as error:
        print(f"Model Tahmin Hatası: {error}")

    # 3. Farklar: yalnızca her iki taraf da mevcutsa hesaplanır.
    delta_wind = (
        round(model_gust - obs_gust, 1)
        if model_gust is not None and obs_gust is not None
        else None
    )
    delta_temp = (
        round(model_temp - obs_temp, 1)
        if model_temp is not None and obs_temp is not None
        else None
    )

    reliability_score = None

    if hazards:
        hazards_text = ", ".join(hazards)
    elif metar_received:
        hazards_text = "METAR'da belirtilen tehlike kodu yok"
    else:
        hazards_text = "Gözlem verisi yok"

    # 4. Kaydı SQLite veritabanına yaz
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO validation_logs
        (timestamp, mode, model_gust, obs_gust, delta_wind,
         model_temp, obs_temp, delta_temp, reliability_score, active_hazards)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M:%S"),
            "Cron / GitHub Action",
            model_gust,
            obs_gust,
            delta_wind,
            model_temp,
            obs_temp,
            delta_temp,
            reliability_score,
            hazards_text,
        ),
    )
    conn.commit()

    cursor.execute("SELECT COUNT(*) FROM validation_logs WHERE obs_gust IS NOT NULL OR obs_temp IS NOT NULL")
    total_count = cursor.fetchone()[0]
    conn.close()

    print(
        f"[{datetime.now(TR_TZ)}] Kayıt tamamlandı. "
        f"METAR hamle: {obs_gust}; NWP hamle: {model_gust}; "
        f"gözlem sıcaklık: {obs_temp}; NWP sıcaklık: {model_temp}; "
        f"toplam geçerli LTAT gözlemi: {total_count}"
    )

    if total_count > 0 and total_count % 50 == 0:
        try:
            from train import retrain_from_logs

            success, message = retrain_from_logs(min_new_records=50)
            print(f"Otomatik Eğitim ({success}): {message}")
        except Exception as error:
            print(f"Yeniden eğitim hatası: {error}")

    # Erhaç için faz-doğruluk teşhisi (kar/yağmur/karla karışık tahmin hatalarını izler)
    try:
        run_phase_diagnosis()
    except Exception as error:
        print(f"Faz teşhisi genel hatası: {error}")


if __name__ == "__main__":
    run_hourly_logging()
