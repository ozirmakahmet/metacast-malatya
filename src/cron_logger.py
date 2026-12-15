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


if __name__ == "__main__":
    run_hourly_logging()
