"""Saatlik çok katmanlı meteorolojik gözlem, doğrulama ve eğitim veri ambarı.

Görevleri:
1. MGM 24 istasyon canlı XML akışını ham olarak arşivler (`mgm_observation_collector`).
2. Erhaç (LTAT) canlı METAR gözlemini ve çoklu NWP + MetaCast ML tahminlerini
   `validation_logs` tablosunun TÜM sütunlarıyla kaydeder.
3. 16 aktif istasyonun tamamı için yüzey + üst atmosfer (850/700/500 hPa),
   alçak/orta/yüksek bulutluluk, sınır tabakası yüksekliği, CAPE/donma seviyesi
   ve gerçek MGM/METAR ölçümlerini `station_hourly_verification` tablosunda
   zaman-eşleşmeli olarak biriktirir.
4. Kısa vadeli (1-3 saat) tahminleri `short_range_verification_log` tablosuna
   yazar ve hedef saat geldiğinde gerçek gözlemle otomatik doğrular.
5. Erhaç için yağış fazı (kar/yağmur/karla karışık/dolu) teşhis motorunu çalıştırır.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from src.locations import ACTIVE_LOCATIONS, LocationConfig, all_active_location_keys
except ImportError:
    from locations import ACTIVE_LOCATIONS, LocationConfig, all_active_location_keys

TR_TZ = timezone(timedelta(hours=3))
DB_PATH = "data/metacast_logs.db"
ERHAC_LOC = ACTIVE_LOCATIONS["erhac"]
LAT_ERHAC = ERHAC_LOC.lat
LON_ERHAC = ERHAC_LOC.lon


def to_finite_float(value: Any) -> float | None:
    """Değeri sonlu float'a çevirir; eksik veya geçersiz değerleri None korur."""
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def parse_mgm_utc_timestamp(raw_ts: Any) -> datetime | None:
    """MGM XML YYMMDDHHmm alanını (LTAT METAR çapraz doğrulamasıyla kanıtlanmış UTC) çözer."""
    text = str(raw_ts or "").strip()
    if len(text) != 10 or not text.isdigit():
        return None
    try:
        dt = datetime.strptime(text, "%y%m%d%H%M").replace(tzinfo=timezone.utc)
        if 2020 <= dt.year <= 2036:
            return dt
    except ValueError:
        return None
    return None


def parse_mgm_clean_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """MGM ham XML alanlarından eksik sensör (-99/-999) korumalı ve birim doğrulanmış değer üretir.

    Not: LTAT METAR eşleştirmesiyle `ws` alanının m/s (sürekli rüzgâr) olduğu kanıtlanmıştır;
    km/s karşılığı `ws * 3.6` olarak hesaplanır. `press` ve `dew` alanları MGM akışında
    sabit 0 geldiği için geçerli ölçüm olarak kabul edilmez.
    """
    def _num(keys: tuple[str, ...], lo: float, hi: float) -> float | None:
        for k in keys:
            raw = fields.get(k)
            if raw is None:
                continue
            txt = str(raw).strip().replace(",", ".")
            if not txt or txt in {"-", "None", "null", "NA", "-99", "-99.0", "-999", "-999.0"}:
                continue
            try:
                val = float(txt)
            except ValueError:
                continue
            if math.isfinite(val) and lo <= val <= hi:
                return val
        return None

    temp_c = _num(("tmp", "sicaklik", "Sicaklik"), -45.0, 55.0)
    ws_mps = _num(("ws", "ruzgarHiz", "RuzgarHiz"), 0.0, 60.0)
    wind_kmh = round(ws_mps * 3.6, 1) if ws_mps is not None else None
    wind_dir = _num(("wd", "ruzgarYon", "RuzgarYon"), 0.0, 360.0)
    rh_pct = _num(("nem", "Nem", "humidity"), 1.0, 100.0)
    durum_txt = str(fields.get("Durum") or "").strip() or None

    return {
        "temp_c": temp_c,
        "wind_mps": ws_mps,
        "wind_kmh": wind_kmh,
        "wind_dir_deg": wind_dir,
        "rh_pct": rh_pct,
        "durum_raw": durum_txt,
    }


def init_db() -> None:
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
    existing_cols = {c[1] for c in cursor.execute("PRAGMA table_info(validation_logs)").fetchall()}
    for extra_col in (
        "mc_prob",
        "mc_temp",
        "mc_gust",
        "ecmwf_temp",
        "gfs_temp",
        "icon_temp",
        "ecmwf_gust",
        "gfs_gust",
        "icon_gust",
    ):
        if extra_col not in existing_cols:
            cursor.execute(f"ALTER TABLE validation_logs ADD COLUMN {extra_col} REAL")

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
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS station_hourly_verification (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            location_key TEXT NOT NULL,
            hour_utc TEXT NOT NULL,
            hour_tr TEXT NOT NULL,
            obs_source TEXT NOT NULL,
            obs_timestamp_utc TEXT,
            obs_temp_c REAL,
            obs_wind_kmh REAL,
            obs_gust_kmh REAL,
            obs_wind_dir_deg REAL,
            obs_rh_pct REAL,
            obs_phase TEXT,
            ecmwf_temp_c REAL,
            gfs_temp_c REAL,
            icon_temp_c REAL,
            ecmwf_wind_kmh REAL,
            gfs_wind_kmh REAL,
            icon_wind_kmh REAL,
            ecmwf_gust_kmh REAL,
            gfs_gust_kmh REAL,
            icon_gust_kmh REAL,
            ecmwf_precip_mm REAL,
            gfs_precip_mm REAL,
            icon_precip_mm REAL,
            dew_point_c REAL,
            wet_bulb_c REAL,
            rh_2m_pct REAL,
            surface_pressure_hpa REAL,
            wind_dir_deg REAL,
            temp_850hpa_c REAL,
            temp_700hpa_c REAL,
            temp_500hpa_c REAL,
            rh_850hpa_pct REAL,
            rh_700hpa_pct REAL,
            wind_850hpa_kmh REAL,
            cloud_cover_pct REAL,
            cloud_low_pct REAL,
            cloud_mid_pct REAL,
            cloud_high_pct REAL,
            boundary_layer_h_m REAL,
            freezing_level_m REAL,
            cape_jkg REAL,
            shortwave_rad_wm2 REAL,
            visibility_m REAL,
            mc_temp_c REAL,
            mc_wind_kmh REAL,
            mc_gust_kmh REAL,
            mc_precip_mm REAL,
            mc_risk_pct REAL,
            mc_predicted_event TEXT,
            recorded_at_utc TEXT NOT NULL,
            UNIQUE(location_key, hour_utc)
        )
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_station_hourly_loc_time
            ON station_hourly_verification (location_key, hour_utc)
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS short_range_verification_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            issued_hour_utc TEXT NOT NULL,
            target_hour_utc TEXT NOT NULL,
            horizon_hours INTEGER NOT NULL,
            location_key TEXT NOT NULL,
            pred_temp_c REAL,
            pred_wind_kmh REAL,
            pred_gust_kmh REAL,
            pred_precip_mm REAL,
            pred_event TEXT,
            pred_risk_pct REAL,
            actual_temp_c REAL,
            actual_wind_kmh REAL,
            actual_gust_kmh REAL,
            actual_phase TEXT,
            verified_at_utc TEXT,
            UNIQUE(location_key, issued_hour_utc, horizon_hours)
        )
        """
    )
    conn.commit()
    conn.close()


def parse_metar_hazards(raw_ob: str) -> list[str]:
    """METAR ham metninden dolu, oraj, sis ve tüm kar/karla karışık yağmur kodlarını çıkarır."""
    tokens = set(str(raw_ob or "").upper().split())
    hazards = []
    if tokens & {"GR", "+GR", "-GR", "GS", "+GS", "-GS", "SHGR", "SHGS"}:
        hazards.append("Dolu")
    if any("TS" in tok for tok in tokens):
        hazards.append("Oraj")
    if tokens & {"SN", "-SN", "+SN", "SHSN", "-SHSN", "+SHSN", "BLSN", "DRSN", "RASN", "SNRA", "-RASN", "+RASN"}:
        hazards.append("Kar")
    if tokens & {"FG", "FZFG", "BCFG", "PRFG"}:
        hazards.append("Sis")
    return hazards


def parse_metar_observed_phase(raw_ob: str) -> str:
    """METAR ham metninden GERÇEKTE gözlemlenen yağış/hadise fazını tek kategoriye indirger."""
    tokens = set(str(raw_ob or "").upper().split())

    snow_mix_tokens = {"RASN", "SNRA", "-RASN", "+RASN", "-SNRA", "+SNRA"}
    snow_only_tokens = {"SN", "-SN", "+SN", "SHSN", "-SHSN", "+SHSN", "BLSN", "DRSN"}
    rain_tokens = {"RA", "-RA", "+RA", "SHRA", "-SHRA", "+SHRA", "DZ", "-DZ", "+DZ"}
    hail_tokens = {"GR", "+GR", "-GR", "GS", "+GS", "-GS", "SHGR", "SHGS"}
    fog_tokens = {"FG", "FZFG"}

    if tokens & hail_tokens:
        return "Dolu"
    if tokens & snow_mix_tokens:
        return "Karla Karışık Yağmur"
    if tokens & snow_only_tokens:
        return "Kar"
    if tokens & rain_tokens:
        return "Yağmur"
    if tokens & fog_tokens:
        return "Sis"
    return "Yok"


def classify_predicted_phase(
    wet_bulb_c: float | None,
    temp_850hpa_c: float | None,
    freezing_level_m: float | None,
    precip_mm: float | None,
    station_elev_m: float = 862.0,
) -> str | None:
    """NWP dikey profil verisinden beklenen yağış fazını sınıflandırır."""
    if precip_mm is None or precip_mm <= 0.05:
        return "Yok"
    if wet_bulb_c is None:
        return None
    if wet_bulb_c <= 0.5 or (
        temp_850hpa_c is not None
        and temp_850hpa_c <= -5.0
        and freezing_level_m is not None
        and freezing_level_m <= (station_elev_m + 250.0)
    ):
        return "Kar"
    if wet_bulb_c <= 1.8 and temp_850hpa_c is not None and temp_850hpa_c <= -3.0:
        return "Karla Karışık Yağmur"
    return "Yağmur"


def fetch_latest_ltat_metar() -> dict[str, Any]:
    """Erhaç (LTAT) canlı METAR raporunu tüm fiziksel alanlarıyla çeker."""
    out: dict[str, Any] = {
        "received": False,
        "obs_time_utc": None,
        "temp_c": None,
        "dewp_c": None,
        "rh_pct": None,
        "wind_kmh": None,
        "gust_kmh": None,
        "wind_dir_deg": None,
        "hazards": [],
        "observed_phase": None,
        "raw_ob": "",
    }
    try:
        resp = requests.get(
            "https://aviationweather.gov/api/data/metar?ids=LTAT&format=json",
            timeout=10,
        )
        payload = resp.json() if resp.status_code == 200 else []
        if isinstance(payload, list) and payload:
            m = payload[0]
            out["received"] = True
            raw_ob = str(m.get("rawOb") or "")
            out["raw_ob"] = raw_ob
            out["temp_c"] = to_finite_float(m.get("temp"))
            out["dewp_c"] = to_finite_float(m.get("dewp"))
            wspd_kt = to_finite_float(m.get("wspd"))
            wgst_kt = to_finite_float(m.get("wgst"))
            if wspd_kt is not None:
                out["wind_kmh"] = round(wspd_kt * 1.852, 1)
            if wgst_kt is not None:
                out["gust_kmh"] = round(wgst_kt * 1.852, 1)
            wdir_val = to_finite_float(m.get("wdir"))
            if wdir_val is not None and 0.0 <= wdir_val <= 360.0:
                out["wind_dir_deg"] = wdir_val
            if out["temp_c"] is not None and out["dewp_c"] is not None:
                t_c, d_c = out["temp_c"], out["dewp_c"]
                rh = 100.0 * (
                    math.exp((17.625 * d_c) / (243.04 + d_c))
                    / math.exp((17.625 * t_c) / (243.04 + t_c))
                )
                out["rh_pct"] = round(max(2.0, min(100.0, rh)), 1)
            obs_epoch = m.get("obsTime")
            if isinstance(obs_epoch, (int, float)):
                out["obs_time_utc"] = datetime.fromtimestamp(int(obs_epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            elif m.get("reportTime"):
                out["obs_time_utc"] = str(m.get("reportTime"))
            out["hazards"] = parse_metar_hazards(raw_ob)
            out["observed_phase"] = parse_metar_observed_phase(raw_ob)
    except Exception as error:
        print(f"[METAR] LTAT alınamadı: {error}")
    return out


def load_latest_mgm_by_staind(now_utc: datetime, max_age_minutes: float = 90.0) -> dict[str, dict[str, Any]]:
    """SQLite `mgm_station_registry` içinden her istasyonun taze (<=90 dk) gerçek gözlemini okur."""
    if not os.path.exists(DB_PATH):
        return {}
    result: dict[str, dict[str, Any]] = {}
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            """
            SELECT feed_staind, latest_rasat_t_raw, latest_tarih_raw, last_seen_utc, latest_fields_json
            FROM mgm_station_registry
            WHERE feed_staind IS NOT NULL
            """
        ).fetchall()
        conn.close()
    except Exception:
        return {}

    for staind, rasat_raw, tarih_raw, last_seen_utc, fields_json in rows:
        feed_id = str(staind or "").strip()
        if not feed_id:
            continue
        try:
            fields = json.loads(fields_json) if fields_json else {}
        except Exception:
            continue
        obs_dt_utc = parse_mgm_utc_timestamp(rasat_raw) or parse_mgm_utc_timestamp(tarih_raw)
        if obs_dt_utc is not None:
            age_min = abs((now_utc - obs_dt_utc).total_seconds()) / 60.0
            if age_min > max_age_minutes:
                # Bayat sensör verisini yeni saat ölçümü gibi kaydetme
                continue
            obs_ts_str = obs_dt_utc.strftime("%Y-%m-%d %H:%M:%S")
        else:
            obs_ts_str = str(last_seen_utc or "")

        cleaned = parse_mgm_clean_fields(fields)
        cleaned["obs_time_utc"] = obs_ts_str
        result[feed_id] = cleaned
    return result


MULTI_LAYER_HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "wet_bulb_temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "precipitation",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "temperature_850hPa",
    "temperature_700hPa",
    "temperature_500hPa",
    "relative_humidity_850hPa",
    "relative_humidity_700hPa",
    "wind_speed_850hPa",
    "boundary_layer_height",
    "freezing_level_height",
    "cape",
    "lifted_index",
    "convective_inhibition",
    "soil_temperature_0cm",
    "shortwave_radiation",
    "visibility",
    "weather_code",
]


def fetch_nwp_for_location(loc: LocationConfig) -> pd.DataFrame | None:
    """Bir konum için 3 küresel modelin yüzey + üst atmosfer ve bulut katmanlarını çeker."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": loc.lat,
        "longitude": loc.lon,
        "hourly": MULTI_LAYER_HOURLY_VARS,
        "models": ["ecmwf_ifs", "gfs_seamless", "icon_seamless"],
        "past_days": 1,
        "forecast_days": 2,
        "timezone": "Europe/Istanbul",
    }
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                time.sleep(6 * (attempt + 1))
                continue
            resp.raise_for_status()
            hourly = resp.json().get("hourly", {})
            if not hourly or not hourly.get("time"):
                return None
            df = pd.DataFrame(hourly)
            df["time"] = pd.to_datetime(df["time"])
            return df
        except Exception as err:
            if attempt == 2:
                print(f"[NWP] {loc.display_name} veri hatası: {err}")
            time.sleep(2)
    return None


def _col_val(df: pd.DataFrame, idx: int, base: str, model_suffix: str = "ecmwf_ifs") -> float | None:
    for candidate in (f"{base}_{model_suffix}", base, f"{base}_gfs_seamless", f"{base}_icon_seamless"):
        if candidate in df.columns:
            return to_finite_float(df[candidate].iloc[idx])
    return None


def run_phase_diagnosis_from_state(metar_info: dict[str, Any], df_erhac: pd.DataFrame | None, now_idx: int) -> None:
    """Erhaç için METAR gerçek fazı ile NWP beklenen fazını karşılaştırır ve teşhis kaydeder."""
    if not metar_info.get("received") or df_erhac is None or df_erhac.empty:
        return

    observed_phase = metar_info.get("observed_phase") or "Yok"
    wet_bulb = _col_val(df_erhac, now_idx, "wet_bulb_temperature_2m")
    t850 = _col_val(df_erhac, now_idx, "temperature_850hPa")
    frz_level = _col_val(df_erhac, now_idx, "freezing_level_height")
    precip = _col_val(df_erhac, now_idx, "precipitation")
    cloud = _col_val(df_erhac, now_idx, "cloud_cover")
    cloud_low = _col_val(df_erhac, now_idx, "cloud_cover_low")
    humidity = _col_val(df_erhac, now_idx, "relative_humidity_2m")
    surf_temp = _col_val(df_erhac, now_idx, "temperature_2m")

    predicted_phase = classify_predicted_phase(wet_bulb, t850, frz_level, precip)
    if predicted_phase is None:
        return

    phase_match = 1 if predicted_phase == observed_phase else 0
    diagnosis_note = None

    if phase_match == 0 and (observed_phase != "Yok" or predicted_phase != "Yok"):
        reasons = []
        if predicted_phase == "Kar" and observed_phase in ("Yağmur", "Karla Karışık Yağmur"):
            if wet_bulb is not None and wet_bulb > -0.5:
                reasons.append(
                    f"Islak hazne sıcaklığı ({wet_bulb:.1f}°C) kar eşiğine yakın ama üzerindeydi; "
                    f"soğuma tam yerleşememiş olabilir."
                )
            if t850 is not None and t850 > -5.0:
                reasons.append(f"850 hPa sıcaklığı ({t850:.1f}°C) kar kristalizasyonu için sınırda kaldı.")
            if cloud_low is not None and cloud_low >= 70:
                reasons.append(f"Yoğun alçak bulut örtüsü (%{cloud_low:.0f}) yüzey soğumasını sınırladı.")
            elif cloud is not None and cloud >= 70:
                reasons.append(f"Yüksek bulut örtüsü (%{cloud:.0f}) gece radyasyonel soğumayı engelledi.")
        elif predicted_phase == "Yağmur" and observed_phase in ("Kar", "Karla Karışık Yağmur"):
            if wet_bulb is not None and wet_bulb <= 1.8:
                reasons.append(
                    f"Islak hazne sıcaklığı ({wet_bulb:.1f}°C) ve buharlaşma soğuması beklenenden güçlü gerçekleşti."
                )
        elif predicted_phase != "Yok" and observed_phase == "Yok":
            if humidity is not None and humidity < 65:
                reasons.append(
                    f"Alt katman bağıl nemi (%{humidity:.0f}) düşük kaldığı için yağış yere ulaşmadan buharlaşmış (virga) olabilir."
                )
        if not reasons:
            reasons.append(f"Tahmin '{predicted_phase}' iken gerçekte '{observed_phase}' gözlemlendi.")
        diagnosis_note = " ".join(reasons)

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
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
    except Exception as error:
        print(f"[Faz Teşhisi] Kayıt hatası: {error}")


def run_hourly_logging() -> None:
    init_db()

    now_utc = datetime.now(timezone.utc)
    now_tr = now_utc.astimezone(TR_TZ)
    hour_utc_str = now_utc.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%d %H:00:00")
    hour_tr_naive = now_tr.replace(tzinfo=None, minute=0, second=0, microsecond=0)
    hour_tr_str = hour_tr_naive.strftime("%Y-%m-%d %H:00:00")

    # 0. Malatya genelindeki 24 MGM istasyonunu arşivle
    try:
        from mgm_observation_collector import fetch_and_archive

        mgm_summary = fetch_and_archive(Path(DB_PATH))
        if mgm_summary:
            print(
                f"[MGM Arşiv] {mgm_summary['malatya_records']} istasyon tarandı, "
                f"{mgm_summary['inserted_observations']} yeni gözlem eklendi."
            )
    except Exception as error:
        print(f"[MGM Arşiv] Uyarı: {error}")

    # 1. Canlı yer gözlemlerini (LTAT METAR + MGM istasyonları) hazırla
    metar_info = fetch_latest_ltat_metar()
    mgm_latest_map = load_latest_mgm_by_staind(now_utc, max_age_minutes=90.0)

    # ML motoru mevcutsa yükle (yoksa güvenli geriye dönük yedekle devam et)
    ml_predict_fn = None
    try:
        from src.ml_engine import predict_location_hourly

        ml_predict_fn = predict_location_hourly
    except Exception:
        try:
            from ml_engine import predict_location_hourly

            ml_predict_fn = predict_location_hourly
        except Exception as ml_import_err:
            print(f"[ML Engine] Yedek modda çalışılıyor: {ml_import_err}")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    df_erhac_cached: pd.DataFrame | None = None
    erhac_now_idx: int = 0
    erhac_ml_res: dict[str, Any] | None = None

    verified_stations_logged = 0
    for loc_key in all_active_location_keys():
        loc = ACTIVE_LOCATIONS[loc_key]
        df_loc = fetch_nwp_for_location(loc)
        if df_loc is None or df_loc.empty:
            continue

        matches = df_loc.index[df_loc["time"] == hour_tr_naive].tolist()
        now_idx = int(matches[0]) if matches else int((df_loc["time"] - hour_tr_naive).abs().idxmin())

        ml_res = None
        if ml_predict_fn is not None:
            try:
                ml_res = ml_predict_fn(df_loc, loc.key, exact_point_mode=False)
            except Exception as ml_err:
                print(f"[ML Engine] {loc.key} tahmin uyarısı: {ml_err}")

        if loc.key == "erhac":
            df_erhac_cached = df_loc
            erhac_now_idx = now_idx
            erhac_ml_res = ml_res

        # Yer gözlemi eşleştirmesi (yalnızca bu konuma ait kaynak!)
        if loc.ground_truth_source == "metar":
            obs_src = "metar"
            obs_ts = metar_info.get("obs_time_utc")
            obs_t = metar_info.get("temp_c")
            obs_w = metar_info.get("wind_kmh")
            obs_g = metar_info.get("gust_kmh")
            obs_wd = metar_info.get("wind_dir_deg")
            obs_rh = metar_info.get("rh_pct")
            obs_ph = metar_info.get("observed_phase")
        else:
            obs_src = "mgm"
            m_obs = mgm_latest_map.get(str(loc.mgm_feed_staind or "").strip(), {})
            obs_ts = m_obs.get("obs_time_utc")
            obs_t = m_obs.get("temp_c")
            obs_w = m_obs.get("wind_kmh")
            obs_g = None  # MGM XML hamle (gust) yayımlamaz; sahte değer yazılmaz
            obs_wd = m_obs.get("wind_dir_deg")
            obs_rh = m_obs.get("rh_pct")
            obs_ph = m_obs.get("durum_raw")

        ec_t = _col_val(df_loc, now_idx, "temperature_2m", "ecmwf_ifs")
        gf_t = _col_val(df_loc, now_idx, "temperature_2m", "gfs_seamless")
        ic_t = _col_val(df_loc, now_idx, "temperature_2m", "icon_seamless")

        ec_w = _col_val(df_loc, now_idx, "wind_speed_10m", "ecmwf_ifs")
        gf_w = _col_val(df_loc, now_idx, "wind_speed_10m", "gfs_seamless")
        ic_w = _col_val(df_loc, now_idx, "wind_speed_10m", "icon_seamless")

        ec_g = _col_val(df_loc, now_idx, "wind_gusts_10m", "ecmwf_ifs")
        gf_g = _col_val(df_loc, now_idx, "wind_gusts_10m", "gfs_seamless")
        ic_g = _col_val(df_loc, now_idx, "wind_gusts_10m", "icon_seamless")

        ec_p = _col_val(df_loc, now_idx, "precipitation", "ecmwf_ifs")
        gf_p = _col_val(df_loc, now_idx, "precipitation", "gfs_seamless")
        ic_p = _col_val(df_loc, now_idx, "precipitation", "icon_seamless")

        mc_t = float(ml_res["temp_c"][now_idx]) if (ml_res and len(ml_res["temp_c"]) > now_idx) else ec_t
        mc_w = float(ml_res["wind_kmh"][now_idx]) if (ml_res and len(ml_res["wind_kmh"]) > now_idx) else ec_w
        mc_g = float(ml_res["gust_kmh"][now_idx]) if (ml_res and len(ml_res["gust_kmh"]) > now_idx) else ec_g
        mc_p = float(ml_res["precip_mm"][now_idx]) if (ml_res and len(ml_res["precip_mm"]) > now_idx) else ec_p
        mc_r = float(ml_res["risk_pct"][now_idx]) if (ml_res and len(ml_res["risk_pct"]) > now_idx) else None
        mc_ev = str(ml_res["event_labels"][now_idx]) if (ml_res and len(ml_res["event_labels"]) > now_idx) else None

        cursor.execute(
            """
            INSERT INTO station_hourly_verification (
                location_key, hour_utc, hour_tr, obs_source, obs_timestamp_utc,
                obs_temp_c, obs_wind_kmh, obs_gust_kmh, obs_wind_dir_deg, obs_rh_pct, obs_phase,
                ecmwf_temp_c, gfs_temp_c, icon_temp_c,
                ecmwf_wind_kmh, gfs_wind_kmh, icon_wind_kmh,
                ecmwf_gust_kmh, gfs_gust_kmh, icon_gust_kmh,
                ecmwf_precip_mm, gfs_precip_mm, icon_precip_mm,
                dew_point_c, wet_bulb_c, rh_2m_pct, surface_pressure_hpa, wind_dir_deg,
                temp_850hpa_c, temp_700hpa_c, temp_500hpa_c,
                rh_850hpa_pct, rh_700hpa_pct, wind_850hpa_kmh,
                cloud_cover_pct, cloud_low_pct, cloud_mid_pct, cloud_high_pct,
                boundary_layer_h_m, freezing_level_m, cape_jkg, shortwave_rad_wm2, visibility_m,
                mc_temp_c, mc_wind_kmh, mc_gust_kmh, mc_precip_mm, mc_risk_pct, mc_predicted_event,
                recorded_at_utc
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?
            )
            ON CONFLICT(location_key, hour_utc) DO UPDATE SET
                obs_timestamp_utc = COALESCE(excluded.obs_timestamp_utc, station_hourly_verification.obs_timestamp_utc),
                obs_temp_c = COALESCE(excluded.obs_temp_c, station_hourly_verification.obs_temp_c),
                obs_wind_kmh = COALESCE(excluded.obs_wind_kmh, station_hourly_verification.obs_wind_kmh),
                obs_gust_kmh = COALESCE(excluded.obs_gust_kmh, station_hourly_verification.obs_gust_kmh),
                obs_wind_dir_deg = COALESCE(excluded.obs_wind_dir_deg, station_hourly_verification.obs_wind_dir_deg),
                obs_rh_pct = COALESCE(excluded.obs_rh_pct, station_hourly_verification.obs_rh_pct),
                obs_phase = COALESCE(excluded.obs_phase, station_hourly_verification.obs_phase),
                mc_temp_c = COALESCE(excluded.mc_temp_c, station_hourly_verification.mc_temp_c),
                mc_wind_kmh = COALESCE(excluded.mc_wind_kmh, station_hourly_verification.mc_wind_kmh),
                mc_gust_kmh = COALESCE(excluded.mc_gust_kmh, station_hourly_verification.mc_gust_kmh),
                mc_precip_mm = COALESCE(excluded.mc_precip_mm, station_hourly_verification.mc_precip_mm),
                mc_risk_pct = COALESCE(excluded.mc_risk_pct, station_hourly_verification.mc_risk_pct),
                mc_predicted_event = COALESCE(excluded.mc_predicted_event, station_hourly_verification.mc_predicted_event),
                recorded_at_utc = excluded.recorded_at_utc
            """,
            (
                loc.key,
                hour_utc_str,
                hour_tr_str,
                obs_src,
                obs_ts,
                obs_t,
                obs_w,
                obs_g,
                obs_wd,
                obs_rh,
                obs_ph,
                ec_t,
                gf_t,
                ic_t,
                ec_w,
                gf_w,
                ic_w,
                ec_g,
                gf_g,
                ic_g,
                ec_p,
                gf_p,
                ic_p,
                _col_val(df_loc, now_idx, "dew_point_2m"),
                _col_val(df_loc, now_idx, "wet_bulb_temperature_2m"),
                _col_val(df_loc, now_idx, "relative_humidity_2m"),
                _col_val(df_loc, now_idx, "surface_pressure"),
                _col_val(df_loc, now_idx, "wind_direction_10m"),
                _col_val(df_loc, now_idx, "temperature_850hPa"),
                _col_val(df_loc, now_idx, "temperature_700hPa"),
                _col_val(df_loc, now_idx, "temperature_500hPa"),
                _col_val(df_loc, now_idx, "relative_humidity_850hPa"),
                _col_val(df_loc, now_idx, "relative_humidity_700hPa"),
                _col_val(df_loc, now_idx, "wind_speed_850hPa"),
                _col_val(df_loc, now_idx, "cloud_cover"),
                _col_val(df_loc, now_idx, "cloud_cover_low"),
                _col_val(df_loc, now_idx, "cloud_cover_mid"),
                _col_val(df_loc, now_idx, "cloud_cover_high"),
                _col_val(df_loc, now_idx, "boundary_layer_height"),
                _col_val(df_loc, now_idx, "freezing_level_height"),
                _col_val(df_loc, now_idx, "cape"),
                _col_val(df_loc, now_idx, "shortwave_radiation"),
                _col_val(df_loc, now_idx, "visibility"),
                round(mc_t, 2) if mc_t is not None else None,
                round(mc_w, 2) if mc_w is not None else None,
                round(mc_g, 2) if mc_g is not None else None,
                round(mc_p, 2) if mc_p is not None else None,
                round(mc_r, 2) if mc_r is not None else None,
                mc_ev,
                now_utc.strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        verified_stations_logged += 1

        # Geçmiş saatlerde bu hedef saat için verilmiş 1-3s kısa vadeli tahminleri gerçek gözlemle doğrula
        if obs_t is not None or obs_w is not None:
            cursor.execute(
                """
                UPDATE short_range_verification_log
                SET actual_temp_c = COALESCE(?, actual_temp_c),
                    actual_wind_kmh = COALESCE(?, actual_wind_kmh),
                    actual_gust_kmh = COALESCE(?, actual_gust_kmh),
                    actual_phase = COALESCE(?, actual_phase),
                    verified_at_utc = ?
                WHERE location_key = ? AND target_hour_utc = ?
                """,
                (
                    obs_t,
                    obs_w,
                    obs_g,
                    obs_ph,
                    now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                    loc.key,
                    hour_utc_str,
                ),
            )

        # Önümüzdeki +1, +2, +3 saat için kısa vadeli tahminleri kaydet
        if ml_res is not None:
            for h_step in (1, 2, 3):
                f_idx = now_idx + h_step
                if f_idx >= len(df_loc):
                    continue
                target_utc = (
                    now_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=h_step)
                ).strftime("%Y-%m-%d %H:00:00")
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO short_range_verification_log (
                        issued_hour_utc, target_hour_utc, horizon_hours, location_key,
                        pred_temp_c, pred_wind_kmh, pred_gust_kmh, pred_precip_mm,
                        pred_event, pred_risk_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        hour_utc_str,
                        target_utc,
                        h_step,
                        loc.key,
                        round(float(ml_res["temp_c"][f_idx]), 2),
                        round(float(ml_res["wind_kmh"][f_idx]), 2),
                        round(float(ml_res["gust_kmh"][f_idx]), 2),
                        round(float(ml_res["precip_mm"][f_idx]), 2),
                        str(ml_res["event_labels"][f_idx]),
                        round(float(ml_res["risk_pct"][f_idx]), 2),
                    ),
                )
        time.sleep(0.35)

    # 2. Geriye dönük uyumlu Erhaç `validation_logs` kaydı (TÜM 19 sütun dolu!)
    obs_gust = metar_info.get("gust_kmh")
    obs_temp = metar_info.get("temp_c")
    hazards = metar_info.get("hazards") or []
    metar_received = bool(metar_info.get("received"))

    ecmwf_t = gfs_t = icon_t = None
    ecmwf_g = gfs_g = icon_g = None
    mc_temp_val = mc_gust_val = mc_prob_val = None

    if df_erhac_cached is not None and not df_erhac_cached.empty:
        ecmwf_t = _col_val(df_erhac_cached, erhac_now_idx, "temperature_2m", "ecmwf_ifs")
        gfs_t = _col_val(df_erhac_cached, erhac_now_idx, "temperature_2m", "gfs_seamless")
        icon_t = _col_val(df_erhac_cached, erhac_now_idx, "temperature_2m", "icon_seamless")
        ecmwf_g = _col_val(df_erhac_cached, erhac_now_idx, "wind_gusts_10m", "ecmwf_ifs")
        gfs_g = _col_val(df_erhac_cached, erhac_now_idx, "wind_gusts_10m", "gfs_seamless")
        icon_g = _col_val(df_erhac_cached, erhac_now_idx, "wind_gusts_10m", "icon_seamless")

        valid_g = [v for v in (ecmwf_g, gfs_g, icon_g) if v is not None]
        nwp_mean_g = round(sum(valid_g) / len(valid_g), 1) if valid_g else None
        if erhac_ml_res is not None and len(erhac_ml_res["temp_c"]) > erhac_now_idx:
            mc_temp_val = round(float(erhac_ml_res["temp_c"][erhac_now_idx]), 1)
            mc_gust_val = round(float(erhac_ml_res["gust_kmh"][erhac_now_idx]), 1)
            mc_prob_val = round(float(erhac_ml_res["risk_pct"][erhac_now_idx]), 1)
        else:
            mc_temp_val = round(ecmwf_t, 1) if ecmwf_t is not None else None
            mc_gust_val = nwp_mean_g
    else:
        nwp_mean_g = None

    model_gust_legacy = mc_gust_val if mc_gust_val is not None else nwp_mean_g
    model_temp_legacy = mc_temp_val if mc_temp_val is not None else ecmwf_t

    delta_wind = (
        round(model_gust_legacy - obs_gust, 1)
        if model_gust_legacy is not None and obs_gust is not None
        else None
    )
    delta_temp = (
        round(model_temp_legacy - obs_temp, 1)
        if model_temp_legacy is not None and obs_temp is not None
        else None
    )

    if hazards:
        hazards_text = ", ".join(hazards)
    elif metar_received:
        hazards_text = "METAR'da belirtilen tehlike kodu yok"
    else:
        hazards_text = "Gözlem verisi yok"

    cursor.execute(
        """
        INSERT INTO validation_logs
        (timestamp, mode, model_gust, obs_gust, delta_wind,
         model_temp, obs_temp, delta_temp, reliability_score, active_hazards,
         mc_prob, mc_temp, mc_gust, ecmwf_temp, gfs_temp, icon_temp,
         ecmwf_gust, gfs_gust, icon_gust)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_tr.strftime("%Y-%m-%d %H:%M:%S"),
            "Cron / GitHub Action",
            model_gust_legacy,
            obs_gust,
            delta_wind,
            model_temp_legacy,
            obs_temp,
            delta_temp,
            mc_prob_val,
            hazards_text,
            mc_prob_val,
            mc_temp_val,
            mc_gust_val,
            round(ecmwf_t, 1) if ecmwf_t is not None else None,
            round(gfs_t, 1) if gfs_t is not None else None,
            round(icon_t, 1) if icon_t is not None else None,
            round(ecmwf_g, 1) if ecmwf_g is not None else None,
            round(gfs_g, 1) if gfs_g is not None else None,
            round(icon_g, 1) if icon_g is not None else None,
        ),
    )
    conn.commit()

    total_ltat = cursor.execute(
        "SELECT COUNT(*) FROM validation_logs WHERE obs_gust IS NOT NULL OR obs_temp IS NOT NULL"
    ).fetchone()[0]
    total_multi = cursor.execute(
        "SELECT COUNT(*) FROM station_hourly_verification WHERE obs_temp_c IS NOT NULL"
    ).fetchone()[0]
    conn.close()

    print(
        f"[{now_tr.strftime('%Y-%m-%d %H:%M:%S')}] Saatlik kayıt tamamlandı: "
        f"{verified_stations_logged} istasyon doğrulama satırı işlendi "
        f"(toplam LTAT={total_ltat}, çoklu-istasyon gözlemli={total_multi})."
    )

    # 3. Erhaç yağış fazı teşhisi
    try:
        run_phase_diagnosis_from_state(metar_info, df_erhac_cached, erhac_now_idx)
    except Exception as error:
        print(f"[Faz Teşhisi] Genel hata: {error}")


if __name__ == "__main__":
    run_hourly_logging()
