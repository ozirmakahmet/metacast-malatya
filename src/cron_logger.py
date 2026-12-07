import os
import sqlite3
from datetime import datetime, timezone, timedelta

import requests
import pandas as pd
import numpy as np

TR_TZ = timezone(timedelta(hours=3))
DB_PATH = "data/metacast_logs.db"


def to_finite_float(value):
    """Convert a value to a finite float; keep missing/invalid values as None."""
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
    conn.commit()
    conn.close()


def run_hourly_logging():
    init_db()

    # 1. Live METAR observation (Erhaç LTAT)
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

            # METAR wgst is gust speed in knots. Do not substitute sustained
            # wind (wspd): it is a different observation from a gust.
            gust_kt = to_finite_float(metar_data.get("wgst"))
            if gust_kt is not None:
                obs_gust = round(gust_kt * 1.852, 1)

            # 0 C is a valid temperature; only missing/invalid values become None.
            obs_temp = to_finite_float(metar_data.get("temp"))

            raw_upper = str(metar_data.get("rawOb") or "").upper()
            if any(code in raw_upper for code in [" GR ", " GS ", "+GR", "+GS"]):
                hazards.append("Dolu")
            if " TS" in raw_upper or "TS " in raw_upper or "VCTS" in raw_upper:
                hazards.append("Oraj")
            if " SN " in raw_upper or "+SN" in raw_upper:
                hazards.append("Kar")

    except Exception as error:
        print(f"METAR Hatası: {error}")

    # 2. Numerical model forecast (Open-Meteo)
    # Keep None until a real, finite value has been received.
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

            # Use the three-model mean only when all three corresponding
            # values exist. Do not turn missing model output into zero.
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

    # 3. Differences: calculate only when both sides of the comparison exist.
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

    # The former fixed-coefficient score was not a validated probability or
    # forecast skill metric. Leave it NULL until a proper verification metric
    # is implemented and validated.
    reliability_score = None

    if hazards:
        hazards_text = ", ".join(hazards)
    elif metar_received:
        hazards_text = "METAR'da belirtilen tehlike kodu yok"
    else:
        hazards_text = "Gözlem verisi yok"

    # 4. Save the record. SQLite stores Python None as SQL NULL.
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

    cursor.execute("SELECT COUNT(*) FROM validation_logs WHERE obs_gust IS NOT NULL")
    total_count = cursor.fetchone()[0]
    conn.close()

    print(
        f"[{datetime.now(TR_TZ)}] Kayıt tamamlandı. "
        f"METAR rüzgâr hamlesi: {obs_gust}; model rüzgâr hamlesi: {model_gust}; "
        f"gözlem sıcaklığı: {obs_temp}; model sıcaklığı: {model_temp}; "
        f"kullanılabilir rüzgâr gözlemi bulunan toplam kayıt: {total_count}"
    )

    # Existing retraining trigger is retained for now. Its data/label design
    # will be reviewed in a later step before we rely on it for model updates.
    if total_count > 0 and total_count % 50 == 0:
        try:
            from train import retrain_from_logs

            success, message = retrain_from_logs(min_new_records=50)
            print(f"Otomatik Eğitim: {message}")
        except Exception as error:
            print(f"Yeniden eğitim hatası: {error}")


if __name__ == "__main__":
    run_hourly_logging()
