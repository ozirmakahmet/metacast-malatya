import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TR_TZ = timezone(timedelta(hours=3))
LTAT_LAT = 38.4312
LTAT_LON = 38.0898
LTAT_ELEVATION_M = 850.0


def get_robust_session() -> requests.Session:
    """Bağlantı kopmalarına karşı 3 kez tekrar deneyen güvenli HTTP oturumu."""
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def compute_stull_wet_bulb(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) ampirik formülüyle ıslak hazne sıcaklığını (°C) hesaplar."""
    rh = np.clip(rh_pct, 5.0, 100.0)
    term1 = temp_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
    term2 = np.arctan(temp_c + rh)
    term3 = -np.arctan(rh - 1.676331)
    term4 = 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
    return term1 + term2 + term3 + term4 - 4.686035


def download_malatya_historical_data(
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    latitude: float = LTAT_LAT,
    longitude: float = LTAT_LON,
    station_elevation_m: float = LTAT_ELEVATION_M,
    output_path: str = os.path.join("data", "historical_data.csv"),
) -> pd.DataFrame:
    """Open-Meteo ERA5 reanaliz arşivini indirir ve fiziksel termodinamik alanları türetir.

    Not: Bu veri kümesi küresel reanaliz model çıktısıdır; gerçek istasyon yer ölçümü
    (ground truth) yerine tek başına doğrulama skoru olarak kullanılmamalıdır.
    """
    if end_date is None:
        end_date = (datetime.now(TR_TZ) - timedelta(days=2)).strftime("%Y-%m-%d")

    print(f"Malatya referanslı ERA5 reanaliz verisi indiriliyor ({start_date} -> {end_date})...")

    url = "https://archive-api.open-meteo.com/v1/archive"
    hourly_vars = [
        "temperature_2m",
        "dew_point_2m",
        "relative_humidity_2m",
        "surface_pressure",
        "wind_speed_10m",
        "wind_gusts_10m",
        "wind_direction_10m",
        "precipitation",
        "rain",
        "snowfall",
        "weather_code",
        "cloud_cover",
    ]

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": hourly_vars,
        "timezone": "Europe/Istanbul",
    }

    session = get_robust_session()
    response = session.get(url, params=params, timeout=25)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame(data.get("hourly", {}))
    df["time"] = pd.to_datetime(df["time"])
    df = df.dropna(subset=["temperature_2m", "dew_point_2m", "wind_speed_10m"]).reset_index(drop=True)

    # Standart atmosferik lapse rate (6.5 °C/km) ile deniz seviyesine göre tahmini 0 °C izotermi
    raw_freezing_m = station_elevation_m + (df["temperature_2m"].astype(float) / 0.0065)
    df["estimated_freezing_level_m"] = np.maximum(0.0, raw_freezing_m).round(1)

    # Sınır tabakası kuruluğu (virga/buharlaşma göstergesi) ve Stull ıslak hazne sıcaklığı
    df["dew_point_depression_c"] = (
        df["temperature_2m"].astype(float) - df["dew_point_2m"].astype(float)
    ).round(2)
    df["wet_bulb_temp_c"] = compute_stull_wet_bulb(
        df["temperature_2m"].astype(float).values,
        df["relative_humidity_2m"].astype(float).values,
    ).round(2)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Reanaliz verisi kaydedildi: {output_path} (Toplam {len(df)} saat)")
    return df


if __name__ == "__main__":
    download_malatya_historical_data()
