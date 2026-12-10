import os
import numpy as np
import pandas as pd

HORIZON_HOURS = 3


def calculate_gaussian_blockage(
    wind_dir: np.ndarray | pd.Series,
    peak_angle: float = 215.0,
    spread: float = 35.0,
) -> np.ndarray:
    """Güneybatı (215°) Beydağları ekseni için tek yönlü Gauss orografik blokaj katsayısı."""
    diff = (np.asarray(wind_dir, dtype=float) - peak_angle + 180.0) % 360.0 - 180.0
    return np.exp(-(diff ** 2) / (2.0 * (spread ** 2)))


def compute_features(
    input_path: str,
    output_path: str,
    horizon_hours: int = HORIZON_HOURS,
) -> pd.DataFrame:
    """Fiziksel öznitelikleri ve zaman kaydırmalı (t -> t+horizon) hedef etiketleri üretir."""
    print("Fiziksel öznitelikler ve zaman kaydırmalı hedefler hesaplanıyor...")
    df = pd.read_csv(input_path)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)

    # 1. Rüzgâr vektör bileşenleri (meteorolojik konvansiyon)
    wd_rad = np.radians(df["wind_direction_10m"].astype(float))
    df["wind_u"] = -df["wind_speed_10m"].astype(float) * np.sin(wd_rad)
    df["wind_v"] = -df["wind_speed_10m"].astype(float) * np.cos(wd_rad)

    # 2. Barometrik ve termal eğilimler
    df["pressure_diff_3h"] = df["surface_pressure"].astype(float).diff(periods=3).fillna(0.0)
    df["temp_diff_3h"] = df["temperature_2m"].astype(float).diff(periods=3).fillna(0.0)

    # 3. Tek yönlü Beydağları blokajı ve hamle oranı (train.py ile birebir uyumlu)
    df["mountain_blockage"] = calculate_gaussian_blockage(df["wind_direction_10m"])
    df["gust_factor"] = (
        df["wind_gusts_10m"].astype(float) / (df["wind_speed_10m"].astype(float) + 1e-5)
    ).clip(1.0, 5.0)

    # 4. Karakaya Barajı doğu sektörü (45°-135°) nem taşınımı
    is_east_wind = (df["wind_direction_10m"] >= 45.0) & (df["wind_direction_10m"] <= 135.0)
    df["dam_moisture_advection"] = (
        is_east_wind.astype(float)
        * (df["relative_humidity_2m"].astype(float) / 100.0)
        * df["wind_speed_10m"].astype(float)
    )

    # 5. Islak hazne sıcaklığına dayalı kar fazı ve konvektif sağanak/dolu göstergesi
    if "wet_bulb_temp_c" in df.columns:
        wet_bulb = df["wet_bulb_temp_c"].astype(float)
    else:
        wet_bulb = df["temperature_2m"].astype(float) - (
            (df["temperature_2m"].astype(float) - df["dew_point_2m"].astype(float)) * 0.35
        )
    df["wet_bulb_est"] = wet_bulb

    df["is_snow_phase"] = (
        (df["snowfall"].astype(float) > 0.05)
        | ((df["precipitation"].astype(float) > 0.1) & (wet_bulb <= 1.2))
    ).astype(int)

    df["hail_potential"] = (
        (df["precipitation"].astype(float) >= 3.5)
        & (df["wind_gusts_10m"].astype(float) >= 40.0)
        & (df["temperature_2m"].astype(float) >= 18.0)
    ).astype(int)

    # 6. Anlık (t) olay bayrakları (yalnızca kaydırılmış hedef üretimi için ara adım)
    event_storm_t = (
        (df["wind_gusts_10m"].astype(float) >= 48.0) & (df["mountain_blockage"] < 0.65)
    ).astype(int)

    event_frost_t = (
        (df["temperature_2m"].astype(float) <= 0.0)
        & (df["cloud_cover"].astype(float) <= 30.0)
        & (df["wind_speed_10m"].astype(float) <= 5.0)
    ).astype(int)

    event_severe_t = (
        (event_storm_t == 1)
        | (df["snowfall"].astype(float) >= 0.4)
        | ((df["precipitation"].astype(float) >= 0.8) & (wet_bulb <= 1.2))
        | ((df["precipitation"].astype(float) >= 2.5) & (df["wind_gusts_10m"].astype(float) >= 35.0))
    ).astype(int)

    # 7. Zaman kaydırmalı (t -> t+1..t+horizon_hours) hedefler: sızıntıyı önler
    valid_len = len(df) - horizon_hours
    if valid_len <= 0:
        raise ValueError("Zaman kaydırmalı hedef oluşturmak için yeterli satır bulunamadı.")

    target_storm = np.zeros(valid_len, dtype=int)
    target_frost = np.zeros(valid_len, dtype=int)
    target_severe = np.zeros(valid_len, dtype=int)

    for step in range(1, horizon_hours + 1):
        target_storm = np.maximum(target_storm, event_storm_t.values[step : valid_len + step])
        target_frost = np.maximum(target_frost, event_frost_t.values[step : valid_len + step])
        target_severe = np.maximum(target_severe, event_severe_t.values[step : valid_len + step])

    df_out = df.iloc[:valid_len].copy().reset_index(drop=True)
    df_out[f"target_storm_{horizon_hours}h"] = target_storm
    df_out[f"target_frost_{horizon_hours}h"] = target_frost
    df_out[f"target_severe_event_{horizon_hours}h"] = target_severe

    df_out = df_out.dropna().reset_index(drop=True)
    df_out = df_out.drop(columns=["wind_direction_10m"])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df_out.to_csv(output_path, index=False)

    print(f"Öznitelik tablosu kaydedildi: {output_path} (Toplam saat: {len(df_out)})")
    print(f"Gelecek {horizon_hours}s Fırtına Pozitif Sayısı: {df_out[f'target_storm_{horizon_hours}h'].sum()}")
    print(f"Gelecek {horizon_hours}s Zirai Don Pozitif Sayısı: {df_out[f'target_frost_{horizon_hours}h'].sum()}")
    return df_out


if __name__ == "__main__":
    input_file = os.path.join("data", "historical_data.csv")
    output_file = os.path.join("data", "features_data.csv")
    compute_features(input_file, output_file)
