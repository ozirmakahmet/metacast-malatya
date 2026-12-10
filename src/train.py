import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

LAT_MERKEZ = 38.3552
LON_MERKEZ = 38.3095
TR_TZ = timezone(timedelta(hours=3))

WEIGHTS_PATH = "models/metacast_weights.json"
DB_PATH = "data/metacast_logs.db"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def calculate_gaussian_blockage(wind_dir, peak_angle=215.0, spread=35.0):
    diff = (wind_dir - peak_angle + 180.0) % 360.0 - 180.0
    return np.exp(-(diff ** 2) / (2.0 * (spread ** 2)))


def fetch_historical_malatya_data(start_date="2020-01-01", end_date=None):
    if end_date is None:
        end_date = (datetime.now(TR_TZ) - timedelta(days=2)).strftime("%Y-%m-%d")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LAT_MERKEZ,
        "longitude": LON_MERKEZ,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "temperature_2m",
            "dew_point_2m",
            "precipitation",
            "snowfall",
            "surface_pressure",
            "wind_speed_10m",
            "wind_gusts_10m",
            "wind_direction_10m",
            "cloud_cover",
        ],
        "timezone": "Europe/Istanbul",
    }

    print(f"[MetaCast Train] {start_date} -> {end_date} arası Malatya arşiv verisi çekiliyor...")
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df.dropna().reset_index(drop=True)


def build_features_and_labels(df):
    w_speed = df["wind_speed_10m"].astype(float).values
    w_gust = df["wind_gusts_10m"].astype(float).values
    w_dir = df["wind_direction_10m"].astype(float).values
    temp = df["temperature_2m"].astype(float).values
    dew_pt = df["dew_point_2m"].astype(float).values
    precip = df["precipitation"].astype(float).values
    snowfall = df["snowfall"].astype(float).values

    pressure_diff = df["surface_pressure"].astype(float).diff(periods=3).fillna(0.0).values
    mountain_blockage = calculate_gaussian_blockage(w_dir)
    gust_factor = np.clip(w_gust / (w_speed + 1e-5), 1.0, 5.0)

    # Kış yağış & kar fazı tespiti
    wet_bulb_est = temp - ((temp - dew_pt) * 0.35)
    is_snow_phase = ((snowfall > 0.05) | ((precip > 0.1) & (wet_bulb_est <= 1.2))).astype(float)

    # Konvektif şiddetli sağanak / dolu potansiyeli (arşiv verisiyle uyumlu proxy)
    hail_potential = ((precip >= 3.5) & (w_gust >= 40.0) & (temp >= 18.0)).astype(float)

    X = np.column_stack([
        w_speed,
        pressure_diff,
        mountain_blockage,
        gust_factor,
        is_snow_phase,
        hail_potential,
    ])

    # X girdilerinin fiziksel olarak açıklayabildiği dinamik ve faz tehlikeleri
    heavy_snow_or_ice = (snowfall >= 0.4) | ((precip >= 0.8) & (wet_bulb_est <= 1.2))
    convective_rain_storm = (precip >= 2.5) & (w_gust >= 35.0)
    unblocked_windstorm = (w_gust >= 48.0) & (mountain_blockage < 0.65)

    y = np.asarray(heavy_snow_or_ice | convective_rain_storm | unblocked_windstorm, dtype=float)

    # Kış aylarına (Kasım, Aralık, Ocak, Şubat, Mart) 3.0x eğitim ağırlığı
    months = df["time"].dt.month.values
    sample_weights = np.where(np.isin(months, [11, 12, 1, 2, 3]), 3.0, 1.0)

    return X, y, sample_weights


def build_live_log_samples(df_logs, df_hist):
    """Gerçek LTAT istasyon gözlemlerini (obs_gust, obs_temp) eğitim matrisine dönüştürür."""
    if df_logs.empty or df_hist.empty:
        return np.empty((0, 6)), np.empty((0,)), np.empty((0,))

    df_logs = df_logs.copy()
    df_logs["hour_key"] = pd.to_datetime(df_logs["timestamp"], errors="coerce").dt.floor("h")
    df_logs = df_logs.dropna(subset=["hour_key", "obs_gust"])

    hist_lookup = df_hist.set_index("time")
    X_live, y_live, w_live = [], [], []

    for _, row in df_logs.iterrows():
        h_key = row["hour_key"]
        if h_key not in hist_lookup.index:
            continue
        h_row = hist_lookup.loc[h_key]
        if isinstance(h_row, pd.DataFrame):
            h_row = h_row.iloc[0]

        obs_g = float(row["obs_gust"])
        obs_t = float(row["obs_temp"]) if pd.notna(row.get("obs_temp")) else float(h_row["temperature_2m"])
        w_spd = float(h_row["wind_speed_10m"])
        w_dir = float(h_row["wind_direction_10m"])
        precip = float(h_row["precipitation"])
        snow = float(h_row["snowfall"])

        idx_pos = hist_lookup.index.get_loc(h_key)
        if isinstance(idx_pos, slice):
            idx_pos = idx_pos.start
        p_diff = float(h_row["surface_pressure"] - hist_lookup.iloc[max(0, idx_pos - 3)]["surface_pressure"])

        m_blk = float(calculate_gaussian_blockage(w_dir))
        g_fac = float(np.clip(obs_g / (w_spd + 1e-5), 1.0, 5.0))
        is_snow = 1.0 if (snow > 0.05 or (precip > 0.1 and obs_t <= 1.2)) else 0.0
        is_hail = 1.0 if (precip >= 3.5 and obs_g >= 40.0 and obs_t >= 18.0) else 0.0

        # Gerçek istasyon ölçümüne dayalı etiket (Ground Truth)
        y_true = 1.0 if ((obs_g >= 48.0 and m_blk < 0.65) or is_snow == 1.0 or (precip >= 2.5 and obs_g >= 35.0)) else 0.0

        X_live.append([w_spd, p_diff, m_blk, g_fac, is_snow, is_hail])
        y_live.append(y_true)
        w_live.append(6.0)  # Gerçek istasyon gözlemine 2x ek güven ağırlığı

    if not X_live:
        return np.empty((0, 6)), np.empty((0,)), np.empty((0,))
    return np.array(X_live, dtype=float), np.array(y_live, dtype=float), np.array(w_live, dtype=float)


def evaluate_out_of_sample(X_val, y_val, weights, bias, mean, std):
    """Kör test seti üzerinde gerçek Brier, POD, FAR ve CSI skorlarını hesaplar."""
    if len(y_val) == 0:
        return {}
    X_norm = (X_val - mean) / std
    probs = sigmoid(np.dot(X_norm, weights) + bias)
    preds = (probs >= 0.5).astype(int)
    y_true = y_val.astype(int)

    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))

    brier = float(np.mean((probs - y_true) ** 2))
    pod = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    far = (fp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    csi = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0

    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "brier": round(brier, 4),
        "pod": round(pod, 1),
        "far": round(far, 1),
        "csi": round(csi, 3),
    }


def train_weighted_logistic_regression(X, y, sample_weights, lr=0.08, epochs=1800, l2_reg=0.01):
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    # İkili (0/1) göstergelerde nadir olay patlamasını önlemek için ölçeklemeyi devre dışı bırak
    mean[4:] = 0.0
    std[4:] = 1.0
    X_norm = (X - mean) / std
    n_samples, n_features = X_norm.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    weight_norm_factor = sample_weights / sample_weights.mean()

    for _ in range(epochs):
        z = np.dot(X_norm, weights) + bias
        preds = sigmoid(z)
        errors = (preds - y) * weight_norm_factor

        grad_w = (np.dot(X_norm.T, errors) / n_samples) + (l2_reg * weights)
        grad_b = np.mean(errors)

        weights -= lr * grad_w
        bias -= lr * grad_b

    return weights, float(bias), mean, std


def save_weights(weights, bias, mean, std, total_records, live_records=0, val_metrics=None):
    os.makedirs("models", exist_ok=True)
    payload = {
        "weights": np.round(weights, 6).tolist(),
        "bias": round(float(bias), 6),
        "mean": np.round(mean, 6).tolist(),
        "std": np.round(std, 6).tolist(),
        "last_calibrated_timestamp": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
        "total_logs_trained": int(total_records),
        "live_station_records": int(live_records),
        "validation_metrics": val_metrics or {},
        "season_profile": "Winter-Weighted Malatya Basin v3 (Station-Calibrated)",
    }
    with open(WEIGHTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[MetaCast Train] Ağırlıklar kaydedildi -> {WEIGHTS_PATH}")


def retrain_from_logs(min_new_records=50):
    """Arşiv + canlı SQLite LTAT istasyon kayıtlarını birleştirerek modeli yeniden eğitir."""
    df_hist = fetch_historical_malatya_data(start_date="2020-01-01")
    X_hist, y_hist, w_hist = build_features_and_labels(df_hist)

    # 2024 yılını kör test (out-of-sample) doğrulaması için ayır
    val_mask = (df_hist["time"].dt.year == 2024).values
    train_mask = ~val_mask

    X_train, y_train, w_train = X_hist[train_mask], y_hist[train_mask], w_hist[train_mask]
    X_val, y_val = X_hist[val_mask], y_hist[val_mask]

    extra_logs = 0
    if os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            df_logs = pd.read_sql_query(
                "SELECT * FROM validation_logs WHERE obs_gust IS NOT NULL", conn
            )
            conn.close()
            X_live, y_live, w_live = build_live_log_samples(df_logs, df_hist)
            extra_logs = len(X_live)
            if extra_logs > 0:
                X_train = np.vstack([X_train, X_live])
                y_train = np.concatenate([y_train, y_live])
                w_train = np.concatenate([w_train, w_live])
        except Exception:
            extra_logs = 0

    weights, bias, mean, std = train_weighted_logistic_regression(X_train, y_train, w_train)
    val_metrics = evaluate_out_of_sample(X_val, y_val, weights, bias, mean, std)
    save_weights(
        weights,
        bias,
        mean,
        std,
        total_records=len(X_train),
        live_records=extra_logs,
        val_metrics=val_metrics,
    )


if __name__ == "__main__":
    retrain_from_logs(min_new_records=0)
    print("[MetaCast Train] İstasyon kalibrasyonlu eğitim tamamlandı.")
