import json
import math
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

try:
    from src.locations import ACTIVE_LOCATIONS, LocationConfig, all_active_location_keys
except ImportError:
    from locations import ACTIVE_LOCATIONS, LocationConfig, all_active_location_keys

TR_TZ = timezone(timedelta(hours=3))

DB_PATH = "data/metacast_logs.db"
MODELS_DIR = "models"
SEASON_PROFILE_V5 = "Winter-Weighted Malatya Basin v5 (Per-Location Calibrated)"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def calculate_gaussian_blockage(wind_dir, peak_angle=215.0, spread=35.0):
    diff = (wind_dir - peak_angle + 180.0) % 360.0 - 180.0
    return np.exp(-(diff ** 2) / (2.0 * (spread ** 2)))


def fetch_historical_data_for_location(location: LocationConfig, start_date="2020-01-01", end_date=None):
    """Her konum kendi koordinatından arşiv verisini çeker; artık tek bir merkez noktaya bağımlı değildir."""
    if end_date is None:
        end_date = (datetime.now(TR_TZ) - timedelta(days=2)).strftime("%Y-%m-%d")

    hourly_vars = [
        "temperature_2m",
        "dew_point_2m",
        "precipitation",
        "snowfall",
        "surface_pressure",
        "wind_speed_10m",
        "wind_gusts_10m",
        "wind_direction_10m",
        "cloud_cover",
    ]

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": location.lat,
        "longitude": location.lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": hourly_vars,
        "timezone": "Europe/Istanbul",
    }

        print(f"[MetaCast Train] {location.display_name}: {start_date} -> {end_date} arşiv verisi çekiliyor...")
    resp = requests.get(url, params=params, timeout=90)
    resp.raise_for_status()
    df_arch = pd.DataFrame(resp.json().get("hourly", {}))
    df_arch["time"] = pd.to_datetime(df_arch["time"])
    df_arch = df_arch.dropna()

    try:
        bridge_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location.lat,
                "longitude": location.lon,
                "hourly": hourly_vars,
                "past_days": 3,
                "forecast_days": 1,
                "timezone": "Europe/Istanbul",
            },
                        timeout=30,
        )
        if bridge_resp.status_code == 200:
            df_bridge = pd.DataFrame(bridge_resp.json().get("hourly", {}))
            if not df_bridge.empty and "time" in df_bridge.columns:
                df_bridge["time"] = pd.to_datetime(df_bridge["time"])
                now_naive = datetime.now(TR_TZ).replace(tzinfo=None)
                df_bridge = df_bridge[df_bridge["time"] <= now_naive].dropna()
                df_arch = (
                    pd.concat([df_arch, df_bridge], ignore_index=True)
                    .drop_duplicates(subset=["time"], keep="first")
                    .sort_values("time")
                )
    except Exception as bridge_err:
        print(f"[MetaCast Train] {location.display_name} köprü verisi uyarısı: {bridge_err}")

    return df_arch.reset_index(drop=True)


def build_features_and_labels(df, lead_hours=3):
    """t anındaki 8 fiziksel öncülden t+1..t+3 saatlik şiddetli hava olaylarını etiketler."""
    w_speed = df["wind_speed_10m"].astype(float).values
    w_gust = df["wind_gusts_10m"].astype(float).values
    w_dir = df["wind_direction_10m"].astype(float).values
    temp = df["temperature_2m"].astype(float).values
    dew_pt = df["dew_point_2m"].astype(float).values
    precip = df["precipitation"].astype(float).values
    snowfall = df["snowfall"].astype(float).values
    cloud_cov = df["cloud_cover"].astype(float).values

    pressure_diff = df["surface_pressure"].astype(float).diff(periods=3).fillna(0.0).values
    mountain_blockage = calculate_gaussian_blockage(w_dir)
    gust_factor = np.clip(w_gust / (w_speed + 1e-5), 1.0, 5.0)

    wet_bulb_est = temp - ((temp - dew_pt) * 0.35)
    is_snow_phase = ((snowfall > 0.05) | ((precip > 0.1) & (wet_bulb_est <= 1.2))).astype(float)
    hail_potential = ((precip >= 3.5) & (w_gust >= 40.0) & (temp >= 18.0)).astype(float)
    frost_index = ((temp <= 1.5) & (cloud_cov <= 35.0) & (w_speed <= 14.0)).astype(float)
    dew_depression = np.clip(temp - dew_pt, 0.0, 25.0)

    X_all = np.column_stack([
        w_speed,
        pressure_diff,
        mountain_blockage,
        gust_factor,
        is_snow_phase,
        hail_potential,
        frost_index,
        dew_depression,
    ])

    heavy_snow_or_ice = (snowfall >= 0.4) | ((precip >= 0.8) & (wet_bulb_est <= 1.2))
    convective_rain_storm = (precip >= 2.5) & (w_gust >= 35.0)
    unblocked_windstorm = (w_gust >= 48.0) & (mountain_blockage < 0.65)
    severe_radiation_frost = (temp <= -1.5) | ((temp <= 0.5) & (cloud_cov <= 30.0) & (w_speed <= 12.0))

    raw_hazard = np.asarray(
        heavy_snow_or_ice | convective_rain_storm | unblocked_windstorm | severe_radiation_frost,
        dtype=float,
    )
    h_series = pd.Series(raw_hazard)
    y_lead = np.maximum.reduce([h_series.shift(-k).fillna(0.0).values for k in range(1, lead_hours + 1)])

    X = X_all[:-lead_hours]
    y = y_lead[:-lead_hours]
    times_out = df["time"].iloc[:-lead_hours].reset_index(drop=True)

    months = times_out.dt.month.values
    sample_weights = np.where(np.isin(months, [11, 12, 1, 2, 3]), 3.0, 1.0)

    return X, y, sample_weights, times_out


def _row_has_verified_hazard(obs_g, obs_t, hazards_str, m_blk, precip_ref, snow_ref, cloud_ref=50.0, wind_ref=10.0):
    hazards_upper = str(hazards_str or "").upper()
    metar_severe = any(k in hazards_upper for k in ("KAR", "ORAJ", "DOLU"))
    wind_severe = (obs_g is not None and obs_g >= 48.0 and m_blk < 0.65)
    snow_severe = (snow_ref >= 0.4) or (precip_ref >= 0.8 and obs_t is not None and obs_t <= 1.2)
    conv_severe = (precip_ref >= 2.5 and obs_g is not None and obs_g >= 35.0)
    frost_severe = (obs_t is not None) and (
        (obs_t <= -1.5) or (obs_t <= 0.5 and cloud_ref <= 30.0 and wind_ref <= 12.0)
    )
    return bool(metar_severe or wind_severe or snow_severe or conv_severe or frost_severe)


def _parse_mgm_numeric(fields, candidate_keys):
    """MGM ham XML alanlarından sayısal değer okur; eksik/geçersiz sensör kodlarını eler."""
    if not isinstance(fields, dict):
        return None
    for k in candidate_keys:
        if k in fields and fields[k] is not None:
            raw_val = str(fields[k]).strip().replace(",", ".")
            if not raw_val or raw_val in ("-", "None", "null", "NA"):
                continue
            try:
                val = float(raw_val)
                if math.isfinite(val) and -90.0 < val < 900.0:
                    return val
            except ValueError:
                continue
    return None


def load_live_samples_metar(df_hist, lead_hours=3):
    """Yalnızca Erhaç (LTAT) için: validation_logs tablosundaki gerçek METAR gözlemlerinden
    eğitim örnekleri üretir. Başka hiçbir konumun verisiyle karıştırılmaz."""
    if not os.path.exists(DB_PATH):
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))

    try:
        conn = sqlite3.connect(DB_PATH)
        df_logs = pd.read_sql_query(
            "SELECT * FROM validation_logs WHERE obs_gust IS NOT NULL OR obs_temp IS NOT NULL OR active_hazards IS NOT NULL",
            conn,
        )
        conn.close()
    except Exception:
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))

    if df_logs.empty or df_hist.empty:
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))

    df_logs = df_logs.copy()
    df_logs["hour_key"] = pd.to_datetime(df_logs["timestamp"], errors="coerce").dt.floor("h")
    df_logs = df_logs.dropna(subset=["hour_key"]).drop_duplicates(subset=["hour_key"], keep="last")

    hist_lookup = df_hist.set_index("time")
    obs_by_hour = {}

    for _, r in df_logs.iterrows():
        hk = r["hour_key"]
        if hk not in hist_lookup.index:
            continue
        hr = hist_lookup.loc[hk]
        if isinstance(hr, pd.DataFrame):
            hr = hr.iloc[0]

        g_val = float(r["obs_gust"]) if pd.notna(r.get("obs_gust")) else None
        t_val = float(r["obs_temp"]) if pd.notna(r.get("obs_temp")) else float(hr["temperature_2m"])

        m_blk = float(calculate_gaussian_blockage(float(hr["wind_direction_10m"])))
        obs_by_hour[hk] = {
            "obs_gust": g_val,
            "obs_temp": t_val,
            "hazards": r.get("active_hazards", ""),
            "hazard_true": _row_has_verified_hazard(
                g_val, t_val, r.get("active_hazards", ""), m_blk,
                float(hr["precipitation"]), float(hr["snowfall"]),
                float(hr["cloud_cover"]), float(hr["wind_speed_10m"]),
            ),
        }

    X_live, y_live, w_live = [], [], []
    for hk, cur_obs in obs_by_hour.items():
        future_keys = [hk + timedelta(hours=k) for k in range(1, lead_hours + 1)]
        if max(future_keys) > hist_lookup.index.max():
            continue

        h_row = hist_lookup.loc[hk]
        if isinstance(h_row, pd.DataFrame):
            h_row = h_row.iloc[0]

        w_spd = float(h_row["wind_speed_10m"])
        obs_g = cur_obs["obs_gust"] if cur_obs["obs_gust"] is not None else float(h_row["wind_gusts_10m"])
        obs_t = cur_obs["obs_temp"]
        dew_pt = float(h_row["dew_point_2m"])
        w_dir = float(h_row["wind_direction_10m"])
        precip = float(h_row["precipitation"])
        snow = float(h_row["snowfall"])
        cloud_cov = float(h_row["cloud_cover"])

        idx_pos = hist_lookup.index.get_loc(hk)
        if isinstance(idx_pos, slice):
            idx_pos = idx_pos.start
        p_diff = float(h_row["surface_pressure"] - hist_lookup.iloc[max(0, idx_pos - 3)]["surface_pressure"])

        m_blk = float(calculate_gaussian_blockage(w_dir))
        g_fac = float(np.clip(obs_g / (w_spd + 1e-5), 1.0, 5.0))
        haz_upper = str(cur_obs["hazards"] or "").upper()
        is_snow = 1.0 if ("KAR" in haz_upper or snow > 0.05 or (precip > 0.1 and obs_t <= 1.2)) else 0.0
        is_hail = 1.0 if ("DOLU" in haz_upper or (precip >= 3.5 and obs_g >= 40.0 and obs_t >= 18.0)) else 0.0
        frost_idx = 1.0 if (obs_t <= 1.5 and cloud_cov <= 35.0 and w_spd <= 14.0) else 0.0
        dew_dep = float(np.clip(obs_t - dew_pt, 0.0, 25.0))

        future_hazard = False
        for fk in future_keys:
            if fk in obs_by_hour:
                if obs_by_hour[fk]["hazard_true"]:
                    future_hazard = True
                    break
            elif fk in hist_lookup.index:
                fr = hist_lookup.loc[fk]
                if isinstance(fr, pd.DataFrame):
                    fr = fr.iloc[0]
                f_blk = float(calculate_gaussian_blockage(float(fr["wind_direction_10m"])))
                if _row_has_verified_hazard(
                    float(fr["wind_gusts_10m"]), float(fr["temperature_2m"]), "", f_blk,
                    float(fr["precipitation"]), float(fr["snowfall"]),
                    float(fr["cloud_cover"]), float(fr["wind_speed_10m"]),
                ):
                    future_hazard = True
                    break

        X_live.append([w_spd, p_diff, m_blk, g_fac, is_snow, is_hail, frost_idx, dew_dep])
        y_live.append(1.0 if future_hazard else 0.0)
        w_live.append(6.0)

    if not X_live:
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))
    return np.array(X_live, dtype=float), np.array(y_live, dtype=float), np.array(w_live, dtype=float)


def load_live_samples_mgm(location: LocationConfig, df_hist, lead_hours=3):
    """Erhaç dışındaki konumlar için: mgm_raw_observations tablosundan, YALNIZCA bu
    konumun kendi feed_staind'ine ait gerçek ölçümlerle eğitim örnekleri üretir."""
    if not location.mgm_feed_staind or not os.path.exists(DB_PATH):
        print(f"[DEBUG {location.key}] feed_staind yok veya DB bulunamadı.")
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))

    try:
        conn = sqlite3.connect(DB_PATH)
        df_mgm = pd.read_sql_query(
            "SELECT captured_at_utc, raw_fields_json FROM mgm_raw_observations WHERE feed_staind = ?",
            conn,
            params=(location.mgm_feed_staind,),
        )
        conn.close()
    except Exception as e:
        print(f"[DEBUG {location.key}] SQL hatası: {e}")
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))

    print(f"[DEBUG {location.key}] feed_staind={location.mgm_feed_staind} -> {len(df_mgm)} ham satır bulundu.")

    if df_mgm.empty:
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))
    df_mgm["hour_key"] = (
        pd.to_datetime(df_mgm["captured_at_utc"], utc=True, errors="coerce")
        .dt.tz_convert(TR_TZ)
        .dt.tz_localize(None)
        .dt.floor("h")
    )
    df_mgm = df_mgm.dropna(subset=["hour_key"])

    obs_by_hour = {}
    for _, row in df_mgm.iterrows():
        try:
            fields = json.loads(row["raw_fields_json"])
        except Exception:
            continue
        t_val = _parse_mgm_numeric(fields, ("sicaklik", "Sicaklik"))
        w_val = _parse_mgm_numeric(fields, ("ruzgarHiz", "RuzgarHiz"))
        if t_val is None:
            continue
        hk = row["hour_key"]
        prev = obs_by_hour.get(hk)
        # Aynı saatte birden fazla kayıt varsa, don riski için güvenli tarafta kal: en düşük sıcaklık
        if prev is None or t_val < prev["obs_temp"]:
            obs_by_hour[hk] = {"obs_temp": t_val, "obs_wind": w_val}

        print(f"[DEBUG {location.key}] obs_by_hour sözlüğünde {len(obs_by_hour)} farklı saat var.")
    if obs_by_hour:
        sample_keys = list(obs_by_hour.keys())[:3]
        print(f"[DEBUG {location.key}] örnek saatler: {sample_keys}")

    if not obs_by_hour:
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))

    hist_lookup = df_hist.set_index("time")
    print(f"[DEBUG {location.key}] hist_lookup aralığı: {hist_lookup.index.min()} -> {hist_lookup.index.max()}")
    X_live, y_live, w_live = [], [], []

        skip_not_in_hist = 0
    skip_future_oob = 0
    for hk, cur_obs in obs_by_hour.items():
        if hk not in hist_lookup.index:
            skip_not_in_hist += 1
            continue
        future_keys = [hk + timedelta(hours=k) for k in range(1, lead_hours + 1)]
        if max(future_keys) > hist_lookup.index.max():
            skip_future_oob += 1
            continue

        h_row = hist_lookup.loc[hk]
        if isinstance(h_row, pd.DataFrame):
            h_row = h_row.iloc[0]

        w_spd = float(h_row["wind_speed_10m"])
        obs_g = cur_obs["obs_wind"] if cur_obs["obs_wind"] is not None else float(h_row["wind_gusts_10m"])
        obs_t = cur_obs["obs_temp"]
        dew_pt = float(h_row["dew_point_2m"])
        w_dir = float(h_row["wind_direction_10m"])
        precip = float(h_row["precipitation"])
        snow = float(h_row["snowfall"])
        cloud_cov = float(h_row["cloud_cover"])

        idx_pos = hist_lookup.index.get_loc(hk)
        if isinstance(idx_pos, slice):
            idx_pos = idx_pos.start
        p_diff = float(h_row["surface_pressure"] - hist_lookup.iloc[max(0, idx_pos - 3)]["surface_pressure"])

        m_blk = float(calculate_gaussian_blockage(w_dir))
        g_fac = float(np.clip(obs_g / (w_spd + 1e-5), 1.0, 5.0))
        is_snow = 1.0 if (snow > 0.05 or (precip > 0.1 and obs_t <= 1.2)) else 0.0
        is_hail = 1.0 if (precip >= 3.5 and obs_g >= 40.0 and obs_t >= 18.0) else 0.0
        frost_idx = 1.0 if (obs_t <= 1.5 and cloud_cov <= 35.0 and w_spd <= 14.0) else 0.0
        dew_dep = float(np.clip(obs_t - dew_pt, 0.0, 25.0))

        future_hazard = False
        for fk in future_keys:
            if fk in obs_by_hour:
                fut_t = obs_by_hour[fk]["obs_temp"]
                fut_g = obs_by_hour[fk]["obs_wind"] if obs_by_hour[fk]["obs_wind"] is not None else obs_g
                fr2 = hist_lookup.loc[fk] if fk in hist_lookup.index else h_row
            elif fk in hist_lookup.index:
                fr2 = hist_lookup.loc[fk]
                if isinstance(fr2, pd.DataFrame):
                    fr2 = fr2.iloc[0]
                fut_t = float(fr2["temperature_2m"])
                fut_g = float(fr2["wind_gusts_10m"])
            else:
                continue
            if isinstance(fr2, pd.DataFrame):
                fr2 = fr2.iloc[0]
            f_blk = float(calculate_gaussian_blockage(float(fr2["wind_direction_10m"])))
            if _row_has_verified_hazard(
                fut_g, fut_t, "", f_blk,
                float(fr2["precipitation"]), float(fr2["snowfall"]),
                float(fr2["cloud_cover"]), float(fr2["wind_speed_10m"]),
            ):
                future_hazard = True
                break

                X_live.append([w_spd, p_diff, m_blk, g_fac, is_snow, is_hail, frost_idx, dew_dep])
        y_live.append(1.0 if future_hazard else 0.0)
        # Ham/kalibre edilmemiş MGM sensör verisi -> METAR'dan daha düşük güven ağırlığı
        w_live.append(4.0)

    print(f"[DEBUG {location.key}] atlanan: hist'te yok={skip_not_in_hist}, gelecek aralık dışı={skip_future_oob}, kullanılan={len(X_live)}")

    if not X_live:
        return np.empty((0, 8)), np.empty((0,)), np.empty((0,))
    return np.array(X_live, dtype=float), np.array(y_live, dtype=float), np.array(w_live, dtype=float)


def find_optimal_threshold(X_cal, y_cal, weights, bias, mean, std):
    """Eğitim seti üzerinde maksimum CSI sağlayan karar eşiğini sızıntısız belirler."""
    if len(y_cal) == 0 or np.sum(y_cal == 1) == 0:
        return 0.35

    X_norm = (X_cal - mean) / std
    probs = sigmoid(np.dot(X_norm, weights) + bias)
    y_true = y_cal.astype(int)

    best_thr = 0.35
    best_csi = -1.0
    fallback_thr = 0.35
    fallback_csi = -1.0

    for thr in np.linspace(0.15, 0.80, 66):
        preds = (probs >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        if tp == 0:
            continue
        csi = tp / (tp + fp + fn)
        far = fp / (tp + fp)
        if csi > fallback_csi:
            fallback_csi = csi
            fallback_thr = float(thr)
        if far <= 0.65 and csi > best_csi:
            best_csi = csi
            best_thr = float(thr)

    return round(best_thr if best_csi >= 0 else fallback_thr, 4)


def evaluate_out_of_sample(X_val, y_val, weights, bias, mean, std, threshold=0.35):
    """2024 kör test seti üzerinde gerçek Brier, POD, FAR ve CSI skorlarını hesaplar."""
    if len(y_val) == 0:
        return {}
    X_norm = (X_val - mean) / std
    probs = sigmoid(np.dot(X_norm, weights) + bias)
    preds = (probs >= float(threshold)).astype(int)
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
        "threshold": round(float(threshold), 4),
    }


def train_weighted_logistic_regression(X, y, sample_weights, lr=0.09, epochs=2600, l2_reg=0.012):
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    mean[[4, 5, 6]] = 0.0
    std[[4, 5, 6]] = 1.0
    X_norm = (X - mean) / std
    n_samples, n_features = X_norm.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    pos_boost = float(np.clip(np.sqrt(n_neg / max(n_pos, 1.0)), 2.5, 9.0))
    effective_weights = np.where(y == 1, sample_weights * pos_boost, sample_weights)
    weight_norm_factor = effective_weights / effective_weights.mean()

    for epoch in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * epoch / epochs))
        z = np.dot(X_norm, weights) + bias
        preds = sigmoid(z)
        errors = (preds - y) * weight_norm_factor

        grad_w = (np.dot(X_norm.T, errors) / n_samples) + (l2_reg * weights)
        grad_b = np.mean(errors)

        weights -= cur_lr * grad_w
        bias -= cur_lr * grad_b

    return weights, float(bias), mean, std


def save_weights_for_location(location: LocationConfig, weights, bias, mean, std, total_records, live_records, val_metrics, optimal_threshold):
    os.makedirs(MODELS_DIR, exist_ok=True)
    payload = {
        "location_key": location.key,
        "location_display_name": location.display_name,
        "ground_truth_source": location.ground_truth_source,
        "weights": np.round(weights, 6).tolist(),
        "bias": round(float(bias), 6),
        "mean": np.round(mean, 6).tolist(),
        "std": np.round(std, 6).tolist(),
        "optimal_threshold": round(float(optimal_threshold), 4),
        "last_calibrated_timestamp": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
        "total_logs_trained": int(total_records),
        "live_station_records": int(live_records),
        "validation_metrics": val_metrics or {},
        "season_profile": SEASON_PROFILE_V5,
    }
    out_path = os.path.join(MODELS_DIR, f"weights_{location.key}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[MetaCast Train] {location.display_name} ağırlıkları kaydedildi -> {out_path}")

    # Geriye dönük uyumluluk: app.py çok-konumlu yapıya geçene kadar hâlâ tek dosya okuyor.
    # En güvenilir kaynak olan Erhaç (METAR) sonucu bu eski dosya adıyla da kaydedilir.
    if location.key == "erhac":
        legacy_path = os.path.join(MODELS_DIR, "metacast_weights.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[MetaCast Train] (Geriye dönük uyumluluk) -> {legacy_path}")


def retrain_location(location: LocationConfig, lead_hours=3):
    df_hist = fetch_historical_data_for_location(location)
    X_hist, y_hist, w_hist, times_hist = build_features_and_labels(df_hist, lead_hours=lead_hours)

    val_mask = (times_hist.dt.year == 2024).values
    purge_mask = (
        ((times_hist >= pd.Timestamp("2023-12-31 21:00:00")) & (times_hist < pd.Timestamp("2024-01-01 03:00:00")))
        | ((times_hist >= pd.Timestamp("2024-12-31 21:00:00")) & (times_hist < pd.Timestamp("2025-01-01 03:00:00")))
    ).values
    train_mask = (~val_mask) & (~purge_mask)

    X_train, y_train, w_train = X_hist[train_mask], y_hist[train_mask], w_hist[train_mask]
    X_val, y_val = X_hist[val_mask], y_hist[val_mask]

    if location.ground_truth_source == "metar":
        X_live, y_live, w_live = load_live_samples_metar(df_hist, lead_hours=lead_hours)
    elif location.ground_truth_source == "mgm":
        X_live, y_live, w_live = load_live_samples_mgm(location, df_hist, lead_hours=lead_hours)
    else:
        X_live, y_live, w_live = np.empty((0, 8)), np.empty((0,)), np.empty((0,))

    extra_logs = len(X_live)
    if extra_logs > 0:
        X_train = np.vstack([X_train, X_live])
        y_train = np.concatenate([y_train, y_live])
        w_train = np.concatenate([w_train, w_live])

    weights, bias, mean, std = train_weighted_logistic_regression(X_train, y_train, w_train)
    opt_thr = find_optimal_threshold(X_train, y_train, weights, bias, mean, std)
    val_metrics = evaluate_out_of_sample(X_val, y_val, weights, bias, mean, std, threshold=opt_thr)
    save_weights_for_location(
        location, weights, bias, mean, std,
        total_records=len(X_train), live_records=extra_logs,
        val_metrics=val_metrics, optimal_threshold=opt_thr,
    )
    return (
        f"{location.display_name}: {len(X_train)} kayıt, {extra_logs} canlı gözlem "
        f"({location.ground_truth_source}), eşik={opt_thr:.2f}, 2024 CSI={val_metrics.get('csi', 0.0):.3f}"
    )


def retrain_from_logs(min_new_records=50):
    """Her aktif konumu KENDİ koordinatı ve KENDİ gerçek gözlem kaynağıyla ayrı ayrı eğitir."""
    import time
    summaries = []
    for key in all_active_location_keys():
        location = ACTIVE_LOCATIONS[key]
        try:
            summaries.append(retrain_location(location))
        except Exception as error:
            summaries.append(f"{location.display_name}: HATA - {error}")
        time.sleep(3)
    return True, " | ".join(summaries)


if __name__ == "__main__":
    _, summary_msg = retrain_from_logs(min_new_records=0)
    print(f"[MetaCast Train] {summary_msg}")
