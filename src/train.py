"""MetaCast Malatya — Çok Katmanlı ML Eğitim, Kalibrasyon ve Kör Doğrulama Boru Hattı.

Her çalıştırmada 3 katmanı gerçek verilerle eğitir ve JSON olarak `models/` altına yazar:
1. Konum-Bazlı Çoklu-Hadise Sınıflandırıcısı (`models/weights_<key>.json`):
   - 16 aktif istasyonun her biri kendi koordinatındaki 2020-günümüz ERA5 arşivi +
     yalnızca kendi gerçek yer gözlemleriyle (Erhaç: METAR, diğer 15 istasyon: MGM
     `rasatT` UTC->TR zamanlı ve `ws` m/s->km/s doğrulanmış ölçümler) eğitilir.
   - 14 fiziksel öznitelik üzerinde hem L2-düzenlileştirilmiş Lojistik Regresyon hem
     sığ Gradient Boosted Decision Trees (GBDT) eğitilir; 2024 tam yıl (8.784 saat)
     kör test setinde hangisi daha yüksek CSI ve daha düşük Brier skoru üretirse o seçilir.
2. Konum-Bazlı Sayısal MOS Regresyon Modelleri (`models/numerical_<key>.json`):
   - Veritabanındaki gerçek istasyon gözlemlerini (`validation_logs`,
     `mgm_raw_observations`, `station_hourly_verification`) Open-Meteo Historical
     Forecast API'den çekilen geçmiş gerçek ECMWF + GFS + ICON tahminleriyle eşleştirir.
   - Zaman sıralı kör testte (son %25 saat + 6 saat sızıntı tamponu) RidgeCV ve GBRT
     modellerini yarıştırır. Yalnızca yeterli gözlem birikmiş ve kör testte ham NWP
     hatasını (MAE) gerçekten düşüren modelleri `active=True` olarak işaretler.
3. Mekânsal-Topoğrafik ML Modeli (`models/spatial_topo.json`):
   - 16 istasyonun 3x3 arazi profillerini (rakım, TPI vadi/tepe indeksi, bakı,
     Karakaya Barajı mesafesi) ve eşzamanlı gerçek istasyon ölçüm çiftlerini kullanarak
     Malatya arazisinin gerçek dikey sıcaklık gradyanını, vadi gece enverziyonunu ve
     sırt rüzgâr çarpanını veriden öğrenir ('Konumumu Kullan' GPS modu için).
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
    from src.ml_engine import (
        HAZARD_FEATURE_METADATA,
        NUMERICAL_TEMP_FEATURES,
        NUMERICAL_WIND_FEATURES,
        build_hazard_feature_matrix,
        build_numerical_temp_matrix,
        build_numerical_wind_matrix,
        calculate_gaussian_blockage,
        compute_stull_wet_bulb,
        eval_json_regressor,
        eval_json_tree,
        extract_atmospheric_frame,
        parse_mgm_observation_fields,
        parse_mgm_utc_timestamp,
        sigmoid,
    )
    from src.topography import extract_topographic_profile
except ImportError:
    from locations import ACTIVE_LOCATIONS, LocationConfig, all_active_location_keys
    from ml_engine import (
        HAZARD_FEATURE_METADATA,
        NUMERICAL_TEMP_FEATURES,
        NUMERICAL_WIND_FEATURES,
        build_hazard_feature_matrix,
        build_numerical_temp_matrix,
        build_numerical_wind_matrix,
        calculate_gaussian_blockage,
        compute_stull_wet_bulb,
        eval_json_regressor,
        eval_json_tree,
        extract_atmospheric_frame,
        parse_mgm_observation_fields,
        parse_mgm_utc_timestamp,
        sigmoid,
    )
    from topography import extract_topographic_profile

try:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.linear_model import RidgeCV

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

TR_TZ = timezone(timedelta(hours=3))
DB_PATH = "data/metacast_logs.db"
MODELS_DIR = "models"
SEASON_PROFILE_V6 = "Winter-Weighted Malatya Basin v5 (Basin-Wide & Per-Location Multi-Layer ML v6)"
MIN_NUMERICAL_TRAIN_HOURS = 96


def serialize_sklearn_tree(tree_estimator: Any, max_depth: int = 3) -> dict[str, Any]:
    """scikit-learn DecisionTree nesnesini platform-bağımsız saf JSON sözlüğüne dönüştürür."""
    t = tree_estimator.tree_
    return {
        "max_depth": int(max_depth),
        "feature": [int(x) if x >= 0 else -1 for x in t.feature.tolist()],
        "threshold": [round(float(x), 6) for x in t.threshold.tolist()],
        "left": [int(x) for x in t.children_left.tolist()],
        "right": [int(x) for x in t.children_right.tolist()],
        "value": [round(float(v.flat[0]), 6) for v in t.value],
    }


# ==============================================================================
# BÖLÜM 1: KONUM-BAZLI 14-ÖZELLİKLİ ÇOKLU-HADİSE SINIFLANDIRICISI (ERA5 + CANLI)
# ==============================================================================
def fetch_historical_data_for_location(
    location: LocationConfig,
    start_date: str = "2020-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Her konum kendi koordinatından ERA5 arşiv + son 3 gün köprü verisini çeker."""
    if end_date is None:
        end_date = (datetime.now(TR_TZ) - timedelta(days=2)).strftime("%Y-%m-%d")

    hourly_vars = [
        "temperature_2m",
        "dew_point_2m",
        "relative_humidity_2m",
        "precipitation",
        "snowfall",
        "surface_pressure",
        "wind_speed_10m",
        "wind_gusts_10m",
        "wind_direction_10m",
        "cloud_cover",
        "cloud_cover_low",
        "cloud_cover_mid",
        "cloud_cover_high",
    ]

    url = "https://archive-api.open-meteo.com/v1/archive"
    cache_dir = os.path.join("data", "era5_cache")
    cache_path = os.path.join(cache_dir, f"era5_{location.key}.csv.gz")
    df_cached: pd.DataFrame | None = None
    fetch_start = start_date

    if os.path.exists(cache_path):
        try:
            tmp_c = pd.read_csv(cache_path, compression="gzip")
            if not tmp_c.empty and "time" in tmp_c.columns and len(tmp_c) >= 20000:
                tmp_c["time"] = pd.to_datetime(tmp_c["time"])
                df_cached = tmp_c.dropna(subset=["temperature_2m", "dew_point_2m", "wind_speed_10m"]).sort_values("time")
                last_c_dt = df_cached["time"].max()
                # Son 5 günü örtüşmeli çekerek ERA5 nihai düzeltmelerini yakala
                delta_start = (last_c_dt - timedelta(days=5)).strftime("%Y-%m-%d")
                if delta_start > start_date and delta_start <= end_date:
                    fetch_start = delta_start
        except Exception:
            df_cached = None

    params = {
        "latitude": location.lat,
        "longitude": location.lon,
        "start_date": fetch_start,
        "end_date": end_date,
        "hourly": hourly_vars,
        "timezone": "Europe/Istanbul",
    }

    mode_lbl = "artımlı delta" if df_cached is not None else "tam arşiv"
    print(f"[MetaCast Train] {location.display_name}: {fetch_start} -> {end_date} ({mode_lbl}) çekiliyor...")
    df_new: pd.DataFrame | None = None
    last_error: Exception | None = None

    for attempt in range(4):
        try:
            resp = requests.get(url, params=params, timeout=90)
            if resp.status_code == 429:
                wait_s = 20 * (attempt + 1)
                print(f"[MetaCast Train] {location.display_name} rate limit (429), {wait_s}s bekleniyor...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            hourly_payload = resp.json().get("hourly", {})
            if "time" not in hourly_payload or not hourly_payload["time"]:
                raise ValueError("API yanıtında 'time' alanı boş")
            df_new = pd.DataFrame(hourly_payload)
            df_new["time"] = pd.to_datetime(df_new["time"])
            df_new = df_new.dropna(subset=["temperature_2m", "dew_point_2m", "wind_speed_10m"])
            break
        except (requests.exceptions.RequestException, ValueError) as error:
            last_error = error
            print(f"[MetaCast Train] {location.display_name} deneme {attempt + 1}/4 başarısız: {error}")
            time.sleep(8)

    if df_cached is not None and df_new is not None:
        df_arch = (
            pd.concat([df_cached, df_new], ignore_index=True)
            .drop_duplicates(subset=["time"], keep="last")
            .sort_values("time")
            .reset_index(drop=True)
        )
    elif df_new is not None:
        df_arch = df_new.sort_values("time").reset_index(drop=True)
    elif df_cached is not None:
        print(f"[MetaCast Train] {location.display_name}: delta çekilemedi, mevcut ERA5 önbelleğiyle devam ediliyor.")
        df_arch = df_cached.reset_index(drop=True)
    else:
        raise last_error if last_error else RuntimeError(f"{location.display_name}: arşiv verisi alınamadı")

    try:
        os.makedirs(cache_dir, exist_ok=True)
        df_arch.to_csv(cache_path, index=False, compression="gzip")
    except Exception:
        pass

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
                df_bridge = df_bridge[df_bridge["time"] <= now_naive].dropna(
                    subset=["temperature_2m", "dew_point_2m", "wind_speed_10m"]
                )
                df_arch = (
                    pd.concat([df_arch, df_bridge], ignore_index=True)
                    .drop_duplicates(subset=["time"], keep="first")
                    .sort_values("time")
                )
    except Exception as bridge_err:
        print(f"[MetaCast Train] {location.display_name} köprü verisi uyarısı: {bridge_err}")

    return df_arch.reset_index(drop=True)


def build_features_and_labels(df: pd.DataFrame, lead_hours: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """t anındaki 14 fiziksel öncülden t+1..t+3 saatlik şiddetli hava olaylarını sızıntısız etiketler."""
    atm = extract_atmospheric_frame(df)
    X_all = build_hazard_feature_matrix(atm)

    wb = atm["wet_bulb_c"]
    heavy_snow_or_ice = (atm["snowfall"] >= 0.4) | ((atm["ec_p"] >= 0.8) & (wb <= 1.2))
    convective_rain_storm = (atm["ec_p"] >= 2.5) & (atm["ec_g"] >= 35.0)
    unblocked_windstorm = (atm["ec_g"] >= 48.0) & (atm["mountain_blockage"] < 0.65)
    severe_radiation_frost = (atm["ec_t"] <= -1.5) | (
        (atm["ec_t"] <= 0.5) & (atm["effective_ir_cloud"] <= 32.0) & (atm["ec_w"] <= 12.0)
    )

    raw_hazard = np.asarray(
        heavy_snow_or_ice | convective_rain_storm | unblocked_windstorm | severe_radiation_frost,
        dtype=float,
    )
    h_series = pd.Series(raw_hazard)
    y_lead = np.maximum.reduce([h_series.shift(-k).fillna(0.0).to_numpy() for k in range(1, lead_hours + 1)])

    X = X_all[:-lead_hours]
    y = y_lead[:-lead_hours]
    times_out = df["time"].iloc[:-lead_hours].reset_index(drop=True)

    months = times_out.dt.month.to_numpy()
    sample_weights = np.where(np.isin(months, [11, 12, 1, 2, 3, 4]), 3.0, 1.0)
    return X, y, sample_weights, times_out


def build_specialist_event_labels(df: pd.DataFrame, lead_hours: int = 3) -> dict[str, np.ndarray]:
    """6 ayrı meteorolojik hadise (don, kar, yağmur, sis/enverziyon, fırtına, oraj/dolu) için t+1..t+3 etiketleri üretir."""
    atm = extract_atmospheric_frame(df)
    wb = atm["wet_bulb_c"]

    raw_map = {
        "frost": (atm["ec_t"] <= -1.5) | ((atm["ec_t"] <= 0.5) & (atm["effective_ir_cloud"] <= 35.0) & (atm["ec_w"] <= 12.0)),
        "snow": (atm["snowfall"] >= 0.25) | ((atm["ec_p"] >= 0.4) & (wb <= 1.2)),
        "rain": (atm["ec_p"] >= 0.5) & (wb > 1.2) & (atm["snowfall"] < 0.2),
        "fog": (atm["dew_depression"] <= 1.6) & (atm["ec_w"] <= 11.0) & (atm["ec_p"] <= 0.15),
        "storm": (atm["ec_g"] >= 45.0) & (atm["mountain_blockage"] < 0.70),
        "convective": (atm["ec_p"] >= 2.0) & (atm["ec_g"] >= 32.0) & (atm["ec_t"] >= 4.0),
    }

    out: dict[str, np.ndarray] = {}
    for ev_key, cond in raw_map.items():
        s = pd.Series(np.asarray(cond, dtype=float))
        y_lead = np.maximum.reduce([s.shift(-k).fillna(0.0).to_numpy() for k in range(1, lead_hours + 1)])
        out[ev_key] = y_lead[:-lead_hours]
    return out


def train_specialist_event_models(
    X_hist: np.ndarray,
    df_hist: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    lead_hours: int = 3,
) -> dict[str, dict[str, Any]]:
    """Her istasyon için 6 ayrı olay uzman ML modelini (LogReg vs 50/50 Hibrit vs Saf GBDT) eğitip 2024 kör testinde sınar."""
    labels_map = build_specialist_event_labels(df_hist, lead_hours=lead_hours)
    X_tr = X_hist[train_mask]
    X_va = X_hist[val_mask]
    specialists: dict[str, dict[str, Any]] = {}

    for ev_key, y_all in labels_map.items():
        y_tr = y_all[train_mask]
        y_va = y_all[val_mask]
        pos_tr = int(np.sum(y_tr >= 0.5))
        pos_va = int(np.sum(y_va >= 0.5))
        if pos_tr < 30 or pos_va < 10:
            specialists[ev_key] = {"active": False, "reason": f"rare_event (tr={pos_tr}, val2024={pos_va})"}
            continue

        pos_ratio = min(6.0, max(1.0, (len(y_tr) - pos_tr) / max(1, pos_tr) * 0.25))
        w_sp = np.where(y_tr >= 0.5, pos_ratio, 1.0)

        # Aday 1: L2 Lojistik Regresyon
        w_vec, b_val, m_vec, s_vec = train_weighted_logistic_regression(X_tr, y_tr, w_sp, lr=0.04, epochs=900)
        p_tr_lr = predict_probs_from_components(X_tr, w_vec, b_val, m_vec, s_vec, None)
        thr_lr = find_optimal_threshold_probs(p_tr_lr, y_tr)
        p_va_lr = predict_probs_from_components(X_va, w_vec, b_val, m_vec, s_vec, None)
        met_lr = evaluate_probs_out_of_sample(p_va_lr, y_va, threshold=thr_lr)

        chosen_gbdt = None
        chosen_thr = thr_lr
        chosen_met = met_lr
        arch_sp = "logreg"

        # Aday 2 & 3: 50/50 Hibrit ve Saf GBDT (sabit keyfi karışım yok; 2024 kör testte en iyisi seçilir)
        if HAS_SKLEARN and len(y_tr) >= 500:
            try:
                clf_sp = GradientBoostingClassifier(
                    n_estimators=45,
                    learning_rate=0.08,
                    max_depth=3,
                    min_samples_leaf=25,
                    subsample=0.8,
                    random_state=42,
                )
                clf_sp.fit(X_tr, (y_tr >= 0.5).astype(int), sample_weight=w_sp)
                init_p = float(np.clip(np.average((y_tr >= 0.5).astype(float), weights=w_sp), 1e-4, 1.0 - 1e-4))
                init_logit = float(np.log(init_p / (1.0 - init_p)))
                base_trees = [serialize_sklearn_tree(est[0], max_depth=3) for est in clf_sp.estimators_]

                for cand_bw, cand_arch in ((0.5, "hybrid_50_50"), (1.0, "gbdt_pure")):
                    gbdt_cand = {
                        "n_features": int(X_tr.shape[1]),
                        "init_logit": round(init_logit, 6),
                        "learning_rate": 0.08,
                        "blend_weight": cand_bw,
                        "trees": base_trees,
                    }
                    p_tr_c = predict_probs_from_components(X_tr, w_vec, b_val, m_vec, s_vec, gbdt_cand)
                    thr_c = find_optimal_threshold_probs(p_tr_c, y_tr)
                    p_va_c = predict_probs_from_components(X_va, w_vec, b_val, m_vec, s_vec, gbdt_cand)
                    met_c = evaluate_probs_out_of_sample(p_va_c, y_va, threshold=thr_c)

                    if float(met_c.get("csi", 0.0)) > float(chosen_met.get("csi", 0.0)) + 0.005 and float(met_c.get("brier", 1.0)) <= (
                        float(met_lr.get("brier", 1.0)) + 0.005
                    ):
                        chosen_gbdt = gbdt_cand
                        chosen_thr = thr_c
                        chosen_met = met_c
                        arch_sp = cand_arch
            except Exception:
                pass

        # WMO/ECMWF Çift Güvenilirlik Kilidi: 2024 kör testinde CSI >= 0.30 VE Brier Skill Score (BSS) > 0.10
        is_ok = float(chosen_met.get("csi", 0.0)) >= 0.30 and float(chosen_met.get("bss", 0.0)) > 0.10
        sp_entry: dict[str, Any] = {
            "active": is_ok,
            "arch": arch_sp,
            "weights": np.round(w_vec, 6).tolist(),
            "bias": round(float(b_val), 6),
            "mean": np.round(m_vec, 6).tolist(),
            "std": np.round(s_vec, 6).tolist(),
            "threshold": round(float(chosen_thr), 4),
            "val_metrics": chosen_met,
        }
        if chosen_gbdt is not None and is_ok:
            sp_entry["gbdt"] = chosen_gbdt
        specialists[ev_key] = sp_entry

    return specialists


def _row_has_verified_hazard(
    obs_gust_kmh: float | None,
    obs_wind_kmh: float | None,
    obs_temp_c: float | None,
    hazards_str: str,
    m_blk: float,
    precip_ref: float,
    snow_ref: float,
    ir_cloud_ref: float = 50.0,
    wind_ref: float = 10.0,
) -> bool:
    hazards_upper = str(hazards_str or "").upper()
    metar_severe = any(k in hazards_upper for k in ("KAR", "ORAJ", "DOLU", "SİS", "SIS"))
    # Sürekli rüzgâr (MGM ws*3.6) için Beaufort kuvvetli rüzgâr eşiği (~34 km/s), hamle için 48 km/s
    gust_severe = obs_gust_kmh is not None and obs_gust_kmh >= 48.0 and m_blk < 0.65
    sustained_severe = obs_wind_kmh is not None and obs_wind_kmh >= 34.0 and m_blk < 0.65
    snow_severe = (snow_ref >= 0.4) or (precip_ref >= 0.8 and obs_temp_c is not None and obs_temp_c <= 1.2)
    eff_g = obs_gust_kmh if obs_gust_kmh is not None else ((obs_wind_kmh * 1.45) if obs_wind_kmh is not None else 0.0)
    conv_severe = precip_ref >= 2.5 and eff_g >= 35.0
    eff_w = obs_wind_kmh if obs_wind_kmh is not None else wind_ref
    frost_severe = (obs_temp_c is not None) and (
        (obs_temp_c <= -1.5) or (obs_temp_c <= 0.5 and ir_cloud_ref <= 32.0 and eff_w <= 12.0)
    )
    return bool(metar_severe or gust_severe or sustained_severe or snow_severe or conv_severe or frost_severe)


def load_live_samples_metar(df_hist: pd.DataFrame, lead_hours: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Erhaç (LTAT) için gerçek METAR gözlemlerinden 14 özellikli canlı eğitim örnekleri üretir."""
    n_feat = len(HAZARD_FEATURE_METADATA)
    if not os.path.exists(DB_PATH) or df_hist.empty:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))

    try:
        conn = sqlite3.connect(DB_PATH)
        df_logs = pd.read_sql_query(
            "SELECT timestamp, obs_gust, obs_temp, active_hazards FROM validation_logs "
            "WHERE obs_gust IS NOT NULL OR obs_temp IS NOT NULL OR active_hazards IS NOT NULL",
            conn,
        )
        conn.close()
    except Exception:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))

    if df_logs.empty:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))

    df_logs["hour_key"] = pd.to_datetime(df_logs["timestamp"], errors="coerce").dt.floor("h")
    df_logs = df_logs.dropna(subset=["hour_key"]).drop_duplicates(subset=["hour_key"], keep="last")

    atm_hist = extract_atmospheric_frame(df_hist)
    X_hist_all = build_hazard_feature_matrix(atm_hist)
    time_to_idx = {pd.Timestamp(t): idx for idx, t in enumerate(df_hist["time"])}

    obs_by_hour: dict[pd.Timestamp, dict[str, Any]] = {}
    for _, r in df_logs.iterrows():
        hk = pd.Timestamp(r["hour_key"])
        idx = time_to_idx.get(hk)
        if idx is None:
            continue
        g_val = float(r["obs_gust"]) if pd.notna(r.get("obs_gust")) else None
        t_val = float(r["obs_temp"]) if pd.notna(r.get("obs_temp")) else float(atm_hist["ec_t"][idx])
        haz = str(r.get("active_hazards") or "")
        obs_by_hour[hk] = {
            "idx": idx,
            "obs_gust": g_val,
            "obs_temp": t_val,
            "hazards": haz,
            "hazard_true": _row_has_verified_hazard(
                g_val,
                None,
                t_val,
                haz,
                float(atm_hist["mountain_blockage"][idx]),
                float(atm_hist["ec_p"][idx]),
                float(atm_hist["snowfall"][idx]),
                float(atm_hist["effective_ir_cloud"][idx]),
                float(atm_hist["ec_w"][idx]),
            ),
        }

    max_hist_time = df_hist["time"].max()
    X_live, y_live, w_live = [], [], []
    for hk, cur in obs_by_hour.items():
        future_keys = [hk + timedelta(hours=k) for k in range(1, lead_hours + 1)]
        if max(future_keys) > max_hist_time:
            continue
        idx = cur["idx"]
        x_vec = X_hist_all[idx].copy()
        obs_t = cur["obs_temp"]
        obs_g = cur["obs_gust"] if cur["obs_gust"] is not None else float(atm_hist["ec_g"][idx])
        w_spd = float(atm_hist["ec_w"][idx])
        x_vec[3] = float(np.clip(obs_g / (w_spd + 1e-5), 1.0, 5.0))
        haz_up = cur["hazards"].upper()
        if "KAR" in haz_up:
            x_vec[4] = 1.0
        if "DOLU" in haz_up:
            x_vec[5] = 1.0
        x_vec[6] = 1.0 if (obs_t <= 1.5 and atm_hist["effective_ir_cloud"][idx] <= 38.0 and w_spd <= 14.0) else 0.0
        x_vec[7] = float(np.clip(obs_t - float(atm_hist["dew_c"][idx]), 0.0, 25.0))
        x_vec[8] = float(compute_stull_wet_bulb(np.array([obs_t]), np.array([atm_hist["rh_pct"][idx]]))[0])

        future_hazard = False
        for fk in future_keys:
            if fk in obs_by_hour:
                if obs_by_hour[fk]["hazard_true"]:
                    future_hazard = True
                    break
            elif fk in time_to_idx:
                f_idx = time_to_idx[fk]
                if _row_has_verified_hazard(
                    float(atm_hist["ec_g"][f_idx]),
                    float(atm_hist["ec_w"][f_idx]),
                    float(atm_hist["ec_t"][f_idx]),
                    "",
                    float(atm_hist["mountain_blockage"][f_idx]),
                    float(atm_hist["ec_p"][f_idx]),
                    float(atm_hist["snowfall"][f_idx]),
                    float(atm_hist["effective_ir_cloud"][f_idx]),
                    float(atm_hist["ec_w"][f_idx]),
                ):
                    future_hazard = True
                    break

        X_live.append(x_vec)
        y_live.append(1.0 if future_hazard else 0.0)
        w_live.append(6.0)

    if not X_live:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))
    return np.asarray(X_live, dtype=float), np.asarray(y_live, dtype=float), np.asarray(w_live, dtype=float)


def load_live_samples_mgm(
    location: LocationConfig,
    df_hist: pd.DataFrame,
    lead_hours: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Erhaç dışındaki 15 istasyon için kendi `feed_staind` MGM gözlemlerinden (rasatT UTC->TR, ws*3.6 km/s) örnek üretir."""
    n_feat = len(HAZARD_FEATURE_METADATA)
    if not location.mgm_feed_staind or not os.path.exists(DB_PATH) or df_hist.empty:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))

    try:
        conn = sqlite3.connect(DB_PATH)
        df_mgm = pd.read_sql_query(
            "SELECT rasat_t_raw, tarih_raw, captured_at_utc, raw_fields_json "
            "FROM mgm_raw_observations WHERE feed_staind = ?",
            conn,
            params=(location.mgm_feed_staind,),
        )
        conn.close()
    except Exception:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))

    if df_mgm.empty:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))

    obs_by_hour: dict[pd.Timestamp, dict[str, Any]] = {}
    for _, row in df_mgm.iterrows():
        try:
            fields = json.loads(row["raw_fields_json"])
        except Exception:
            continue
        parsed = parse_mgm_observation_fields(fields)
        if parsed["temp_c"] is None:
            continue

        # Önce gerçek sensör rasat zamanını (UTC -> TR saati) kullan, yoksa indirme zamanına düş
        dt_utc = parse_mgm_utc_timestamp(row.get("rasat_t_raw")) or parse_mgm_utc_timestamp(row.get("tarih_raw"))
        if dt_utc is None:
            ts_cap = pd.to_datetime(row.get("captured_at_utc"), utc=True, errors="coerce")
            if pd.isna(ts_cap):
                continue
            dt_utc = ts_cap.to_pydatetime()

        hk = pd.Timestamp(dt_utc.astimezone(TR_TZ).replace(tzinfo=None)).floor("h")
        obs_by_hour[hk] = {
            "obs_temp": float(parsed["temp_c"]),
            "obs_wind_kmh": parsed["wind_kmh"],
            "obs_rh": parsed["humidity_pct"],
        }

    if not obs_by_hour:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))

    atm_hist = extract_atmospheric_frame(df_hist)
    X_hist_all = build_hazard_feature_matrix(atm_hist)
    time_to_idx = {pd.Timestamp(t): idx for idx, t in enumerate(df_hist["time"])}
    max_hist_time = df_hist["time"].max()

    X_live, y_live, w_live = [], [], []
    for hk, cur_obs in obs_by_hour.items():
        idx = time_to_idx.get(hk)
        if idx is None:
            continue
        future_keys = [hk + timedelta(hours=k) for k in range(1, lead_hours + 1)]
        if max(future_keys) > max_hist_time:
            continue

        x_vec = X_hist_all[idx].copy()
        obs_t = cur_obs["obs_temp"]
        obs_w = cur_obs["obs_wind_kmh"] if cur_obs["obs_wind_kmh"] is not None else float(atm_hist["ec_w"][idx])
        obs_rh = cur_obs["obs_rh"] if cur_obs["obs_rh"] is not None else float(atm_hist["rh_pct"][idx])

        x_vec[0] = obs_w
        x_vec[6] = 1.0 if (obs_t <= 1.5 and atm_hist["effective_ir_cloud"][idx] <= 38.0 and obs_w <= 14.0) else 0.0
        x_vec[8] = float(compute_stull_wet_bulb(np.array([obs_t]), np.array([obs_rh]))[0])

        future_hazard = False
        for fk in future_keys:
            f_idx = time_to_idx.get(fk)
            if f_idx is None:
                continue
            if fk in obs_by_hour:
                fut_t = obs_by_hour[fk]["obs_temp"]
                fut_w = obs_by_hour[fk]["obs_wind_kmh"]
                fut_g = None
            else:
                fut_t = float(atm_hist["ec_t"][f_idx])
                fut_w = float(atm_hist["ec_w"][f_idx])
                fut_g = float(atm_hist["ec_g"][f_idx])

            if _row_has_verified_hazard(
                fut_g,
                fut_w,
                fut_t,
                "",
                float(atm_hist["mountain_blockage"][f_idx]),
                float(atm_hist["ec_p"][f_idx]),
                float(atm_hist["snowfall"][f_idx]),
                float(atm_hist["effective_ir_cloud"][f_idx]),
                float(atm_hist["ec_w"][f_idx]),
            ):
                future_hazard = True
                break

        X_live.append(x_vec)
        y_live.append(1.0 if future_hazard else 0.0)
        w_live.append(5.0)

    if not X_live:
        return np.empty((0, n_feat)), np.empty((0,)), np.empty((0,))
    return np.asarray(X_live, dtype=float), np.asarray(y_live, dtype=float), np.asarray(w_live, dtype=float)


def train_weighted_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray,
    lr: float = 0.09,
    epochs: int = 2600,
    l2_reg: float = 0.012,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    # İkili (0/1) bayrak sütunlarını ölçekleme dışında bırak
    for bin_idx in (4, 5, 6):
        if bin_idx < X.shape[1]:
            mean[bin_idx] = 0.0
            std[bin_idx] = 1.0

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
        grad_b = float(np.mean(errors))
        weights -= cur_lr * grad_w
        bias -= cur_lr * grad_b

    return weights, float(bias), mean, std


def train_optional_gbdt_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
) -> dict[str, Any] | None:
    """Doğrusal olmayan özellik etkileşimlerini yakalayan sığ GBDT sınıflandırıcısı eğitir ve JSON'a çevirir."""
    if not HAS_SKLEARN or len(y_train) < 500 or np.sum(y_train == 1) < 25:
        return None
    try:
        n_pos = float(np.sum(y_train == 1))
        n_neg = float(np.sum(y_train == 0))
        pos_boost = float(np.clip(np.sqrt(n_neg / max(n_pos, 1.0)), 2.0, 6.0))
        eff_w = np.where(y_train == 1, w_train * pos_boost, w_train)

        clf = GradientBoostingClassifier(
            n_estimators=55,
            learning_rate=0.075,
            max_depth=3,
            min_samples_leaf=40,
            subsample=0.8,
            random_state=42,
        )
        clf.fit(X_train, y_train.astype(int), sample_weight=eff_w)

        # Başlangıç log-odds (prior) değerini çıkar
        init_prob = float(np.clip(np.average(y_train, weights=eff_w), 1e-4, 1.0 - 1e-4))
        if hasattr(clf.init_, "class_prior_"):
            p1 = float(np.clip(clf.init_.class_prior_[1], 1e-5, 1.0 - 1e-5))
            init_logit = math.log(p1 / (1.0 - p1))
        else:
            init_logit = math.log(init_prob / (1.0 - init_prob))

        trees_json = [serialize_sklearn_tree(est[0], max_depth=3) for est in clf.estimators_]
        return {
            "n_features": int(X_train.shape[1]),
            "init_logit": round(float(init_logit), 6),
            "learning_rate": 0.075,
            "blend_weight": 0.55,
            "trees": trees_json,
        }
    except Exception as err:
        print(f"[GBDT Train] Uyarı: {err}")
        return None


def predict_probs_from_components(
    X: np.ndarray,
    weights: np.ndarray,
    bias: float,
    mean: np.ndarray,
    std: np.ndarray,
    gbdt_spec: dict[str, Any] | None = None,
) -> np.ndarray:
    X_norm = (X - mean) / np.maximum(std, 1e-8)
    lr_prob = np.asarray(sigmoid(np.dot(X_norm, weights) + bias), dtype=float)
    if gbdt_spec and gbdt_spec.get("trees"):
        raw = np.full(X.shape[0], float(gbdt_spec["init_logit"]), dtype=float)
        lr_g = float(gbdt_spec["learning_rate"])
        for t in gbdt_spec["trees"]:
            raw += lr_g * eval_json_tree(t, X)
        gb_prob = np.asarray(sigmoid(raw), dtype=float)
        alpha = float(gbdt_spec.get("blend_weight", 0.55))
        return alpha * gb_prob + (1.0 - alpha) * lr_prob
    return lr_prob


def find_optimal_threshold_probs(probs: np.ndarray, y_cal: np.ndarray) -> float:
    if len(y_cal) == 0 or np.sum(y_cal == 1) == 0:
        return 0.35
    y_true = y_cal.astype(int)
    best_thr, best_csi = 0.35, -1.0
    fallback_thr, fallback_csi = 0.35, -1.0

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
            fallback_csi, fallback_thr = csi, float(thr)
        if far <= 0.65 and csi > best_csi:
            best_csi, best_thr = csi, float(thr)

    return round(best_thr if best_csi >= 0 else fallback_thr, 4)


def evaluate_probs_out_of_sample(probs: np.ndarray, y_val: np.ndarray, threshold: float = 0.35) -> dict[str, Any]:
    if len(y_val) == 0:
        return {}
    preds = (probs >= float(threshold)).astype(int)
    y_true = y_val.astype(int)

    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))

    brier = float(np.mean((probs - y_true) ** 2))
    clim_p = float(np.mean(y_true))
    brier_clim = float(np.mean((clim_p - y_true) ** 2))
    bss = (1.0 - brier / brier_clim) if brier_clim > 1e-8 else 0.0
    pod = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    far = (fp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    csi = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "brier": round(brier, 4),
        "bss": round(bss, 4),
        "pod": round(pod, 1),
        "far": round(far, 1),
        "csi": round(csi, 3),
        "threshold": round(float(threshold), 4),
    }


def save_weights_for_location(
    location: LocationConfig,
    weights: np.ndarray,
    bias: float,
    mean: np.ndarray,
    std: np.ndarray,
    total_records: int,
    live_records: int,
    val_metrics: dict[str, Any],
    optimal_threshold: float,
    gbdt_spec: dict[str, Any] | None = None,
    specialist_models: dict[str, dict[str, Any]] | None = None,
) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    payload: dict[str, Any] = {
        "location_key": location.key,
        "location_display_name": location.display_name,
        "ground_truth_source": location.ground_truth_source,
        "feature_names": [m["key"] for m in HAZARD_FEATURE_METADATA[: len(weights)]],
        "weights": np.round(weights, 6).tolist(),
        "bias": round(float(bias), 6),
        "mean": np.round(mean, 6).tolist(),
        "std": np.round(std, 6).tolist(),
        "optimal_threshold": round(float(optimal_threshold), 4),
        "last_calibrated_timestamp": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
        "total_logs_trained": int(total_records),
        "live_station_records": int(live_records),
        "validation_metrics": val_metrics or {},
        "season_profile": SEASON_PROFILE_V6,
    }
    if gbdt_spec:
        payload["gbdt_classifier"] = gbdt_spec
    if specialist_models:
        payload["specialist_models"] = specialist_models

    out_path = os.path.join(MODELS_DIR, f"weights_{location.key}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[MetaCast Train] {location.display_name} hadise modeli kaydedildi -> {out_path}")

    if location.key == "erhac":
        legacy_path = os.path.join(MODELS_DIR, "metacast_weights.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


def retrain_location_hazard(location: LocationConfig, lead_hours: int = 3) -> str:
    df_hist = fetch_historical_data_for_location(location)
    X_hist, y_hist, w_hist, times_hist = build_features_and_labels(df_hist, lead_hours=lead_hours)

    val_mask = (times_hist.dt.year == 2024).to_numpy()
    purge_mask = (
        ((times_hist >= pd.Timestamp("2023-12-31 21:00:00")) & (times_hist < pd.Timestamp("2024-01-01 03:00:00")))
        | ((times_hist >= pd.Timestamp("2024-12-31 21:00:00")) & (times_hist < pd.Timestamp("2025-01-01 03:00:00")))
    ).to_numpy()
    train_mask = (~val_mask) & (~purge_mask)

    X_train, y_train, w_train = X_hist[train_mask], y_hist[train_mask], w_hist[train_mask]
    X_val, y_val = X_hist[val_mask], y_hist[val_mask]

    if location.ground_truth_source == "metar":
        X_live, y_live, w_live = load_live_samples_metar(df_hist, lead_hours=lead_hours)
    elif location.ground_truth_source == "mgm":
        X_live, y_live, w_live = load_live_samples_mgm(location, df_hist, lead_hours=lead_hours)
    else:
        X_live = np.empty((0, X_hist.shape[1]))
        y_live = np.empty((0,))
        w_live = np.empty((0,))

    extra_logs = len(X_live)
    if extra_logs > 0:
        X_train = np.vstack([X_train, X_live])
        y_train = np.concatenate([y_train, y_live])
        w_train = np.concatenate([w_train, w_live])

    # Aday 1: 14-Özellikli Lojistik Regresyon
    weights, bias, mean, std = train_weighted_logistic_regression(X_train, y_train, w_train)
    probs_tr_lr = predict_probs_from_components(X_train, weights, bias, mean, std, None)
    thr_lr = find_optimal_threshold_probs(probs_tr_lr, y_train)
    probs_val_lr = predict_probs_from_components(X_val, weights, bias, mean, std, None)
    metrics_lr = evaluate_probs_out_of_sample(probs_val_lr, y_val, threshold=thr_lr)

    # Aday 2: Lojistik Regresyon + GBDT Doğrusal-Olmayan Hibrit Topluluk (yalnızca 2024 kör testi geçerse kabul edilir!)
    gbdt_spec = train_optional_gbdt_classifier(X_train, y_train, w_train)
    chosen_gbdt = None
    chosen_thr = thr_lr
    chosen_metrics = metrics_lr
    arch_tag = "LogReg-14F"

    if gbdt_spec is not None:
        probs_tr_hyb = predict_probs_from_components(X_train, weights, bias, mean, std, gbdt_spec)
        thr_hyb = find_optimal_threshold_probs(probs_tr_hyb, y_train)
        probs_val_hyb = predict_probs_from_components(X_val, weights, bias, mean, std, gbdt_spec)
        metrics_hyb = evaluate_probs_out_of_sample(probs_val_hyb, y_val, threshold=thr_hyb)

        if metrics_hyb.get("csi", 0.0) >= metrics_lr.get("csi", 0.0) and metrics_hyb.get("brier", 1.0) <= (
            metrics_lr.get("brier", 1.0) + 0.003
        ):
            chosen_gbdt = gbdt_spec
            chosen_thr = thr_hyb
            chosen_metrics = metrics_hyb
            arch_tag = "Hybrid(LogReg+GBDT)-14F"

    # Aday 3: 6 Ayrı Olay Uzman ML Modeli (Don, Kar, Yağmur, Sis/Enverziyon, Fırtına, Oraj/Dolu)
    specialist_models = train_specialist_event_models(
        X_hist, df_hist, train_mask, val_mask, lead_hours=lead_hours
    )
    active_sp_cnt = sum(1 for v in specialist_models.values() if v.get("active"))

    save_weights_for_location(
        location,
        weights,
        bias,
        mean,
        std,
        total_records=len(X_train),
        live_records=extra_logs,
        val_metrics=chosen_metrics,
        optimal_threshold=chosen_thr,
        gbdt_spec=chosen_gbdt,
        specialist_models=specialist_models,
    )
    return (
        f"{location.display_name} [{arch_tag}]: {len(X_train)} kayıt, {extra_logs} canlı "
        f"({location.ground_truth_source}), eşik={chosen_thr:.2f}, 2024 CSI={chosen_metrics.get('csi', 0.0):.3f}, "
        f"uzman_ML={active_sp_cnt}/6"
    )


# ==============================================================================
# BÖLÜM 2: SAYISAL MOS REGRESYON MODELLERİ (HISTORICAL FORECAST API + GERÇEK GÖZLEM)
# ==============================================================================
def fetch_iem_metar_archive_erhac(days_back: int = 730) -> pd.DataFrame:
    """Erhaç (LTAT) için Iowa State Mesonet (IEM) resmi saatlik METAR arşivini çeker (son 2 yıl, 4 mevsim dengeli)."""
    end_dt = datetime.now(TR_TZ)
    start_dt = end_dt - timedelta(days=days_back)
    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    params = {
        "station": "LTAT",
        "data": ["tmpc", "sknt", "gust", "wxcodes"],
        "year1": start_dt.year,
        "month1": start_dt.month,
        "day1": start_dt.day,
        "year2": end_dt.year,
        "month2": end_dt.month,
        "day2": end_dt.day,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "elev": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
        "report_type": "3",
    }
    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        lines = [ln for ln in resp.text.splitlines() if ln and not ln.startswith("#")]
        if len(lines) < 20:
            return pd.DataFrame()
        import io
        df_raw = pd.read_csv(io.StringIO("\n".join(lines)), na_values=["M", "T", ""])
        if "valid" not in df_raw.columns:
            return pd.DataFrame()
        ts_utc = pd.to_datetime(df_raw["valid"], utc=True, errors="coerce")
        valid_mask = ts_utc.notna()
        df_raw = df_raw.loc[valid_mask].copy()
        ts_tr = ts_utc.loc[valid_mask].dt.tz_convert(TR_TZ).dt.tz_localize(None).dt.floor("h")

        def _parse_wx_phase(wx: Any) -> str | None:
            if pd.isna(wx):
                return None
            tok = str(wx).upper()
            if "RASN" in tok or "SNRA" in tok or "PL" in tok or "SG" in tok or "GS" in tok:
                return "sleet"
            if "SN" in tok:
                return "snow"
            if "RA" in tok or "DZ" in tok:
                return "rain"
            return None

        tmpc = pd.to_numeric(df_raw.get("tmpc"), errors="coerce")
        sknt = pd.to_numeric(df_raw.get("sknt"), errors="coerce")
        gust = pd.to_numeric(df_raw.get("gust"), errors="coerce")
        phase = df_raw.get("wxcodes", pd.Series([None] * len(df_raw))).apply(_parse_wx_phase)

        out = pd.DataFrame({
            "time": ts_tr.values,
            "obs_temp_c": tmpc.values,
            "obs_wind_kmh": (sknt * 1.852).values,
            "obs_gust_kmh": (gust * 1.852).values,
            "obs_phase": phase.values,
        })
        out = out.dropna(subset=["obs_temp_c", "obs_wind_kmh", "obs_gust_kmh", "obs_phase"], how="all")
        print(f"[IEM METAR] LTAT (Erhaç): {len(out)} saatlik resmi arşiv gözlemi alındı ({start_dt.strftime('%Y-%m-%d')} -> {end_dt.strftime('%Y-%m-%d')}).")
        return out
    except Exception as err:
        print(f"[IEM METAR] LTAT arşivi çekilemedi (yerel DB ile devam): {err}")
        return pd.DataFrame()


def collect_ground_truth_hourly(location: LocationConfig) -> pd.DataFrame:
    """Konumun veritabanındaki tüm gerçek saatlik sıcaklık/rüzgâr/hamle gözlemlerini birleştirir."""
    rows: list[dict[str, Any]] = []
    iem_df = fetch_iem_metar_archive_erhac(days_back=365) if location.key == "erhac" else pd.DataFrame()

    if not os.path.exists(DB_PATH):
        if not iem_df.empty:
            return iem_df.sort_values("time").groupby("time", as_index=False).last().reset_index(drop=True)
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        if location.ground_truth_source == "metar" and "validation_logs" in tables:
            df_v = pd.read_sql_query(
                "SELECT timestamp, obs_temp, obs_gust FROM validation_logs "
                "WHERE obs_temp IS NOT NULL OR obs_gust IS NOT NULL",
                conn,
            )
            for _, r in df_v.iterrows():
                ts = pd.to_datetime(r["timestamp"], errors="coerce")
                if pd.isna(ts):
                    continue
                rows.append({
                    "time": ts.floor("h"),
                    "obs_temp_c": float(r["obs_temp"]) if pd.notna(r["obs_temp"]) else None,
                    "obs_wind_kmh": None,
                    "obs_gust_kmh": float(r["obs_gust"]) if pd.notna(r["obs_gust"]) else None,
                })

        if location.ground_truth_source == "mgm" and location.mgm_feed_staind and "mgm_raw_observations" in tables:
            df_m = pd.read_sql_query(
                "SELECT rasat_t_raw, tarih_raw, captured_at_utc, raw_fields_json "
                "FROM mgm_raw_observations WHERE feed_staind = ?",
                conn,
                params=(location.mgm_feed_staind,),
            )
            for _, r in df_m.iterrows():
                try:
                    fields = json.loads(r["raw_fields_json"])
                except Exception:
                    continue
                parsed = parse_mgm_observation_fields(fields)
                if parsed["temp_c"] is None and parsed["wind_kmh"] is None:
                    continue
                dt_utc = parse_mgm_utc_timestamp(r.get("rasat_t_raw")) or parse_mgm_utc_timestamp(r.get("tarih_raw"))
                if dt_utc is None:
                    ts_c = pd.to_datetime(r.get("captured_at_utc"), utc=True, errors="coerce")
                    if pd.isna(ts_c):
                        continue
                    dt_utc = ts_c.to_pydatetime()
                ts_tr = pd.Timestamp(dt_utc.astimezone(TR_TZ).replace(tzinfo=None)).floor("h")
                rows.append({
                    "time": ts_tr,
                    "obs_temp_c": parsed["temp_c"],
                    "obs_wind_kmh": parsed["wind_kmh"],
                    "obs_gust_kmh": None,
                })

        if "station_hourly_verification" in tables:
            df_s = pd.read_sql_query(
                "SELECT hour_tr, obs_temp_c, obs_wind_kmh, obs_gust_kmh "
                "FROM station_hourly_verification WHERE location_key = ? "
                "AND (obs_temp_c IS NOT NULL OR obs_wind_kmh IS NOT NULL OR obs_gust_kmh IS NOT NULL)",
                conn,
                params=(location.key,),
            )
            for _, r in df_s.iterrows():
                ts = pd.to_datetime(r["hour_tr"], errors="coerce")
                if pd.isna(ts):
                    continue
                rows.append({
                    "time": ts.floor("h"),
                    "obs_temp_c": float(r["obs_temp_c"]) if pd.notna(r["obs_temp_c"]) else None,
                    "obs_wind_kmh": float(r["obs_wind_kmh"]) if pd.notna(r["obs_wind_kmh"]) else None,
                    "obs_gust_kmh": float(r["obs_gust_kmh"]) if pd.notna(r["obs_gust_kmh"]) else None,
                })
    finally:
        conn.close()

    if not rows and iem_df.empty:
        return pd.DataFrame()

    parts: list[pd.DataFrame] = []
    if not iem_df.empty:
        parts.append(iem_df)
    if rows:
        db_df = pd.DataFrame(rows)
        if "obs_phase" not in db_df.columns:
            db_df["obs_phase"] = None
        parts.append(db_df)

    df_obs = pd.concat(parts, ignore_index=True).sort_values("time")
    df_obs = df_obs.groupby("time", as_index=False).last()
    return df_obs.reset_index(drop=True)


def fetch_historical_nwp_for_window(location: LocationConfig, start_date: str, end_date: str) -> pd.DataFrame | None:
    """Open-Meteo Historical Forecast API üzerinden geçmiş gerçek ECMWF+GFS+ICON tahminlerini (90 günlük hafif parçalarla) çeker."""
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    if pd.isna(start_dt) or pd.isna(end_dt) or start_dt > end_dt:
        return None

    chunks: list[pd.DataFrame] = []
    cur_start = start_dt
    while cur_start <= end_dt:
        cur_end = min(end_dt, cur_start + timedelta(days=89))
        params = {
            "latitude": location.lat,
            "longitude": location.lon,
            "start_date": cur_start.strftime("%Y-%m-%d"),
            "end_date": cur_end.strftime("%Y-%m-%d"),
            "hourly": [
                "temperature_2m",
                "dew_point_2m",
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
                "wind_speed_850hPa",
                "boundary_layer_height",
                "freezing_level_height",
            ],
            "models": ["ecmwf_ifs", "gfs_seamless", "icon_seamless"],
            "timezone": "Europe/Istanbul",
        }
        chunk_df = None
        for attempt in range(3):
            try:
                resp = requests.get(url, params=params, timeout=60)
                if resp.status_code == 429:
                    time.sleep(15 * (attempt + 1))
                    continue
                resp.raise_for_status()
                hourly = resp.json().get("hourly", {})
                if not hourly or not hourly.get("time"):
                    break
                chunk_df = pd.DataFrame(hourly)
                chunk_df["time"] = pd.to_datetime(chunk_df["time"])
                break
            except Exception as err:
                if attempt == 2:
                    print(f"[MOS NWP] {location.display_name} geçmiş NWP ({cur_start.strftime('%Y-%m-%d')}) çekilemedi: {err}")
                time.sleep(4)
        if chunk_df is not None and not chunk_df.empty:
            chunks.append(chunk_df)
        cur_start = cur_end + timedelta(days=1)
        if cur_start <= end_dt:
            time.sleep(3)

    if not chunks:
        return None
    df_all = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df_all


def _fit_best_residual_regressor(
    X: np.ndarray,
    y_obs: np.ndarray,
    y_ecmwf: np.ndarray,
    y_nwp_baseline: np.ndarray,
    feature_names: list[str],
    clip_abs: float = 8.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Kronolojik kör test (son %25 + 6 saat embargo) ile RidgeCV ve GBRT modellerini yarıştırır."""
    n = len(y_obs)
    if n < MIN_NUMERICAL_TRAIN_HOURS or not HAS_SKLEARN:
        return {"active": False, "reason": f"insufficient_samples ({n} < {MIN_NUMERICAL_TRAIN_HOURS})"}, {"samples": n}

    residuals = np.clip(y_obs - y_ecmwf, -clip_abs, clip_abs)
    split_idx = int(n * 0.75)
    embargo = min(6, max(1, n // 30))
    val_start = min(n - 12, split_idx + embargo)
    if val_start <= 30 or (n - val_start) < 16:
        return {"active": False, "reason": "split_too_small"}, {"samples": n}

    X_tr, r_tr = X[:split_idx], residuals[:split_idx]
    X_va = X[val_start:]
    y_va_true = y_obs[val_start:]
    ec_va = y_ecmwf[val_start:]
    base_va = y_nwp_baseline[val_start:]

    nwp_mae = float(np.mean(np.abs(base_va - y_va_true)))
    ec_mae = float(np.mean(np.abs(ec_va - y_va_true)))
    ref_mae = min(nwp_mae, ec_mae)

    # Yumuşak yakın dönem ağırlıklandırması (yarı ömür 45 gün, taban 0.45):
    # Yalnızca kör testte ağırlıksız adayı geçerse seçilir; yanlılık riski sıfırdır.
    idx_age_tr = np.maximum(0.0, (split_idx - 1 - np.arange(split_idx, dtype=float)) / 24.0)
    sw_tr = 0.45 + 0.55 * np.exp(-idx_age_tr / 45.0)
    idx_age_all = np.maximum(0.0, (n - 1 - np.arange(n, dtype=float)) / 24.0)
    sw_all = 0.45 + 0.55 * np.exp(-idx_age_all / 45.0)

    # Aday 1a: Ağırlıksız RidgeCV
    mean_tr = X_tr.mean(axis=0)
    std_tr = X_tr.std(axis=0) + 1e-6
    X_tr_n = (X_tr - mean_tr) / std_tr
    X_va_n = (X_va - mean_tr) / std_tr

    ridge = RidgeCV(alphas=np.logspace(-1, 3.5, 20))
    ridge.fit(X_tr_n, r_tr)
    pred_va_ridge = ec_va + np.clip(ridge.predict(X_va_n), -clip_abs, clip_abs)
    mae_ridge = float(np.mean(np.abs(pred_va_ridge - y_va_true)))

    best_type = "ridge"
    best_weighted = False
    best_mae = mae_ridge

    # Aday 1b: Yakın dönem ağırlıklı RidgeCV
    ridge_w = RidgeCV(alphas=np.logspace(-1, 3.5, 20))
    ridge_w.fit(X_tr_n, r_tr, sample_weight=sw_tr)
    pred_va_ridge_w = ec_va + np.clip(ridge_w.predict(X_va_n), -clip_abs, clip_abs)
    mae_ridge_w = float(np.mean(np.abs(pred_va_ridge_w - y_va_true)))
    if mae_ridge_w < best_mae - 0.005:
        best_type = "ridge"
        best_weighted = True
        best_mae = mae_ridge_w

    # Aday 2a & 2b: Sığ GBRT (yalnızca >= 220 saat veri biriktiğinde aşırı uyumu önlemek için açılır)
    mae_gbrt = None
    if n >= 220:
        gbrt = GradientBoostingRegressor(
            loss="huber",
            n_estimators=55,
            learning_rate=0.065,
            max_depth=2,
            min_samples_leaf=18,
            subsample=0.8,
            random_state=42,
        )
        gbrt.fit(X_tr, r_tr)
        pred_va_gbrt = ec_va + np.clip(gbrt.predict(X_va), -clip_abs, clip_abs)
        mae_gbrt = float(np.mean(np.abs(pred_va_gbrt - y_va_true)))
        if mae_gbrt < best_mae - 0.01:
            best_type = "gbrt"
            best_weighted = False
            best_mae = mae_gbrt

        gbrt_w = GradientBoostingRegressor(
            loss="huber",
            n_estimators=55,
            learning_rate=0.065,
            max_depth=2,
            min_samples_leaf=18,
            subsample=0.8,
            random_state=42,
        )
        gbrt_w.fit(X_tr, r_tr, sample_weight=sw_tr)
        pred_va_gbrt_w = ec_va + np.clip(gbrt_w.predict(X_va), -clip_abs, clip_abs)
        mae_gbrt_w = float(np.mean(np.abs(pred_va_gbrt_w - y_va_true)))
        if mae_gbrt_w < best_mae - 0.01:
            best_type = "gbrt"
            best_weighted = True
            best_mae = mae_gbrt_w
            mae_gbrt = mae_gbrt_w

    metrics_out = {
        "samples": int(n),
        "val_samples": int(len(y_va_true)),
        "ecmwf_val_mae": round(ec_mae, 3),
        "nwp_blend_val_mae": round(nwp_mae, 3),
        "ml_val_mae": round(best_mae, 3),
        "mean_raw_bias": round(float(np.mean(y_ecmwf - y_obs)), 3),
        "selected_arch": f"{best_type}{'_recency' if best_weighted else ''}",
    }
    if mae_gbrt is not None:
        metrics_out["gbrt_val_mae"] = round(mae_gbrt, 3)

    # Bilimsel koruma kilidi: ML modeli kör testte ham NWP referansından kötü ise devreye alınmaz!
    if best_mae > ref_mae + 0.03:
        return {
            "active": False,
            "reason": f"out_of_sample_gate (ml_mae={best_mae:.3f} > ref_mae={ref_mae:.3f})",
        }, metrics_out

    # Doğrulamayı geçen mimariyi tüm güncel veriyle son kez eğit ve JSON'a serileştir
    if best_type == "gbrt":
        gbrt_full = GradientBoostingRegressor(
            loss="huber",
            n_estimators=60,
            learning_rate=0.065,
            max_depth=2,
            min_samples_leaf=18,
            subsample=0.8,
            random_state=42,
        )
        if best_weighted:
            gbrt_full.fit(X, residuals, sample_weight=sw_all)
        else:
            gbrt_full.fit(X, residuals)
        init_val = float(gbrt_full.init_.constant_.flat[0]) if hasattr(gbrt_full.init_, "constant_") else float(np.median(residuals))
        spec = {
            "active": True,
            "model_type": "gbrt",
            "recency_weighted": best_weighted,
            "n_features": int(X.shape[1]),
            "feature_names": feature_names,
            "init_value": round(init_val, 6),
            "learning_rate": 0.065,
            "clip_abs": clip_abs,
            "trees": [serialize_sklearn_tree(est[0], max_depth=2) for est in gbrt_full.estimators_],
        }
    else:
        mean_all = X.mean(axis=0)
        std_all = X.std(axis=0) + 1e-6
        X_all_n = (X - mean_all) / std_all
        ridge_full = RidgeCV(alphas=np.logspace(-1, 3.5, 20))
        if best_weighted:
            ridge_full.fit(X_all_n, residuals, sample_weight=sw_all)
        else:
            ridge_full.fit(X_all_n, residuals)
        spec = {
            "active": True,
            "model_type": "ridge",
            "recency_weighted": best_weighted,
            "n_features": int(X.shape[1]),
            "feature_names": feature_names,
            "alpha": round(float(ridge_full.alpha_), 4),
            "mean": np.round(mean_all, 6).tolist(),
            "std": np.round(std_all, 6).tolist(),
            "coef": np.round(ridge_full.coef_, 6).tolist(),
            "intercept": round(float(ridge_full.intercept_), 6),
            "clip_abs": clip_abs,
        }

    return spec, metrics_out


def train_numerical_mos_for_location(location: LocationConfig) -> tuple[str, pd.DataFrame]:
    """Bir konum için sıcaklık, rüzgâr ve hamle sayısal MOS modellerini eğitir."""
    df_obs = collect_ground_truth_hourly(location)
    if df_obs.empty or len(df_obs) < 12:
        out_path = os.path.join(MODELS_DIR, f"numerical_{location.key}.json")
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "location_key": location.key,
                    "updated_at": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
                    "sample_counts": {"total_hours": int(len(df_obs))},
                    "temp_model": {"active": False, "reason": "accumulating_observations"},
                    "wind_model": {"active": False, "reason": "accumulating_observations"},
                    "gust_model": {"active": False, "reason": "accumulating_observations"},
                    "metrics": {},
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        return f"{location.display_name} MOS: veri birikiyor ({len(df_obs)} saat)", df_obs

    max_end_dt = pd.Timestamp(datetime.now(TR_TZ).replace(tzinfo=None)).normalize()
    end_dt_obs = min(pd.to_datetime(df_obs["time"].max()).normalize(), max_end_dt)
    min_start_cap = end_dt_obs - timedelta(days=365)
    start_dt_obs = max(pd.to_datetime(df_obs["time"].min()).normalize(), min_start_cap)
    start_d = start_dt_obs.strftime("%Y-%m-%d")
    end_d = end_dt_obs.strftime("%Y-%m-%d")

    df_nwp = fetch_historical_nwp_for_window(location, start_d, end_d)
    if df_nwp is None or df_nwp.empty:
        # Geniş pencere zaman aşımı/limit yerse otomatik son 90 güne düşerek eğitimi kurtar
        fb_end = (end_dt_obs - timedelta(days=1)).strftime("%Y-%m-%d")
        fb_start = (end_dt_obs - timedelta(days=90)).strftime("%Y-%m-%d")
        print(f"[MOS NWP] {location.display_name}: tam pencere ({start_d}->{end_d}) alınamadı, son 90 güne ({fb_start}->{fb_end}) geçiliyor...")
        time.sleep(6)
        df_nwp = fetch_historical_nwp_for_window(location, fb_start, fb_end)
    if df_nwp is None or df_nwp.empty:
        return f"{location.display_name} MOS: geçmiş NWP alınamadı ({start_d}->{end_d})", df_obs

    merged = pd.merge(df_nwp, df_obs, on="time", how="inner").sort_values("time").reset_index(drop=True)
    if merged.empty:
        return f"{location.display_name} MOS: eşleşen saat yok", df_obs

    atm = extract_atmospheric_frame(merged)
    X_t_all = build_numerical_temp_matrix(atm)
    X_w_all = build_numerical_wind_matrix(atm)

    t_med = np.median(np.vstack([atm["ec_t"], atm["gfs_t"], atm["icon_t"]]), axis=0)
    w_med = np.median(np.vstack([atm["ec_w"], atm["gfs_w"], atm["icon_w"]]), axis=0)
    g_med = np.median(np.vstack([atm["ec_g"], atm["gfs_g"], atm["icon_g"]]), axis=0)

    # 1. Sıcaklık MOS Modeli
    mask_t = merged["obs_temp_c"].notna().to_numpy()
    if int(np.sum(mask_t)) >= MIN_NUMERICAL_TRAIN_HOURS:
        t_spec, t_metrics = _fit_best_residual_regressor(
            X_t_all[mask_t],
            merged.loc[mask_t, "obs_temp_c"].to_numpy(dtype=float),
            atm["ec_t"][mask_t],
            t_med[mask_t],
            NUMERICAL_TEMP_FEATURES,
            clip_abs=7.5,
        )
    else:
        t_spec = {"active": False, "reason": f"accumulating ({int(np.sum(mask_t))}/{MIN_NUMERICAL_TRAIN_HOURS}h)"}
        t_metrics = {"samples": int(np.sum(mask_t))}

    # 2. Sürekli Rüzgâr MOS Modeli
    mask_w = merged["obs_wind_kmh"].notna().to_numpy()
    if int(np.sum(mask_w)) >= MIN_NUMERICAL_TRAIN_HOURS:
        w_spec, w_metrics = _fit_best_residual_regressor(
            X_w_all[mask_w],
            merged.loc[mask_w, "obs_wind_kmh"].to_numpy(dtype=float),
            atm["ec_w"][mask_w],
            w_med[mask_w],
            NUMERICAL_WIND_FEATURES,
            clip_abs=25.0,
        )
    else:
        w_spec = {"active": False, "reason": f"accumulating ({int(np.sum(mask_w))}/{MIN_NUMERICAL_TRAIN_HOURS}h)"}
        w_metrics = {"samples": int(np.sum(mask_w))}

    # 3. Rüzgâr Hamlesi (Gust) MOS Modeli
    mask_g = merged["obs_gust_kmh"].notna().to_numpy()
    if int(np.sum(mask_g)) >= MIN_NUMERICAL_TRAIN_HOURS:
        g_spec, g_metrics = _fit_best_residual_regressor(
            X_w_all[mask_g],
            merged.loc[mask_g, "obs_gust_kmh"].to_numpy(dtype=float),
            atm["ec_g"][mask_g],
            g_med[mask_g],
            NUMERICAL_WIND_FEATURES,
            clip_abs=32.0,
        )
    else:
        g_spec = {"active": False, "reason": f"accumulating ({int(np.sum(mask_g))}/{MIN_NUMERICAL_TRAIN_HOURS}h)"}
        g_metrics = {"samples": int(np.sum(mask_g))}

    os.makedirs(MODELS_DIR, exist_ok=True)
    out_path = os.path.join(MODELS_DIR, f"numerical_{location.key}.json")

    # Şampiyon-Meydan Okuyan (Champion-Challenger) gerileme kalkanı:
    # Aktif ve daha güçlü eski şampiyon model varsa, geçici API eksikliği veya daha kötü MAE ile ezilmez!
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f_old:
                old_p = json.load(f_old)
            for m_key, met_key, cnt_key, cur_spec, cur_met in (
                ("temp_model", "temp", "temp_hours", t_spec, t_metrics),
                ("wind_model", "wind", "wind_hours", w_spec, w_metrics),
                ("gust_model", "gust", "gust_hours", g_spec, g_metrics),
            ):
                old_spec = old_p.get(m_key, {})
                old_met = old_p.get("metrics", {}).get(met_key, {})
                old_cnt = int(old_p.get("sample_counts", {}).get(cnt_key, 0))
                new_cnt = int(cur_met.get("samples", 0))
                if old_spec.get("active"):
                    keep_old = False
                    if not cur_spec.get("active"):
                        keep_old = True
                    elif (
                        old_met.get("ml_val_mae") is not None
                        and cur_met.get("ml_val_mae") is not None
                        and new_cnt <= int(old_cnt * 1.05)
                        and float(cur_met["ml_val_mae"]) > float(old_met["ml_val_mae"]) + 0.12
                    ):
                        keep_old = True
                    if keep_old:
                        if m_key == "temp_model":
                            t_spec, t_metrics = old_spec, old_met
                        elif m_key == "wind_model":
                            w_spec, w_metrics = old_spec, old_met
                        else:
                            g_spec, g_metrics = old_spec, old_met
        except Exception:
            pass

    payload = {
        "location_key": location.key,
        "location_display_name": location.display_name,
        "updated_at": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
        "sample_counts": {
            "temp_hours": int(max(int(np.sum(mask_t)), int(t_metrics.get("samples", 0)))),
            "wind_hours": int(max(int(np.sum(mask_w)), int(w_metrics.get("samples", 0)))),
            "gust_hours": int(max(int(np.sum(mask_g)), int(g_metrics.get("samples", 0)))),
        },
        "temp_model": t_spec,
        "wind_model": w_spec,
        "gust_model": g_spec,
        "metrics": {
            "temp": t_metrics,
            "wind": w_metrics,
            "gust": g_metrics,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    merged["location_key"] = location.key
    merged["effective_clear_night"] = atm["effective_clear_night"]
    merged["effective_ir_cloud"] = atm["effective_ir_cloud"]
    merged["is_night"] = atm["is_night"]
    merged["inversion_strength"] = atm["inversion_strength"]

    # 4. Erhaç (LTAT) Resmi METAR Yağış Fazı ML Sınıflandırıcısı (Yağmur / KKY / Kar)
    phase_note = ""
    if location.key == "erhac" and "obs_phase" in merged.columns and HAS_SKLEARN:
        try:
            phase_msg = train_erhac_phase_classifier(merged, atm)
            if phase_msg:
                phase_note = f" | {phase_msg}"
        except Exception as ph_err:
            phase_note = f" | Faz ML HATA: {ph_err}"

    return (
        f"{location.display_name} MOS: T_aktif={t_spec.get('active')} ({int(np.sum(mask_t))}s, "
        f"MAE={t_metrics.get('ml_val_mae', '-')}) | G_aktif={g_spec.get('active')} ({int(np.sum(mask_g))}s){phase_note}",
        merged,
    )


def train_erhac_phase_classifier(merged: pd.DataFrame, atm: dict[str, np.ndarray]) -> str:
    """Erhaç resmi METAR wxcodes (SN/RASN/RA) kayıtlarından Kar/KKY/Yağmur ML sınıflandırıcısı eğitir."""
    from sklearn.linear_model import LogisticRegression

    phase_map = {"rain": 0, "sleet": 1, "snow": 2}
    y_raw = merged["obs_phase"].map(phase_map)
    mask = y_raw.notna().to_numpy()
    n_ph = int(np.sum(mask))
    out_path = os.path.join(MODELS_DIR, "phase_erhac.json")

    if n_ph < 40:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"active": False, "samples": n_ph, "reason": "insufficient_phase_samples"}, f, indent=2)
        return f"Faz ML: veri birikiyor ({n_ph}/40)"

    X_ph = np.column_stack([
        atm["ec_t"],
        atm["wet_bulb_c"],
        atm["stull_wb"],
        atm["t850"],
        atm["frz_level"] / 1000.0,
        atm["rh_pct"] / 100.0,
        atm["blh"] / 1000.0,
        atm["dew_depression"],
    ])[mask]
    y_ph = y_raw.loc[mask].to_numpy(dtype=int)

    unique_cls = sorted(set(y_ph.tolist()))
    if 0 not in unique_cls or 2 not in unique_cls:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"active": False, "samples": n_ph, "reason": "missing_rain_or_snow_class"}, f, indent=2)
        return f"Faz ML: eksik sınıf ({unique_cls})"

    split = int(n_ph * 0.80)
    X_tr, y_tr = X_ph[:split], y_ph[:split]
    X_va, y_va = X_ph[split:], y_ph[split:]
    if len(set(y_tr.tolist())) < 2 or len(y_va) < 8:
        return "Faz ML: yetersiz kör test"

    mean_tr = X_tr.mean(axis=0)
    std_tr = X_tr.std(axis=0) + 1e-6
    clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
    clf.fit((X_tr - mean_tr) / std_tr, y_tr)
    val_acc = float(np.mean(clf.predict((X_va - mean_tr) / std_tr) == y_va))

    if val_acc < 0.72:
        if os.path.exists(out_path):
            try:
                with open(out_path, "r", encoding="utf-8") as f_ph_old:
                    if json.load(f_ph_old).get("active"):
                        return f"Faz ML: yeni aday %{val_acc * 100:.1f} (<%72), eski aktif şampiyon korundu"
            except Exception:
                pass
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"active": False, "samples": n_ph, "val_accuracy": round(val_acc, 3), "reason": "accuracy_gate"}, f, indent=2)
        return f"Faz ML: kör test %{val_acc * 100:.1f} (<%72)"

    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f_ph_old:
                old_ph = json.load(f_ph_old)
            if old_ph.get("active") and n_ph <= int(old_ph.get("samples", 0)) and val_acc < float(old_ph.get("val_accuracy", 0.0)) - 0.04:
                return f"Faz ML: eski şampiyon korundu (%{float(old_ph.get('val_accuracy', 0.0)) * 100:.1f} > %{val_acc * 100:.1f})"
        except Exception:
            pass

    mean_all = X_ph.mean(axis=0)
    std_all = X_ph.std(axis=0) + 1e-6
    clf_full = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
    clf_full.fit((X_ph - mean_all) / std_all, y_ph)

    payload = {
        "active": True,
        "updated_at": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
        "samples": n_ph,
        "val_accuracy": round(val_acc, 4),
        "classes": [int(c) for c in clf_full.classes_.tolist()],
        "feature_names": ["ec_t", "wet_bulb_c", "stull_wb", "t850", "frz_km", "rh_norm", "blh_km", "dew_depression"],
        "mean": np.round(mean_all, 6).tolist(),
        "std": np.round(std_all, 6).tolist(),
        "coef": np.round(clf_full.coef_, 6).tolist(),
        "intercept": np.round(clf_full.intercept_, 6).tolist(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return f"Faz ML AKTİF ({n_ph} yağış saati, kör test %{val_acc * 100:.1f})"


# ==============================================================================
# BÖLÜM 3: MEKÂNSAL-TOPOĞRAFİK ML MODELİ (16 İSTASYON ARASI GERÇEK ÖLÇÜM FARKLARI)
# ==============================================================================
def train_spatial_topographic_model(merged_by_loc: dict[str, pd.DataFrame]) -> str:
    """16 istasyonun gerçek 3x3 topoğrafyası ve eşzamanlı gözlem çiftlerinden arazi etkisini öğrenir."""
    station_profiles: dict[str, dict[str, Any]] = {}
    for key, loc in ACTIVE_LOCATIONS.items():
        prof = extract_topographic_profile(loc.lat, loc.lon, exact_point_mode=False)
        if prof.get("elev") is None and loc.elevation_m is not None:
            prof["elev"] = loc.elevation_m
        station_profiles[key] = prof

    valid_locs = [
        k for k, df_m in merged_by_loc.items()
        if not df_m.empty and "obs_temp_c" in df_m.columns and station_profiles.get(k, {}).get("elev") is not None
    ]

    X_pairs_t, y_pairs_t = [], []
    X_pairs_w, y_pairs_w = [], []

    # Aynı saat dilimindeki farklı rakım/vadi/tepe/baraj istasyonlarının gerçek ölçüm farklarını eşleştir
    indexed = {k: merged_by_loc[k].set_index("time") for k in valid_locs}
    for i in range(len(valid_locs)):
        for j in range(i + 1, len(valid_locs)):
            k1, k2 = valid_locs[i], valid_locs[j]
            p1, p2 = station_profiles[k1], station_profiles[k2]
            df1, df2 = indexed[k1], indexed[k2]
            common_times = df1.index.intersection(df2.index)
            if len(common_times) == 0:
                continue

            d_elev_100 = (float(p1["elev"]) - float(p2["elev"])) / 100.0
            d_tpi_10 = (float(p1.get("tpi") or 0.0) - float(p2.get("tpi") or 0.0)) / 10.0
            d_south = float(p1.get("southness") or 0.0) - float(p2.get("southness") or 0.0)
            d_dam = math.exp(-float(p1.get("karakaya_dist_km") or 40.0) / 15.0) - math.exp(
                -float(p2.get("karakaya_dist_km") or 40.0) / 15.0
            )

            sub1 = df1.loc[common_times]
            sub2 = df2.loc[common_times]

            for ts in common_times:
                r1, r2 = sub1.loc[ts], sub2.loc[ts]
                if isinstance(r1, pd.DataFrame):
                    r1 = r1.iloc[0]
                if isinstance(r2, pd.DataFrame):
                    r2 = r2.iloc[0]

                t1, t2 = r1.get("obs_temp_c"), r2.get("obs_temp_c")
                if pd.notna(t1) and pd.notna(t2):
                    dt_obs = float(t1) - float(t2)
                    if -14.0 <= dt_obs <= 14.0:
                        cn = 0.5 * (float(r1.get("effective_clear_night", 0.0)) + float(r2.get("effective_clear_night", 0.0)))
                        is_n = 0.5 * (float(r1.get("is_night", 0.0)) + float(r2.get("is_night", 0.0)))
                        ir_c = 0.5 * (float(r1.get("effective_ir_cloud", 50.0)) + float(r2.get("effective_ir_cloud", 50.0)))
                        inv_s = 0.5 * (float(r1.get("inversion_strength", 0.0)) + float(r2.get("inversion_strength", 0.0)))
                        c_day = (1.0 - is_n) * (1.0 - ir_c / 100.0)
                        X_pairs_t.append([
                            d_elev_100,
                            d_tpi_10 * cn,
                            d_south * c_day,
                            d_dam * is_n,
                            d_elev_100 * inv_s,
                            d_tpi_10 * inv_s,
                        ])
                        y_pairs_t.append(dt_obs)

                w1, w2 = r1.get("obs_wind_kmh"), r2.get("obs_wind_kmh")
                if pd.notna(w1) and pd.notna(w2) and float(w2) >= 5.0 and float(w1) >= 2.0:
                    ratio = float(w1) / float(w2)
                    if 0.35 <= ratio <= 2.8:
                        X_pairs_w.append([d_elev_100, d_tpi_10])
                        y_pairs_w.append(ratio - 1.0)

    os.makedirs(MODELS_DIR, exist_ok=True)
    out_path = os.path.join(MODELS_DIR, "spatial_topo.json")

    if len(y_pairs_t) < 60 or not HAS_SKLEARN:
        payload = {
            "active": False,
            "updated_at": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
            "pair_samples": len(y_pairs_t),
            "reason": f"accumulating_station_pairs ({len(y_pairs_t)}/60)",
            "station_profiles": station_profiles,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return f"Mekânsal-Topoğrafik ML: veri birikiyor ({len(y_pairs_t)} çift)"

    Xt = np.asarray(X_pairs_t, dtype=float)
    yt = np.asarray(y_pairs_t, dtype=float)
    ridge_t = RidgeCV(alphas=np.logspace(0, 4, 15), fit_intercept=False)
    ridge_t.fit(Xt, yt)
    ct = ridge_t.coef_

    # Fiziksel işaret ve sınır denetimi (uydurma yok, ancak gürültülü ters işareti engelle)
    temp_coefs = {
        "d_elev_100m": round(float(np.clip(ct[0], -1.05, -0.20)), 4),
        "d_tpi_10m_x_clear_night": round(float(np.clip(ct[1], 0.0, 0.55)), 4),
        "d_southness_x_clear_day": round(float(np.clip(ct[2], 0.0, 1.40)), 4),
        "d_dam_prox_x_night": round(float(np.clip(ct[3], -0.20, 1.60)), 4),
        "d_elev_100m_x_inversion": round(float(np.clip(ct[4], 0.0, 1.40)), 4),
        "d_tpi_10m_x_inversion": round(float(np.clip(ct[5], 0.0, 0.70)), 4),
    }

    if len(y_pairs_w) >= 40:
        Xw = np.asarray(X_pairs_w, dtype=float)
        yw = np.asarray(y_pairs_w, dtype=float)
        ridge_w = RidgeCV(alphas=np.logspace(0.5, 4, 12), fit_intercept=False)
        ridge_w.fit(Xw, yw)
        cw = ridge_w.coef_
        wind_coefs = {
            "d_elev_100m": round(float(np.clip(cw[0], -0.02, 0.10)), 4),
            "d_tpi_10m": round(float(np.clip(cw[1], 0.0, 0.08)), 4),
        }
    else:
        wind_coefs = {"d_elev_100m": 0.025, "d_tpi_10m": 0.018}

    pred_pairs = Xt @ np.array([
        temp_coefs["d_elev_100m"],
        temp_coefs["d_tpi_10m_x_clear_night"],
        temp_coefs["d_southness_x_clear_day"],
        temp_coefs["d_dam_prox_x_night"],
        temp_coefs["d_elev_100m_x_inversion"],
        temp_coefs["d_tpi_10m_x_inversion"],
    ])
    pair_mae = float(np.mean(np.abs(pred_pairs - yt)))

    # Şampiyon-Meydan Okuyan (Champion-Challenger) koruması:
    # Geçici API 429 yüzünden eşzamanlı istasyon çifti >%20 düştüyse veya MAE belirgin bozulduysa eski şampiyonu koru!
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f_sp_old:
                old_sp = json.load(f_sp_old)
            if old_sp.get("active"):
                old_pairs = int(old_sp.get("pair_samples", 0))
                old_mae = float(old_sp.get("pair_mae_c", 9.9))
                if len(y_pairs_t) < int(old_pairs * 0.80) or (
                    len(y_pairs_t) <= int(old_pairs * 1.05) and pair_mae > old_mae + 0.08
                ):
                    return (
                        f"Mekânsal-Topoğrafik ML: eski şampiyon korundu "
                        f"({old_pairs} çift / MAE {old_mae:.3f}°C vs yeni {len(y_pairs_t)} çift / {pair_mae:.3f}°C)"
                    )
        except Exception:
            pass

    payload = {
        "active": True,
        "updated_at": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M"),
        "pair_samples": int(len(y_pairs_t)),
        "wind_pair_samples": int(len(y_pairs_w)),
        "pair_mae_c": round(pair_mae, 3),
        "temp_coefs": temp_coefs,
        "wind_coefs": wind_coefs,
        "station_profiles": station_profiles,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return (
        f"Mekânsal-Topoğrafik ML AKTİF ({len(y_pairs_t)} eşzamanlı istasyon çifti, "
        f"gradyan={temp_coefs['d_elev_100m']:+.2f}°C/100m, "
        f"enverziyon_ters={temp_coefs['d_elev_100m_x_inversion']:+.2f}, "
        f"vadi_inv={temp_coefs['d_tpi_10m_x_clear_night']:+.2f})"
    )


def retrain_from_logs(min_new_records: int = 50) -> tuple[bool, str]:
    """16 konum için Hadise ML + Sayısal MOS ML + Mekânsal-Topoğrafik ML modellerini eğitir."""
    summaries: list[str] = []
    merged_by_loc: dict[str, pd.DataFrame] = {}

    for key in all_active_location_keys():
        location = ACTIVE_LOCATIONS[key]
        try:
            summaries.append(retrain_location_hazard(location))
        except Exception as error:
            summaries.append(f"{location.display_name} Hadise HATA: {error}")

        try:
            mos_msg, df_merged = train_numerical_mos_for_location(location)
            summaries.append(mos_msg)
            if not df_merged.empty:
                merged_by_loc[key] = df_merged
        except Exception as mos_err:
            summaries.append(f"{location.display_name} MOS HATA: {mos_err}")

        time.sleep(6)

    try:
        topo_msg = train_spatial_topographic_model(merged_by_loc)
        summaries.append(topo_msg)
    except Exception as topo_err:
        summaries.append(f"Mekânsal-Topoğrafik HATA: {topo_err}")

    return True, " | ".join(summaries)


if __name__ == "__main__":
    _, summary_msg = retrain_from_logs(min_new_records=0)
    print(f"[MetaCast Train] {summary_msg}")
