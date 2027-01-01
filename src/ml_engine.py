"""MetaCast Malatya — Birleşik Makine Öğrenmesi ve Atmosfer Fizik Motoru.

Bu modül üç ana ML katmanını ve tüm meteorolojik hadise teşhislerini tek merkezde toplar:
1. Sayısal MOS (Model Output Statistics) Regresyon Katmanı (`models/numerical_<key>.json`):
   Küresel modellerin ortalamasını almak yerine, gerçek istasyon gözlemlerinden
   (METAR + MGM) NWP'nin yerel hata/sapma yapısını (sıcaklık, sürekli rüzgâr, hamle)
   öğrenen Ridge / Gradient Boosted Trees tabanlı sayısal tahmin modeli.
2. Mekânsal-Topoğrafik ML Katmanı (`models/spatial_topo.json`):
   16 istasyon arasındaki gerçek eşzamanlı ölçüm farklarından rakım gradyanı, TPI
   (vadi tabanı gece soğuma enverziyonu / sırt rüzgâr hızlanması), bakı güneşlenmesi
   ve Karakaya Barajı nem/ılımanlık etkisini öğrenir. YALNIZCA 'Konumumu Kullan' (GPS)
   veya Rota Asistanı noktasal modunda (`exact_point_mode=True`) devreye girer.
3. Çok Katmanlı Hadise & Afet Risk Sınıflandırıcısı (`models/weights_<key>.json`):
   Yüzey + üst atmosfer (850/700/500 hPa), alçak/orta/yüksek bulut örtüsü, sınır
   tabakası yüksekliği (enverziyon/sis), Stull ıslak hazne sıcaklığı, donan yağmur
   sıcak kaması, CAPE/LI dolu kararsızlığı ve Beydağları orografik blokajını işler.
   Hem mevcut 8 özellikli (v5) hem yeni 14 özellikli (v6 + GBDT) ağırlık dosyalarıyla
   %100 uyumludur.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

try:
    from src.locations import (
        ACTIVE_LOCATIONS,
        DISPLAY_ONLY_LOCATIONS,
        LocationConfig,
        find_nearest_active_location,
        resolve_to_active_location,
    )
    from src.topography import extract_topographic_profile
except ImportError:
    from locations import (
        ACTIVE_LOCATIONS,
        DISPLAY_ONLY_LOCATIONS,
        LocationConfig,
        find_nearest_active_location,
        resolve_to_active_location,
    )
    from topography import extract_topographic_profile

TR_TZ = timezone(timedelta(hours=3))
MODELS_DIR = "models"

# 14 özellikli v6 sınıflandırıcı tanımı (ilk 8 sıra v5 ile birebir aynıdır -> tam geriye uyumluluk)
HAZARD_FEATURE_METADATA: list[dict[str, str]] = [
    {
        "key": "wind_speed_10m",
        "title": "Taban Rüzgâr Hızı",
        "pos_desc": "Taban rüzgârı havza ortalamasının üzerinde; dinamik fırtına ve taşınım baskısı artıyor.",
        "neg_desc": "Taban rüzgârı sakin; dinamik fırtına baskısı düşük.",
    },
    {
        "key": "pressure_diff_3h",
        "title": "3 Saatlik Basınç Eğilimi (ΔP)",
        "pos_desc": "Hızlı basınç değişimi cephe geçişini ve barometrik rüzgâr/yağış tetiklemesini işaret ediyor.",
        "neg_desc": "Barometrik eğilim kararlı; ani cephe kırılması sinyali yok.",
    },
    {
        "key": "mountain_blockage",
        "title": "Beydağları Orografik Etkisi",
        "pos_desc": "Akış açısı dağ hattında orografik yükselme ve yamaç yağışı/türbülans üretiyor.",
        "neg_desc": "Dağ bariyeri rüzgârı sönümlüyor veya orografik zorlama üretmiyor.",
    },
    {
        "key": "gust_factor",
        "title": "Hamle / Taban Türbülans Oranı",
        "pos_desc": "Sınır tabakası türbülansı veya ani hamle kararsızlığı yüksek.",
        "neg_desc": "Rüzgâr esiş profili dengeli; ani türbülans çarpanı düşük.",
    },
    {
        "key": "is_snow_phase",
        "title": "Dikey Profil Kar & Donma Fazı",
        "pos_desc": "Islak hazne sıcaklığı ve 850 hPa profili yağışı kar/buz fazına taşıyor.",
        "neg_desc": "Kar veya donan yağış fazı aktif değil.",
    },
    {
        "key": "hail_potential",
        "title": "Konvektif Dolu & Oraj Kararsızlığı",
        "pos_desc": "Üst seviye soğuk çekirdek (500 hPa) ve CAPE dikey konvektif patlama/dolu riski üretiyor.",
        "neg_desc": "Konvektif dolu veya şiddetli oraj kararsızlığı bulunmuyor.",
    },
    {
        "key": "frost_index",
        "title": "Zirai Don & Ayaz İndeksi",
        "pos_desc": "Düşük sıcaklık, açık gökyüzü ve zayıf rüzgâr birleşimi kuvvetli don/ayaz üretiyor.",
        "neg_desc": "Termal profil ve bulut/rüzgâr koşulları zirai don eşiğinin dışında.",
    },
    {
        "key": "dew_depression",
        "title": "Çiy Noktası Açığı (Nem Doygunluğu)",
        "pos_desc": "Hava doygunluğa çok yakın; yağış verimi, sis ve buzlanma potansiyeli yüksek.",
        "neg_desc": "Alt atmosfer kuru (yüksek çiy açığı); yağış buharlaşma (virga) eğiliminde ve sis riski düşük.",
    },
    {
        "key": "wet_bulb_stull",
        "title": "Stull Islak Hazne Sıcaklığı",
        "pos_desc": "Buharlaşma soğumasıyla ıslak hazne sıfır derece bandına iniyor; faz değişimi riski artıyor.",
        "neg_desc": "Islak hazne sıcaklığı güvenli pozitif bantta.",
    },
    {
        "key": "temp_diff_3h",
        "title": "3 Saatlik Sıcaklık Kırılması (ΔT)",
        "pos_desc": "Sert sıcaklık düşüşü soğuk cephe girişini ve ani buzlanma riskini büyütüyor.",
        "neg_desc": "Sıcaklık değişimi yumuşak; ani soğuk kırılması yok.",
    },
    {
        "key": "dam_moisture_advection",
        "title": "Karakaya Barajı Nem Taşınımı",
        "pos_desc": "Doğulu akış Karakaya Baraj Gölü üzerinden havzaya nem ve sis/yağış beslemesi yapıyor.",
        "neg_desc": "Baraj kaynaklı ek nem taşınımı aktif değil.",
    },
    {
        "key": "effective_clear_night",
        "title": "Bulut-Ağırlıklı Gece Radyasyon Kaybı",
        "pos_desc": "Alçak ve orta bulutların yokluğunda zemin uzun dalga ışıma ile hızla ısı kaybediyor.",
        "neg_desc": "Bulut örtüsü veya gündüz radyasyonu gece ışıma kaybını sınırlıyor.",
    },
    {
        "key": "fog_inversion_index",
        "title": "Enverziyon & Vadi Sisi Potansiyeli",
        "pos_desc": "Sığ sınır tabakası ve doygun alt katman çanak içi enverziyon/sis kapanı oluşturuyor.",
        "neg_desc": "Dikey karışım yeterli; sis ve enverziyon kapanı beklenmiyor.",
    },
    {
        "key": "wind_corridor_open",
        "title": "Açık Fırtına Koridoru Momentum Akışı",
        "pos_desc": "Rüzgâr Beydağları engeline takılmadan açık kuzey/vadi koridorundan ivmeleniyor.",
        "neg_desc": "Açık koridor fırtına zorlaması bulunmuyor.",
    },
]

NUMERICAL_TEMP_FEATURES: list[str] = [
    "gfs_minus_ec_t",
    "icon_minus_ec_t",
    "nwp_t_spread",
    "ec_temp",
    "dew_depression",
    "rh_norm",
    "effective_ir_cloud_norm",
    "cloud_low_norm",
    "wind_u",
    "wind_v",
    "wind_speed_ec",
    "mountain_blockage",
    "dam_moisture_advection",
    "pressure_diff_3h",
    "effective_clear_night",
    "t850_minus_t2m",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "inversion_strength",
    "blh_norm",
    "pressure_anom",
]

NUMERICAL_WIND_FEATURES: list[str] = [
    "gfs_minus_ec_w",
    "icon_minus_ec_w",
    "ec_wind",
    "ec_gust",
    "wind_u",
    "wind_v",
    "mountain_blockage",
    "pressure_diff_3h",
    "temp_diff_3h",
    "effective_clear_night",
    "w850_norm",
    "blh_norm",
    "hour_sin",
    "hour_cos",
]


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def calculate_gaussian_blockage(
    wind_dir: np.ndarray | pd.Series | float,
    peak_angle: float = 215.0,
    spread: float = 35.0,
) -> np.ndarray:
    diff = (np.asarray(wind_dir, dtype=float) - peak_angle + 180.0) % 360.0 - 180.0
    return np.exp(-(diff ** 2) / (2.0 * (spread ** 2)))


def compute_stull_wet_bulb(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) ampirik denklemiyle ıslak hazne sıcaklığını (°C) hesaplar."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.clip(np.asarray(rh_pct, dtype=float), 5.0, 100.0)
    term1 = t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
    term2 = np.arctan(t + rh)
    term3 = -np.arctan(rh - 1.676331)
    term4 = 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
    return term1 + term2 + term3 + term4 - 4.686035


def parse_mgm_utc_timestamp(raw_ts: Any) -> datetime | None:
    """MGM XML YYMMDDHHmm zaman damgasını UTC datetime nesnesine çevirir."""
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


def parse_mgm_observation_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """MGM XML sözlüğünden eksik sensör (-99) korumalı ve birim düzeltmeli (ws: m/s -> km/s) değerleri okur."""
    if not isinstance(fields, dict):
        return {"temp_c": None, "wind_mps": None, "wind_kmh": None, "wind_dir_deg": None, "humidity_pct": None, "durum_raw": None}

    def _clean_num(keys: tuple[str, ...], lo: float, hi: float) -> float | None:
        for k in keys:
            raw = fields.get(k)
            if raw is None:
                continue
            s = str(raw).strip().replace(",", ".")
            if not s or s in {"-", "None", "null", "NA", "-99", "-99.0", "-999", "-999.0"}:
                continue
            try:
                v = float(s)
            except ValueError:
                continue
            if math.isfinite(v) and lo <= v <= hi:
                return v
        return None

    temp_c = _clean_num(("tmp", "sicaklik", "Sicaklik", "temp"), -45.0, 55.0)
    wind_mps = _clean_num(("ws", "ruzgarHiz", "RuzgarHiz", "wind_speed"), 0.0, 60.0)
    wind_kmh = round(wind_mps * 3.6, 1) if wind_mps is not None else None
    wind_dir = _clean_num(("wd", "ruzgarYon", "RuzgarYon", "wind_dir"), 0.0, 360.0)
    humidity = _clean_num(("nem", "Nem", "humidity"), 1.0, 100.0)
    durum = str(fields.get("Durum") or "").strip() or None

    return {
        "temp_c": temp_c,
        "wind_mps": wind_mps,
        "wind_kmh": wind_kmh,
        "wind_dir_deg": wind_dir,
        "humidity_pct": humidity,
        "durum_raw": durum,
    }


def _series_from_df(
    df: pd.DataFrame,
    candidates: tuple[str, ...],
    default_val: float = 0.0,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    n = len(df)
    out: pd.Series | None = None
    for col in candidates:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            out = s if out is None else out.fillna(s)
    if out is None:
        return np.asarray(fallback, dtype=float).copy() if fallback is not None else np.full(n, float(default_val), dtype=float)
    if fallback is not None:
        out = out.fillna(pd.Series(fallback, index=df.index))
    return out.fillna(float(default_val)).to_numpy(dtype=float)


def extract_atmospheric_frame(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Tekli (ERA5) veya çoklu (ECMWF+GFS+ICON) saatlik DataFrame'den standart fiziksel katmanları çıkarır."""
    times = pd.to_datetime(df["time"]) if "time" in df.columns else pd.date_range("2026-01-01", periods=len(df), freq="h")
    hours = times.dt.hour.to_numpy(dtype=float)
    doy = times.dt.dayofyear.to_numpy(dtype=float)

    ec_t = _series_from_df(df, ("temperature_2m_ecmwf_ifs", "temperature_2m", "ecmwf_temp_c"), 12.0)
    gfs_t = _series_from_df(df, ("temperature_2m_gfs_seamless", "gfs_temp_c"), 12.0, fallback=ec_t)
    icon_t = _series_from_df(df, ("temperature_2m_icon_seamless", "icon_temp_c"), 12.0, fallback=ec_t)

    ec_w = _series_from_df(df, ("wind_speed_10m_ecmwf_ifs", "wind_speed_10m", "ecmwf_wind_kmh"), 6.0)
    gfs_w = _series_from_df(df, ("wind_speed_10m_gfs_seamless", "gfs_wind_kmh"), 6.0, fallback=ec_w)
    icon_w = _series_from_df(df, ("wind_speed_10m_icon_seamless", "icon_wind_kmh"), 6.0, fallback=ec_w)

    ec_g = _series_from_df(df, ("wind_gusts_10m_ecmwf_ifs", "wind_gusts_10m", "ecmwf_gust_kmh"), 12.0, fallback=ec_w * 1.6)
    gfs_g = _series_from_df(df, ("wind_gusts_10m_gfs_seamless", "gfs_gust_kmh"), 12.0, fallback=ec_g)
    icon_g = _series_from_df(df, ("wind_gusts_10m_icon_seamless", "icon_gust_kmh"), 12.0, fallback=ec_g)

    ec_p = _series_from_df(df, ("precipitation_ecmwf_ifs", "precipitation", "ecmwf_precip_mm"), 0.0)
    gfs_p = _series_from_df(df, ("precipitation_gfs_seamless", "gfs_precip_mm"), 0.0, fallback=ec_p)
    icon_p = _series_from_df(df, ("precipitation_icon_seamless", "icon_precip_mm"), 0.0, fallback=ec_p)

    snowfall = _series_from_df(df, ("snowfall_ecmwf_ifs", "snowfall"), 0.0)

    ec_pres = _series_from_df(df, ("surface_pressure_ecmwf_ifs", "surface_pressure", "surface_pressure_hpa"), 1013.25)
    gfs_pres = _series_from_df(df, ("surface_pressure_gfs_seamless",), 1013.25, fallback=ec_pres)
    icon_pres = _series_from_df(df, ("surface_pressure_icon_seamless",), 1013.25, fallback=ec_pres)

    w_dir = _series_from_df(df, ("wind_direction_10m_ecmwf_ifs", "wind_direction_10m", "wind_dir_deg"), 180.0) % 360.0
    dew_c = _series_from_df(df, ("dew_point_2m_ecmwf_ifs", "dew_point_2m", "dew_point_c"), 5.0, fallback=ec_t - 4.5)

    # Bağıl nem yoksa Magnus denklemiyle sıcaklık ve çiy noktasından türet
    magnus_rh = np.clip(
        100.0 * np.exp((17.625 * dew_c) / (243.04 + dew_c)) / np.maximum(1e-6, np.exp((17.625 * ec_t) / (243.04 + ec_t))),
        5.0,
        100.0,
    )
    rh_pct = _series_from_df(df, ("relative_humidity_2m_ecmwf_ifs", "relative_humidity_2m", "rh_2m_pct"), 60.0, fallback=magnus_rh)
    rh_pct = np.clip(rh_pct, 3.0, 100.0)

    stull_wb = compute_stull_wet_bulb(ec_t, rh_pct)
    wet_bulb_c = _series_from_df(df, ("wet_bulb_temperature_2m_ecmwf_ifs", "wet_bulb_temperature_2m", "wet_bulb_c"), 6.0, fallback=stull_wb)

    cloud_total = np.clip(_series_from_df(df, ("cloud_cover_ecmwf_ifs", "cloud_cover", "cloud_cover_pct"), 25.0), 0.0, 100.0)
    cloud_low = np.clip(_series_from_df(df, ("cloud_cover_low_ecmwf_ifs", "cloud_cover_low", "cloud_low_pct"), 0.0, fallback=cloud_total * 0.55), 0.0, 100.0)
    cloud_mid = np.clip(_series_from_df(df, ("cloud_cover_mid_ecmwf_ifs", "cloud_cover_mid", "cloud_mid_pct"), 0.0, fallback=cloud_total * 0.45), 0.0, 100.0)
    cloud_high = np.clip(_series_from_df(df, ("cloud_cover_high_ecmwf_ifs", "cloud_cover_high", "cloud_high_pct"), 0.0, fallback=cloud_total * 0.35), 0.0, 100.0)

    # Uzun dalga kızılötesi (IR) ışıma tutucu efektif bulutluluk (alçak bulut tam kalkan, yüksek sirüs zayıf kalkan)
    effective_ir_cloud = np.clip(
        np.maximum(cloud_low + 0.65 * cloud_mid + 0.22 * cloud_high, 0.75 * cloud_total),
        0.0,
        100.0,
    )

    t850 = _series_from_df(df, ("temperature_850hPa_ecmwf_ifs", "temperature_850hPa", "temp_850hpa_c"), 4.0, fallback=ec_t - 4.2)
    t700 = _series_from_df(df, ("temperature_700hPa_ecmwf_ifs", "temperature_700hPa", "temp_700hpa_c"), -5.0, fallback=ec_t - 13.5)
    t500 = _series_from_df(df, ("temperature_500hPa_ecmwf_ifs", "temperature_500hPa", "temp_500hpa_c"), -20.0, fallback=ec_t - 28.0)
    rh850 = np.clip(_series_from_df(df, ("relative_humidity_850hPa_ecmwf_ifs", "relative_humidity_850hPa", "rh_850hpa_pct"), 60.0, fallback=rh_pct), 0.0, 100.0)
    rh700 = np.clip(_series_from_df(df, ("relative_humidity_700hPa_ecmwf_ifs", "relative_humidity_700hPa", "rh_700hpa_pct"), 50.0, fallback=cloud_mid), 0.0, 100.0)
    w850 = _series_from_df(df, ("wind_speed_850hPa_ecmwf_ifs", "wind_speed_850hPa", "wind_850hpa_kmh"), 20.0, fallback=ec_g * 0.9)

    frz_est = np.maximum(0.0, 950.0 + (ec_t / 0.0065))
    frz_level = _series_from_df(df, ("freezing_level_height_ecmwf_ifs", "freezing_level_height", "freezing_level_m"), 1800.0, fallback=frz_est)
    blh = _series_from_df(df, ("boundary_layer_height_ecmwf_ifs", "boundary_layer_height", "boundary_layer_h_m"), 550.0)
    soil_t = _series_from_df(df, ("soil_temperature_0cm_ecmwf_ifs", "soil_temperature_0cm"), 8.0, fallback=ec_t)
    vis_m = _series_from_df(df, ("visibility_ecmwf_ifs", "visibility", "visibility_m"), 10000.0)
    cape = _series_from_df(df, ("cape_ecmwf_ifs", "cape", "cape_jkg"), 0.0)
    cin = _series_from_df(df, ("convective_inhibition_ecmwf_ifs", "convective_inhibition"), 50.0)
    li = _series_from_df(df, ("lifted_index_ecmwf_ifs", "lifted_index"), 2.0)
    sw_rad = _series_from_df(df, ("shortwave_radiation_ecmwf_ifs", "shortwave_radiation", "shortwave_rad_wm2"), 0.0)
    wmo_code = _series_from_df(df, ("weather_code_ecmwf_ifs", "weather_code"), 0.0)

    w_mean = (ec_w + gfs_w + icon_w) / 3.0
    g_mean = (ec_g + gfs_g + icon_g) / 3.0

    wd_rad = np.radians(w_dir)
    wind_u = -w_mean * np.sin(wd_rad)
    wind_v = -w_mean * np.cos(wd_rad)

    pressure_diff_3h = pd.Series(ec_pres).diff(periods=3).fillna(0.0).to_numpy(dtype=float)
    temp_diff_3h = pd.Series(ec_t).diff(periods=3).fillna(0.0).to_numpy(dtype=float)

    mountain_blockage = calculate_gaussian_blockage(w_dir)
    gust_factor = np.clip(g_mean / (w_mean + 1e-5), 1.0, 5.0)
    dew_depression = np.clip(ec_t - dew_c, 0.0, 28.0)

    is_east_sector = ((w_dir >= 45.0) & (w_dir <= 135.0)).astype(float)
    dam_moisture_advection = is_east_sector * (rh_pct / 100.0) * w_mean

    is_night = ((hours >= 19.0) | (hours <= 7.0)).astype(float)
    effective_clear_night = is_night * (1.0 - effective_ir_cloud / 100.0) * np.exp(-0.07 * w_mean)

    fog_inversion_index = (
        np.clip((2.2 - dew_depression) / 2.2, 0.0, 1.0)
        * np.clip((14.0 - w_mean) / 14.0, 0.0, 1.0)
        * np.clip((650.0 - blh) / 450.0, 0.25, 1.0)
    )
    # Gündüz+gece kalıcı havza sıcaklık terselmesi (enverziyon) şiddeti:
    # Normalde 850 hPa (~1500m), Malatya ovasından (~900m) ~3.5-4.5°C soğuktur.
    # t850 - ec_t >= -2.0°C iken zayıf rüzgâr ve sığ sınır tabakası (BLH) soğuk havayı ovada hapseder.
    pressure_anom = (ec_pres - 1013.25) / 10.0
    blh_norm = np.clip(blh / 1000.0, 0.05, 3.0)
    inversion_strength = (
        np.clip((t850 - ec_t + 2.0) / 5.0, 0.0, 2.5)
        * np.exp(-w_mean / 10.0)
        * np.clip((650.0 - blh) / 450.0, 0.20, 1.0)
    )
    wind_corridor_open = (1.0 - mountain_blockage) * np.clip((g_mean - 25.0) / 30.0, 0.0, 1.5)

    hour_sin = np.sin(2.0 * np.pi * hours / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hours / 24.0)
    doy_sin = np.sin(2.0 * np.pi * doy / 365.25)
    doy_cos = np.cos(2.0 * np.pi * doy / 365.25)

    return {
        "hours": hours,
        "doy": doy,
        "ec_t": ec_t,
        "gfs_t": gfs_t,
        "icon_t": icon_t,
        "ec_w": ec_w,
        "gfs_w": gfs_w,
        "icon_w": icon_w,
        "ec_g": ec_g,
        "gfs_g": gfs_g,
        "icon_g": icon_g,
        "ec_p": ec_p,
        "gfs_p": gfs_p,
        "icon_p": icon_p,
        "snowfall": snowfall,
        "ec_pres": ec_pres,
        "gfs_pres": gfs_pres,
        "icon_pres": icon_pres,
        "w_dir": w_dir,
        "w_mean": w_mean,
        "g_mean": g_mean,
        "dew_c": dew_c,
        "rh_pct": rh_pct,
        "wet_bulb_c": wet_bulb_c,
        "stull_wb": stull_wb,
        "cloud_total": cloud_total,
        "cloud_low": cloud_low,
        "cloud_mid": cloud_mid,
        "cloud_high": cloud_high,
        "effective_ir_cloud": effective_ir_cloud,
        "t850": t850,
        "t700": t700,
        "t500": t500,
        "rh850": rh850,
        "rh700": rh700,
        "w850": w850,
        "frz_level": frz_level,
        "blh": blh,
        "soil_t": soil_t,
        "vis_m": vis_m,
        "cape": cape,
        "cin": cin,
        "li": li,
        "sw_rad": sw_rad,
        "wmo_code": wmo_code,
        "wind_u": wind_u,
        "wind_v": wind_v,
        "pressure_diff_3h": pressure_diff_3h,
        "temp_diff_3h": temp_diff_3h,
        "mountain_blockage": mountain_blockage,
        "gust_factor": gust_factor,
        "dew_depression": dew_depression,
        "dam_moisture_advection": dam_moisture_advection,
        "is_night": is_night,
        "effective_clear_night": effective_clear_night,
        "fog_inversion_index": fog_inversion_index,
        "inversion_strength": inversion_strength,
        "blh_norm": blh_norm,
        "pressure_anom": pressure_anom,
        "wind_corridor_open": wind_corridor_open,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "doy_sin": doy_sin,
        "doy_cos": doy_cos,
    }


def build_numerical_temp_matrix(atm: dict[str, np.ndarray]) -> np.ndarray:
    """Sıcaklık MOS regresyonu için 23 boyutlu öznitelik matrisini oluşturur."""
    t_stack = np.vstack([atm["ec_t"], atm["gfs_t"], atm["icon_t"]])
    t_spread = np.ptp(t_stack, axis=0)
    return np.column_stack([
        atm["gfs_t"] - atm["ec_t"],
        atm["icon_t"] - atm["ec_t"],
        t_spread,
        atm["ec_t"],
        atm["dew_depression"],
        atm["rh_pct"] / 100.0,
        atm["effective_ir_cloud"] / 100.0,
        atm["cloud_low"] / 100.0,
        atm["wind_u"],
        atm["wind_v"],
        atm["ec_w"],
        atm["mountain_blockage"],
        atm["dam_moisture_advection"],
        atm["pressure_diff_3h"],
        atm["effective_clear_night"],
        atm["t850"] - atm["ec_t"],
        atm["hour_sin"],
        atm["hour_cos"],
        atm["doy_sin"],
        atm["doy_cos"],
        atm["inversion_strength"],
        atm["blh_norm"],
        atm["pressure_anom"],
    ])


def build_numerical_wind_matrix(atm: dict[str, np.ndarray]) -> np.ndarray:
    """Rüzgâr/hamle MOS regresyonu için 14 boyutlu öznitelik matrisini oluşturur."""
    return np.column_stack([
        atm["gfs_w"] - atm["ec_w"],
        atm["icon_w"] - atm["ec_w"],
        atm["ec_w"],
        atm["ec_g"],
        atm["wind_u"],
        atm["wind_v"],
        atm["mountain_blockage"],
        atm["pressure_diff_3h"],
        atm["temp_diff_3h"],
        atm["effective_clear_night"],
        atm["w850"] / 50.0,
        np.clip(atm["blh"] / 1500.0, 0.0, 2.5),
        atm["hour_sin"],
        atm["hour_cos"],
    ])


def build_hazard_feature_matrix(
    atm: dict[str, np.ndarray],
    temp_ref: np.ndarray | None = None,
    precip_ref: np.ndarray | None = None,
    gust_ref: np.ndarray | None = None,
) -> np.ndarray:
    """14 boyutlu v6 (ilk 8 sütunu v5 ile tam uyumlu) afet ve hadise öznitelik matrisini üretir."""
    t_use = temp_ref if temp_ref is not None else atm["ec_t"]
    p_use = precip_ref if precip_ref is not None else atm["ec_p"]
    g_use = gust_ref if gust_ref is not None else atm["g_mean"]

    wb_use = np.minimum(atm["wet_bulb_c"], compute_stull_wet_bulb(t_use, atm["rh_pct"]))
    is_snow_phase = (
        (atm["snowfall"] > 0.05)
        | ((p_use > 0.08) & ((wb_use <= 1.2) | ((atm["t850"] <= -4.5) & (t_use <= 2.2))))
    ).astype(float)
    hail_potential = (
        ((p_use >= 2.5) & (g_use >= 38.0) & (t_use >= 15.0))
        | ((atm["cape"] >= 700.0) & (atm["li"] <= -2.0) & (p_use >= 0.4))
        | ((atm["t850"] - atm["t500"] >= 27.5) & (atm["cape"] >= 450.0) & (p_use >= 0.8))
    ).astype(float)
    frost_index = (
        (t_use <= 1.5)
        & (atm["effective_ir_cloud"] <= 38.0)
        & (atm["w_mean"] <= 14.0)
    ).astype(float)
    dew_dep = np.clip(t_use - atm["dew_c"], 0.0, 25.0)

    return np.column_stack([
        atm["w_mean"],
        atm["pressure_diff_3h"],
        atm["mountain_blockage"],
        np.clip(g_use / (atm["w_mean"] + 1e-5), 1.0, 5.0),
        is_snow_phase,
        hail_potential,
        frost_index,
        dew_dep,
        wb_use,
        atm["temp_diff_3h"],
        atm["dam_moisture_advection"],
        atm["effective_clear_night"],
        atm["fog_inversion_index"],
        atm["wind_corridor_open"],
    ])


# ==============================================================================
# TAŞINABİLİR JSON ML DEĞERLENDİRİCİLERİ (RIDGE & GRADIENT BOOSTED TREES)
# ==============================================================================
def eval_json_tree(tree: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """JSON olarak serileştirilmiş bir scikit-learn karar ağacını saf NumPy ile koşturur."""
    features = np.asarray(tree["feature"], dtype=int)
    thresholds = np.asarray(tree["threshold"], dtype=float)
    left = np.asarray(tree["left"], dtype=int)
    right = np.asarray(tree["right"], dtype=int)
    values = np.asarray(tree["value"], dtype=float)

    n_samples = X.shape[0]
    node_ids = np.zeros(n_samples, dtype=int)
    # Ağaç derinliği <= 5 olduğundan sabit adım döngüsü vektörize ve çok hızlıdır (<0.2 ms)
    max_steps = int(tree.get("max_depth", 6)) + 2
    for _ in range(max_steps):
        feat_idx = features[node_ids]
        active = feat_idx >= 0
        if not np.any(active):
            break
        act_rows = np.nonzero(active)[0]
        act_nodes = node_ids[act_rows]
        act_feats = feat_idx[act_rows]
        go_left = X[act_rows, act_feats] <= thresholds[act_nodes]
        node_ids[act_rows] = np.where(go_left, left[act_nodes], right[act_nodes])
    return values[node_ids]


def eval_json_regressor(model_spec: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Ridge veya GradientBoostingRegressor JSON modelinden tahmin (artık/residual) üretir."""
    m_type = model_spec.get("model_type", "ridge")
    n_feat = int(model_spec.get("n_features", X.shape[1]))
    X_sub = X[:, :n_feat]

    if m_type == "gbrt":
        pred = np.full(X_sub.shape[0], float(model_spec.get("init_value", 0.0)), dtype=float)
        lr = float(model_spec.get("learning_rate", 0.08))
        for tree in model_spec.get("trees", []):
            pred += lr * eval_json_tree(tree, X_sub)
    else:
        mean = np.asarray(model_spec["mean"], dtype=float)[:n_feat]
        std = np.asarray(model_spec["std"], dtype=float)[:n_feat]
        coef = np.asarray(model_spec["coef"], dtype=float)[:n_feat]
        intercept = float(model_spec.get("intercept", 0.0))
        X_norm = (X_sub - mean) / np.maximum(std, 1e-8)
        pred = np.dot(X_norm, coef) + intercept

    clip_lim = float(model_spec.get("clip_abs", 8.5))
    return np.clip(pred, -clip_lim, clip_lim)


def eval_deep_temp_gru_numpy(
    X: np.ndarray,
    npz_path: str,
    meta: dict[str, Any],
) -> np.ndarray:
    """PyTorch 1D-CNN + GRU modelini harici derin öğrenme kütüphanesi gerektirmeden saf NumPy ile çalıştırır."""
    n_rows = int(X.shape[0])
    if n_rows == 0 or not os.path.exists(npz_path):
        return np.zeros(n_rows, dtype=float)

    seq_len = int(meta.get("seq_len", 24))
    n_feat = int(meta.get("n_features", X.shape[1]))
    clip_abs = float(meta.get("clip_abs", 7.5))

    w = np.load(npz_path)
    feat_mean = w["feat_mean"].astype(np.float64)
    feat_std = np.maximum(w["feat_std"].astype(np.float64), 1e-6)
    conv_w = w["conv1_w"].astype(np.float64)      # (H, F, 3)
    conv_b = w["conv1_b"].astype(np.float64)      # (H,)
    w_ih = w["gru_w_ih"].astype(np.float64)       # (3H, H)
    w_hh = w["gru_w_hh"].astype(np.float64)       # (3H, H)
    b_ih = w["gru_b_ih"].astype(np.float64)       # (3H,)
    b_hh = w["gru_b_hh"].astype(np.float64)       # (3H,)
    fc_w = w["fc_w"].astype(np.float64)           # (1, H)
    fc_b = float(w["fc_b"].flat[0])

    h_dim = int(conv_w.shape[0])
    X_norm = (X[:, :n_feat].astype(np.float64) - feat_mean) / feat_std

    preds = np.zeros(n_rows, dtype=np.float64)
    w_k0 = conv_w[:, :, 0].T
    w_k1 = conv_w[:, :, 1].T
    w_k2 = conv_w[:, :, 2].T
    w_ih_t = w_ih.T
    w_hh_t = w_hh.T

    for idx in range(n_rows):
        if idx + 1 >= seq_len:
            seq = X_norm[idx + 1 - seq_len : idx + 1]
        else:
            pad_head = np.repeat(X_norm[0:1], seq_len - (idx + 1), axis=0)
            seq = np.vstack([pad_head, X_norm[: idx + 1]])

        # Sol tarafa 2 sıfır padding ile tam nedensel Conv1d (kernel=3) + ReLU
        seq_pad = np.vstack([np.zeros((2, n_feat), dtype=np.float64), seq])
        conv_out = np.maximum(
            0.0,
            seq_pad[0:seq_len] @ w_k0
            + seq_pad[1 : seq_len + 1] @ w_k1
            + seq_pad[2 : seq_len + 2] @ w_k2
            + conv_b,
        )

        # PyTorch nn.GRU birebir kapı denklemleri (r, z, n)
        h = np.zeros(h_dim, dtype=np.float64)
        for t_s in range(seq_len):
            gi = conv_out[t_s] @ w_ih_t + b_ih
            gh = h @ w_hh_t + b_hh
            r_g = 1.0 / (1.0 + np.exp(-np.clip(gi[:h_dim] + gh[:h_dim], -25.0, 25.0)))
            z_g = 1.0 / (1.0 + np.exp(-np.clip(gi[h_dim : 2 * h_dim] + gh[h_dim : 2 * h_dim], -25.0, 25.0)))
            n_g = np.tanh(gi[2 * h_dim :] + r_g * gh[2 * h_dim :])
            h = (1.0 - z_g) * n_g + z_g * h

        preds[idx] = float(h @ fc_w[0] + fc_b)

    return np.clip(preds, -clip_abs, clip_abs)


def _load_json_if_exists(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def load_hazard_model_payload(location_key: str) -> tuple[dict[str, Any], LocationConfig, float | None]:
    """Konum anahtarı için en uygun aktif istasyonun ağırlık dosyasını yükler."""
    resolved_loc: LocationConfig
    proxy_dist_km: float | None = None

    if location_key in ACTIVE_LOCATIONS:
        resolved_loc = ACTIVE_LOCATIONS[location_key]
    elif location_key in DISPLAY_ONLY_LOCATIONS:
        disp = DISPLAY_ONLY_LOCATIONS[location_key]
        resolved_loc = resolve_to_active_location(location_key)
        proxy_dist_km = disp.nearest_active_proxy_distance_km
    else:
        resolved_loc = ACTIVE_LOCATIONS["erhac"]

    loc_path = os.path.join(MODELS_DIR, f"weights_{resolved_loc.key}.json")
    payload = _load_json_if_exists(loc_path)
    if payload is None:
        payload = _load_json_if_exists(os.path.join(MODELS_DIR, "metacast_weights.json")) or {}
    return payload, resolved_loc, proxy_dist_km


def apply_spatial_topographic_ml(
    temp_c: np.ndarray,
    wind_kmh: np.ndarray,
    gust_kmh: np.ndarray,
    atm: dict[str, np.ndarray],
    *,
    station_loc: LocationConfig,
    point_topo: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """'Konumumu Kullan' (GPS) veya Rota noktası için Mekânsal-Topoğrafik ML düzeltmesini uygular.

    Eğitilmiş `models/spatial_topo.json` mevcutsa ve kör doğrulamadan geçmişse gerçek
    öğrenilmiş katsayıları kullanır; henüz eğitilmemişse yalnızca standart atmosferik
    hipsometrik gradyanı ve şeffaf bilgi notunu döndürür.
    """
    info: dict[str, Any] = {
        "applied": False,
        "source": "none",
        "delta_elev_m": 0.0,
        "point_tpi_m": point_topo.get("tpi"),
        "mean_temp_adj_c": 0.0,
        "mean_wind_mult": 1.0,
    }
    pt_elev = point_topo.get("elev")
    if pt_elev is None:
        return temp_c, wind_kmh, gust_kmh, info

    spatial_model = _load_json_if_exists(os.path.join(MODELS_DIR, "spatial_topo.json"))
    st_profiles = (spatial_model or {}).get("station_profiles", {})
    st_prof = st_profiles.get(station_loc.key)

    if st_prof is None:
        st_prof = extract_topographic_profile(station_loc.lat, station_loc.lon, exact_point_mode=False)

    st_elev = st_prof.get("elev") or station_loc.elevation_m
    if st_elev is None:
        return temp_c, wind_kmh, gust_kmh, info

    d_elev_100m = (float(pt_elev) - float(st_elev)) / 100.0
    d_tpi_10m = (float(point_topo.get("tpi") or 0.0) - float(st_prof.get("tpi") or 0.0)) / 10.0
    d_south = float(point_topo.get("southness") or 0.0) - float(st_prof.get("southness") or 0.0)
    pt_dam_prox = math.exp(-float(point_topo.get("karakaya_dist_km") or 40.0) / 15.0)
    st_dam_prox = math.exp(-float(st_prof.get("karakaya_dist_km") or 40.0) / 15.0)
    d_dam_prox = pt_dam_prox - st_dam_prox

    clear_day = (1.0 - atm["is_night"]) * (1.0 - atm["effective_ir_cloud"] / 100.0)

    if spatial_model and spatial_model.get("active", False):
        coefs = spatial_model.get("temp_coefs", {})
        c_lapse = float(coefs.get("d_elev_100m", -0.58))
        c_valley_inv = float(coefs.get("d_tpi_10m_x_clear_night", 0.18))
        c_aspect_day = float(coefs.get("d_southness_x_clear_day", 0.45))
        c_dam_night = float(coefs.get("d_dam_prox_x_night", 0.60))
        c_inv_elev = float(coefs.get("d_elev_100m_x_inversion", 0.0))
        c_inv_tpi = float(coefs.get("d_tpi_10m_x_inversion", 0.0))

        inv_s = atm["inversion_strength"]
        delta_t = (
            c_lapse * d_elev_100m
            + c_valley_inv * d_tpi_10m * atm["effective_clear_night"]
            + c_aspect_day * d_south * clear_day
            + c_dam_night * d_dam_prox * atm["is_night"]
            + c_inv_elev * d_elev_100m * inv_s
            + c_inv_tpi * d_tpi_10m * inv_s
        )
        delta_t = np.clip(delta_t, -7.0, 5.5)

        w_coefs = spatial_model.get("wind_coefs", {})
        cw_elev = float(w_coefs.get("d_elev_100m", 0.035))
        cw_tpi = float(w_coefs.get("d_tpi_10m", 0.025))
        wind_mult = np.clip(1.0 + cw_elev * d_elev_100m + cw_tpi * d_tpi_10m, 0.62, 1.55)
        source_lbl = f"spatial_ml ({spatial_model.get('pair_samples', 0)} eşzamanlı istasyon çifti)"
    else:
        # Spatial model henüz eğitilmediyse yalnızca fiziksel standart atmosfer gradyanı (ISA -0.60°C/100m)
        if abs(d_elev_100m) < 0.8:
            return temp_c, wind_kmh, gust_kmh, info
        delta_t = np.clip(-0.60 * d_elev_100m, -6.5, 4.5)
        wind_mult = np.ones_like(temp_c)
        source_lbl = "isa_lapse_fallback"

    adj_temp = np.round(temp_c + delta_t, 1)
    adj_wind = np.round(np.maximum(0.0, wind_kmh * wind_mult), 1)
    adj_gust = np.round(np.maximum(adj_wind, gust_kmh * wind_mult), 1)

    info.update({
        "applied": True,
        "source": source_lbl,
        "delta_elev_m": round(d_elev_100m * 100.0, 0),
        "point_tpi_m": point_topo.get("tpi"),
        "mean_temp_adj_c": round(float(np.mean(delta_t)), 2),
        "mean_wind_mult": round(float(np.mean(wind_mult)), 2),
    })
    return adj_temp, adj_wind, adj_gust, info


def detect_basin_inversion(
    atm: dict[str, np.ndarray],
    temp_c: np.ndarray,
    idx: int,
    location_name: str = "Malatya",
) -> str | None:
    """Havzada aktif sıcaklık terselmesi (enverziyon) varsa fiziksel gerekçesiyle uyarı üretir."""
    try:
        n = len(temp_c)
        if n == 0:
            return None
        i = max(0, min(n - 1, int(idx)))
        inv_s = float(atm["inversion_strength"][i])
        t2m = float(temp_c[i])
        t850 = float(atm["t850"][i])
        blh = float(atm["blh"][i])
        w = float(atm["w_mean"][i])
        pres = float(atm["ec_pres"][i])
        diff_850_2m = t850 - t2m

        if inv_s >= 0.30 or (diff_850_2m >= -1.5 and w <= 12.0 and blh <= 480.0):
            seviye = "KUVVETLİ" if inv_s >= 0.65 or diff_850_2m >= 0.5 else "AKTİF"
            return (
                f"🌫️ **{seviye} SICAKLIK TERSELMESİ (ENVERZİYON) UYARISI ({location_name}):** "
                f"850 hPa (~1.500 m) **{t850:+.1f}°C** iken yer seviyesi **{t2m:+.1f}°C**, "
                f"sınır tabakası **{blh:.0f} m** (sığ), rüzgâr **{w:.0f} km/s** ve basınç **{pres:.0f} hPa**. "
                f"Yüksek basınç kapağı soğuk ve nemli havayı ova/vadi tabanına hapsettiği için "
                f"alçak kesimler yüksek yamaçlardan daha soğuk, puslu/sisli ve ayazlı seyrediyor."
            )
        return None
    except Exception:
        return None


def detect_refreeze_black_ice(
    times: pd.Series,
    atm: dict[str, np.ndarray],
    temp_c: np.ndarray,
    precip_mm: np.ndarray,
    snow_cm: np.ndarray,
    start_idx: int = 0,
    location_name: str = "Malatya",
) -> str | None:
    """Yağış (ince kar/yağmur) sonrası sıcaklık düşüşüyle yeniden donma / kara buz riskini tespit eder."""
    try:
        n = len(temp_c)
        if n < 3:
            return None
        s_i = max(0, min(n - 1, int(start_idx)))
        soil_arr = atm["soil_t"]
        ir_cl_arr = atm["effective_ir_cloud"]
        rh_arr = atm["rh_pct"]

        refreeze_hours: list[int] = []
        prior_p_max = 0.0
        prior_snow_max = 0.0

        for i in range(s_i, n):
            win_start = max(0, i - 10)
            p_prev = float(np.sum(precip_mm[win_start:i])) if i > 0 else 0.0
            s_prev = float(np.sum(snow_cm[win_start:i])) if i > 0 else 0.0
            p_now = float(precip_mm[i])
            t_now = float(temp_c[i])
            soil_now = float(soil_arr[i])

            # Yağış durdu/hafifledi ama son 10 saatte yağış/kar vardı ve hava/zemin donma eşiğine indi
            if p_prev >= 0.3 and p_now <= 0.15 and (t_now <= 0.5 or soil_now <= 0.0):
                refreeze_hours.append(i)
                prior_p_max = max(prior_p_max, p_prev)
                prior_snow_max = max(prior_snow_max, s_prev)

        if refreeze_hours:
            h_first = pd.to_datetime(times.iloc[refreeze_hours[0]]).strftime("%H:00")
            h_last = pd.to_datetime(times.iloc[refreeze_hours[-1]]).strftime("%H:00")
            min_t = float(np.min(temp_c[refreeze_hours]))
            min_soil = float(np.min(soil_arr[refreeze_hours]))
            min_cl = float(np.min(ir_cl_arr[refreeze_hours]))
            clear_note = "gökyüzünün açılması ve " if min_cl <= 45.0 else ""

            if prior_snow_max >= 0.1:
                kar_yapisi = "ince/ıslak yapıdaki kar" if prior_snow_max < 3.5 else "yağan kar örtüsü"
                return (
                    f"🧊 **YAĞIŞ SONRASI BUZLANMA (KARA BUZ) UYARISI ({location_name}):** "
                    f"Öncesinde düşen **{kar_yapisi}** (~{prior_snow_max:.1f} cm / {prior_p_max:.1f} mm) kesildikten sonra "
                    f"**{h_first}–{h_last}** saatleri arasında {clear_note}sıcaklığın **{min_t:+.1f}°C** "
                    f"(zemin **{min_soil:+.1f}°C**) seviyesine inmesiyle yüzeyde sert buzlanma bekleniyor."
                )
            return (
                f"🧊 **ISLAK ZEMİN DONMA (KARA BUZ) UYARISI ({location_name}):** "
                f"**{prior_p_max:.1f} mm** yağışın ardından **{h_first}–{h_last}** saatleri arasında "
                f"{clear_note}sıcaklığın **{min_t:+.1f}°C** (zemin **{min_soil:+.1f}°C**) altına düşmesiyle "
                f"ıslak yol, köprü ve kaldırımlarda gizli buzlanma riski var."
            )

        # Yağış olmasa da çok yüksek nem + açık gece ayazıyla sessiz kırağı/buzlanma
        frost_ice_hours = [
            i for i in range(s_i, n)
            if float(temp_c[i]) <= -1.0 and float(soil_arr[i]) <= -0.5 and float(rh_arr[i]) >= 86.0
        ]
        if len(frost_ice_hours) >= 2:
            h_first = pd.to_datetime(times.iloc[frost_ice_hours[0]]).strftime("%H:00")
            h_last = pd.to_datetime(times.iloc[frost_ice_hours[-1]]).strftime("%H:00")
            min_t = float(np.min(temp_c[frost_ice_hours]))
            max_rh = float(np.max(rh_arr[frost_ice_hours]))
            return (
                f"🧊 **KIRAĞI & SESSİZ BUZLANMA UYARISI ({location_name}):** "
                f"Yağış beklenmese de yüksek nem (**%{max_rh:.0f}**) ve gece ayazıyla **{h_first}–{h_last}** "
                f"saatleri arasında sıcaklık **{min_t:+.1f}°C** seviyesine düşeceğinden köprü, viyadük ve gölge yollarda kırağı kaynaklı buzlanma oluşabilir."
            )
        return None
    except Exception:
        return None


def classify_comprehensive_events(
    atm: dict[str, np.ndarray],
    temp_c: np.ndarray,
    wind_kmh: np.ndarray,
    gust_kmh: np.ndarray,
    precip_mm: np.ndarray,
    elev_m: float | None,
    location_key: str | None = None,
) -> tuple[list[str], list[str], list[str], dict[str, np.ndarray]]:
    """Yüzey + 850/700/500 hPa + alçak/orta/yüksek bulut + BLH profiliyle tüm meteorolojik hadiseleri sınıflandırır."""
    n = len(temp_c)
    eff_elev = float(elev_m) if elev_m is not None else 950.0
    wb = np.minimum(atm["wet_bulb_c"], compute_stull_wet_bulb(temp_c, atm["rh_pct"]))
    dew_dep = np.maximum(0.0, temp_c - atm["dew_c"])
    lapse_850_500 = atm["t850"] - atm["t500"]

    # Erhaç resmi METAR verisiyle eğitilmiş ML Faz Sınıflandırıcısı (yalnızca Erhaç için aktif)
    phase_ml_probs: dict[int, np.ndarray] | None = None
    if location_key == "erhac":
        ph_model = _load_json_if_exists(os.path.join(MODELS_DIR, "phase_erhac.json"))
        if ph_model and ph_model.get("active", False) and ph_model.get("coef"):
            try:
                X_ph = np.column_stack([
                    temp_c,
                    atm["wet_bulb_c"],
                    compute_stull_wet_bulb(temp_c, atm["rh_pct"]),
                    atm["t850"],
                    atm["frz_level"] / 1000.0,
                    atm["rh_pct"] / 100.0,
                    atm["blh"] / 1000.0,
                    dew_dep,
                ])
                ph_mean = np.asarray(ph_model["mean"], dtype=float)
                ph_std = np.maximum(np.asarray(ph_model["std"], dtype=float), 1e-6)
                ph_coef = np.asarray(ph_model["coef"], dtype=float)
                ph_int = np.asarray(ph_model["intercept"], dtype=float)
                ph_cls = [int(c) for c in ph_model.get("classes", [])]
                X_ph_n = (X_ph - ph_mean) / ph_std
                if len(ph_cls) == 2 and ph_coef.shape[0] == 1:
                    p1 = np.asarray(sigmoid(X_ph_n @ ph_coef[0] + ph_int[0]), dtype=float)
                    phase_ml_probs = {ph_cls[0]: 1.0 - p1, ph_cls[1]: p1}
                elif ph_coef.shape[0] == len(ph_cls):
                    logits = X_ph_n @ ph_coef.T + ph_int
                    logits = logits - np.max(logits, axis=1, keepdims=True)
                    exps = np.exp(np.clip(logits, -25.0, 25.0))
                    probs_m = exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-9)
                    phase_ml_probs = {ph_cls[k]: probs_m[:, k] for k in range(len(ph_cls))}
            except Exception:
                phase_ml_probs = None

    event_labels: list[str] = []
    event_colors: list[str] = []
    sky_labels: list[str] = []

    prob_frost = np.zeros(n, dtype=float)
    prob_snow = np.zeros(n, dtype=float)
    prob_rain = np.zeros(n, dtype=float)
    prob_storm = np.zeros(n, dtype=float)
    prob_fog = np.zeros(n, dtype=float)
    prob_conv = np.zeros(n, dtype=float)

    for i in range(n):
        t = float(temp_c[i])
        wb_i = float(wb[i])
        p = float(precip_mm[i])
        g = float(gust_kmh[i])
        w = float(wind_kmh[i])
        t850 = float(atm["t850"][i])
        t700 = float(atm["t700"][i])
        t500 = float(atm["t500"][i])
        frz = float(atm["frz_level"][i])
        soil = float(atm["soil_t"][i])
        vis = float(atm["vis_m"][i])
        cl_tot = float(atm["cloud_total"][i])
        cl_low = float(atm["cloud_low"][i])
        cl_mid = float(atm["cloud_mid"][i])
        cl_high = float(atm["cloud_high"][i])
        ir_cl = float(atm["effective_ir_cloud"][i])
        blh = float(atm["blh"][i])
        cape_i = float(atm["cape"][i])
        cin_i = float(atm["cin"][i])
        li_i = float(atm["li"][i])
        blk = float(atm["mountain_blockage"][i])
        dd = float(dew_dep[i])
        lapse_i = float(lapse_850_500[i])

        # Gökyüzü / Bulut Katmanı Sınıflandırması
        if cl_low >= 75.0:
            sky_labels.append("☁️ Kapalı (Alçak Stratus)")
        elif cl_tot >= 80.0 and cl_low < 30.0 and cl_high >= 65.0:
            sky_labels.append("🌥️ Yüksek Bulutlu (İnce Sirüs)")
        elif cl_tot >= 78.0:
            sky_labels.append("☁️ Çok Bulutlu")
        elif cl_tot >= 40.0:
            sky_labels.append("⛅ Parçalı Bulutlu")
        elif cl_tot >= 15.0:
            sky_labels.append("🌤️ Az Bulutlu")
        else:
            sky_labels.append("☀️ Açık")

        # Sürekli Fiziksel Hadise Olasılıkları (%)
        prob_frost[i] = float(
            sigmoid((1.6 - min(t, soil + 0.3)) * 1.45 + (40.0 - ir_cl) * 0.035 - max(0.0, w - 12.0) * 0.08) * 100.0
        ) if t <= 4.5 else 0.0
        prob_fog[i] = float(
            np.clip(
                sigmoid((1.8 - dd) * 1.7 + (450.0 - blh) / 180.0 + (12.0 - g) * 0.12 + (cl_low - 40.0) * 0.02) * 100.0,
                0.0,
                98.0,
            )
        ) if p <= 0.15 else 10.0
        prob_conv[i] = float(
            sigmoid((cape_i - 550.0) / 280.0 + (lapse_i - 25.5) * 0.45 - max(0.0, cin_i - 80.0) / 90.0) * 100.0
        ) if (cape_i >= 150.0 or lapse_i >= 25.5) else 0.0
        eff_gust = g * (1.0 - 0.32 * blk)
        prob_storm[i] = float(sigmoid((eff_gust - 42.0) / 6.5) * 100.0)

        is_convective_hail = (
            (cape_i >= 800.0 and cin_i <= 100.0 and li_i <= -2.0 and p >= 0.5)
            or (t500 <= -22.0 and cape_i >= 550.0 and g >= 40.0 and p >= 0.4)
            or (lapse_i >= 28.5 and cape_i >= 450.0 and p >= 0.8)
        )
        # Sıcak kama (850 hPa > +0.5°C) + yer donma altı (T <= 0.0°C) -> Donan Yağmur / Buzlanma
        is_freezing_rain = p > 0.08 and t850 >= 0.6 and t <= 0.0 and wb_i <= 0.2
        if p > 0.05 and phase_ml_probs is not None:
            ml_p_rain = float(phase_ml_probs.get(0, np.zeros(n))[i])
            ml_p_sleet = float(phase_ml_probs.get(1, np.zeros(n))[i])
            ml_p_snow = float(phase_ml_probs.get(2, np.zeros(n))[i])
            is_snow = ml_p_snow >= max(ml_p_rain, ml_p_sleet) and ml_p_snow >= 0.45 and t <= 3.5
            is_sleet = (not is_snow) and (ml_p_sleet >= 0.35 or (ml_p_snow >= 0.28 and t <= 4.0))
            prob_snow[i] = round(min(98.0, (ml_p_snow + 0.5 * ml_p_sleet) * 100.0), 1)
            prob_rain[i] = round(min(98.0, (ml_p_rain + 0.5 * ml_p_sleet) * 100.0), 1)
        else:
            is_snow = p > 0.05 and (
                wb_i <= 0.5 or (t850 <= -5.0 and frz <= (eff_elev + 250.0))
            )
            is_sleet = p > 0.05 and (not is_snow) and (wb_i <= 1.8 and t850 <= -2.8)
            if p > 0.05:
                if is_snow:
                    prob_snow[i] = min(98.0, 55.0 + p * 18.0 + max(0.0, 1.0 - wb_i) * 15.0)
                elif is_sleet:
                    prob_snow[i] = 48.0
                    prob_rain[i] = 52.0
                else:
                    prob_rain[i] = min(98.0, 50.0 + p * 20.0)

        if p <= 0.05:
            if vis <= 1000.0 or (dd <= 1.2 and g <= 11.0 and blh <= 380.0):
                event_labels.append("🌫️ Yoğun Sis / Pus" if t > 0.0 else "🌫️ Kırağı / Donan Sis")
                event_colors.append("#94a3b8")
            elif t <= -0.5 and ir_cl <= 35.0 and w <= 12.0:
                event_labels.append("🧊 Radyasyon Ayazı / Don")
                event_colors.append("#38bdf8")
            elif t <= -1.0 and w > 12.0:
                event_labels.append("❄️ Cephesel Ayaz / Don")
                event_colors.append("#60a5fa")
            elif eff_gust >= 48.0:
                event_labels.append("💨 Kuvvetli Fırtına")
                event_colors.append("#f97316")
            else:
                event_labels.append("Yağış Yok")
                event_colors.append("rgba(0,0,0,0)")
        elif is_convective_hail:
            event_labels.append("⚡ Dolu / Süper Hücre" if cape_i >= 800.0 else "⛈️ Gök Gürültülü Sağanak")
            event_colors.append("#e91e63")
        elif is_freezing_rain:
            event_labels.append("🧊 Donan Yağmur (Buzlanma)")
            event_colors.append("#f43f5e")
        elif is_snow:
            if g >= 38.0 and p >= 0.4:
                event_labels.append("🌨️ Kar Fırtınası / Tipi")
                event_colors.append("#e0f2fe")
            elif soil <= 0.5:
                event_labels.append("❄️ Kar (Örtü Yapıcı)")
                event_colors.append("#90caf9")
            else:
                event_labels.append("🌨️ Kar / Zemin Islak")
                event_colors.append("#bae6fd")
        elif is_sleet:
            event_labels.append("🌨️ Karla Karışık Yağmur")
            event_colors.append("#64b5f6")
        elif p >= 3.5:
            event_labels.append("🌧️ Kuvvetli Sağanak")
            event_colors.append("#0277bd")
        else:
            event_labels.append("💧 Sıvı Yağmur")
            event_colors.append("#0288d1")

    return (
        event_labels,
        event_colors,
        sky_labels,
        {
            "frost": np.round(prob_frost, 1),
            "snow": np.round(prob_snow, 1),
            "rain": np.round(prob_rain, 1),
            "storm": np.round(prob_storm, 1),
            "fog": np.round(prob_fog, 1),
            "convective": np.round(prob_conv, 1),
        },
    )


def estimate_snow_accumulation_cm(
    atm: dict[str, np.ndarray],
    temp_c: np.ndarray,
    wind_kmh: np.ndarray,
    precip_mm: np.ndarray,
    event_labels: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fiziksel Kar-Su Oranı (SLR) + rüzgâr sıkıştırması + 0 cm zemin sıcaklığıyla saatlik kar örtüsünü (cm) hesaplar."""
    n = len(temp_c)
    eff_t = 0.65 * temp_c + 0.35 * atm["t850"]
    raw_slr = np.clip(8.5 - 0.80 * eff_t, 5.5, 16.5)
    wind_comp = np.clip(1.0 - np.maximum(0.0, wind_kmh - 22.0) * 0.008, 0.72, 1.0)
    eff_slr = np.round(raw_slr * wind_comp, 1)

    # Zemin (0 cm) tutunma katsayısı: <=0°C tam tutunma, +2°C üzerinde erime
    stick_fac = np.clip((2.0 - atm["soil_t"]) / 2.0, 0.0, 1.0)
    phase_fac = np.zeros(n, dtype=float)
    for i, lbl in enumerate(event_labels):
        if "Karla Karışık" in lbl:
            phase_fac[i] = 0.25
        elif "Kar" in lbl:
            phase_fac[i] = 1.0

    # 1 mm su eşdeğeri * SLR / 10 = cm kar yüksekliği
    snow_cm = np.round((precip_mm * eff_slr / 10.0) * stick_fac * phase_fac, 2)
    return snow_cm, eff_slr, np.round(stick_fac, 2)


def explain_hourly_weather_physics(
    atm: dict[str, np.ndarray],
    temp_c: np.ndarray,
    wind_kmh: np.ndarray,
    gust_kmh: np.ndarray,
    precip_mm: np.ndarray,
    event_label: str,
    sky_label: str,
    snow_cm_hourly: np.ndarray,
    slr_arr: np.ndarray,
    idx: int,
) -> str:
    """Seçili saatte hava olayının NEDEN bu şekilde gerçekleştiğini kısa, net ve fiziksel verilerle açıklar."""
    n = len(temp_c)
    if n == 0:
        return ""
    i = max(0, min(n - 1, int(idx)))
    t = float(temp_c[i])
    t850 = float(atm["t850"][i])
    wb = float(min(atm["wet_bulb_c"][i], compute_stull_wet_bulb(t, float(atm["rh_pct"][i]))))
    soil = float(atm["soil_t"][i])
    blh = float(atm["blh"][i])
    w = float(wind_kmh[i])
    g = float(gust_kmh[i])
    p = float(precip_mm[i])
    rh = float(atm["rh_pct"][i])
    cl_low = float(atm["cloud_low"][i])
    inv_s = float(atm["inversion_strength"][i])
    s_cm = float(snow_cm_hourly[i]) if i < len(snow_cm_hourly) else 0.0
    tot_cm = float(np.sum(snow_cm_hourly))
    slr = float(slr_arr[i]) if i < len(slr_arr) else 10.0

    if "Donan Yağmur" in event_label:
        return (
            f"🧊 **Neden Donan Yağmur?** 850 hPa **{t850:+.1f}°C** ile üst katmanda sıcak kama oluştururken "
            f"yer seviyesi **{t:+.1f}°C** (zemin **{soil:+.1f}°C**); düşen yağmur yüzeye temas edince anında donuyor."
        )
    if "Dolu" in event_label or "Gök Gürültülü" in event_label:
        cape_i = float(atm["cape"][i])
        return (
            f"⚡ **Neden Konvektif/Oraj?** Atmosfer kararsızlığı yüksek (**CAPE {cape_i:.0f} J/kg**, 500 hPa **{float(atm['t500'][i]):.1f}°C**) "
            f"ve hamle **{g:.0f} km/s**; dikey hava akımları kuvvetli sağanak/dolu üretiyor."
        )
    if "Karla Karışık" in event_label:
        return (
            f"🌨️ **Neden Karla Karışık Yağmur?** 850 hPa **{t850:+.1f}°C** soğuk, ancak yer sıcaklığı **{t:+.1f}°C** ve "
            f"ıslak hazne **{wb:+.1f}°C** sınırda kaldığı için kar yere inerken kısmen eriyerek yağmurla karışıyor "
            f"(yağış **{p:.1f} mm/sa**)."
        )
    if "Kar" in event_label:
        if soil > 1.0:
            return (
                f"🌨️ **Neden Islak Kar / Düşük Örtü?** 850 hPa **{t850:+.1f}°C** ve ıslak hazne **{wb:+.1f}°C** kar fazını sağlıyor, "
                f"ancak zemin **{soil:+.1f}°C** olduğu için düşen kar (**{p:.1f} mm/sa**) zeminde kısmen eriyor "
                f"(tahmini birikim: **{s_cm:.1f} cm/sa**, 24s toplam **~{tot_cm:.1f} cm**)."
            )
        return (
            f"❄️ **Neden Örtü Yapıcı Kar?** 850 hPa **{t850:+.1f}°C**, yer **{t:+.1f}°C**, ıslak hazne **{wb:+.1f}°C** ve "
            f"zemin **{soil:+.1f}°C** (tutunma yüksek). **{p:.1f} mm/sa** yağış, **SLR ~{slr:.0f}:1** yoğunluğuyla "
            f"saatte **~{s_cm:.1f} cm** (günlük toplam **~{tot_cm:.1f} cm**) kar örtüsü üretebilir."
        )
    if p > 0.05:
        if t850 <= -1.0:
            return (
                f"💧 **Neden Kar Değil Yağmur?** 850 hPa **{t850:+.1f}°C** olsa da yer sıcaklığı **{t:+.1f}°C** ve "
                f"ıslak hazne **{wb:+.1f}°C** donma eşiğinin üzerinde kaldığı için yağış (**{p:.1f} mm/sa**) sıvı yağmur olarak düşüyor."
            )
        return (
            f"💧 **Yağış Analizi:** Yer **{t:+.1f}°C**, 850 hPa **{t850:+.1f}°C** ve nem **%{rh:.0f}**; "
            f"tüm alt katman pozitif sıcaklıkta olduğu için **{p:.1f} mm/sa** sıvı yağmur bekleniyor."
        )
    if inv_s >= 0.30:
        return (
            f"🌫️ **Neden Normalden Soğuk/Puslu?** 850 hPa **{t850:+.1f}°C** iken yer **{t:+.1f}°C**, sınır tabakası **{blh:.0f} m** "
            f"ve rüzgâr zayıf (**{w:.0f} km/s**). Sıcaklık terselmesi (enverziyon) soğuk ve nemli (**%{rh:.0f}**) havayı ovada hapsediyor."
        )
    if "Sis" in event_label or "Kırağı" in event_label:
        return (
            f"🌫️ **Neden Sis/Pus?** Nem **%{rh:.0f}**, rüzgâr zayıf (**{w:.0f} km/s**) ve sınır tabakası sığ (**{blh:.0f} m**); "
            f"hava karışmadığı için yüzeye yakın yoğunlaşma oluşuyor."
        )
    if "Radyasyon Ayazı" in event_label:
        return (
            f"🧊 **Neden Radyasyon Ayazı?** Gökyüzü açık/ince bulutlu (alçak bulut **%{cl_low:.0f}**) ve rüzgâr hafif (**{w:.0f} km/s**); "
            f"yerden uzaya ısı kaybı hızlı olduğu için sıcaklık **{t:+.1f}°C** (zemin **{soil:+.1f}°C**) seviyesine düşüyor."
        )
    if "Cephesel Ayaz" in event_label:
        return (
            f"❄️ **Neden Cephesel Soğuma?** 850 hPa **{t850:+.1f}°C** soğuk hava taşınımı ve **{w:.0f} km/s** rüzgârla "
            f"yer seviyesi **{t:+.1f}°C** altında seyrediyor."
        )
    if "Fırtına" in event_label:
        return (
            f"💨 **Neden Kuvvetli Rüzgâr?** Basınç gradyanı ve açık rüzgâr koridoru nedeniyle rüzgâr hamleleri **{g:.0f} km/s** seviyesine ulaşıyor."
        )
    return (
        f"🌤️ **Atmosfer Özeti:** {sky_label} • Yer **{t:+.1f}°C**, 850 hPa **{t850:+.1f}°C**, nem **%{rh:.0f}**, "
        f"rüzgâr **{w:.0f} km/s** (hamle **{g:.0f} km/s**); belirgin yağış beklenmiyor."
    )


def predict_location_hourly(
    df_nwp: pd.DataFrame,
    location_key: str,
    *,
    exact_point_mode: bool = False,
    point_lat: float | None = None,
    point_lon: float | None = None,
    point_topo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verilen NWP çerçevesi ve konum için tüm sayısal, topoğrafik ve hadise ML tahminlerini üretir."""
    if df_nwp is None or df_nwp.empty:
        raise ValueError("Tahmin için boş DataFrame verildi.")

    # 1. Aktif referans istasyonu çözümle
    proxy_dist_km: float | None = None
    if exact_point_mode and point_lat is not None and point_lon is not None:
        resolved_loc, proxy_dist_km = find_nearest_active_location(point_lat, point_lon)
        hazard_payload = _load_json_if_exists(os.path.join(MODELS_DIR, f"weights_{resolved_loc.key}.json"))
        if hazard_payload is None:
            hazard_payload = _load_json_if_exists(os.path.join(MODELS_DIR, "metacast_weights.json")) or {}
    else:
        hazard_payload, resolved_loc, proxy_dist_km = load_hazard_model_payload(location_key)

    atm = extract_atmospheric_frame(df_nwp)

    # 2. Sayısal MOS Regresyon Katmanı (`models/numerical_<key>.json`)
    num_path = os.path.join(MODELS_DIR, f"numerical_{resolved_loc.key}.json")
    num_payload = _load_json_if_exists(num_path)

    # NWP referans (eğitilmiş MOS modeli yoksa dürüst ve şeffaf fiziksel baz)
    t_stack = np.vstack([atm["ec_t"], atm["gfs_t"], atm["icon_t"]])
    t_med = np.median(t_stack, axis=0)
    t_mean = np.mean(t_stack, axis=0)
    t_spr = np.ptp(t_stack, axis=0)
    nwp_base_temp = np.where(t_spr > 3.0, 0.70 * t_med + 0.30 * t_mean, t_mean)

    w_stack = np.vstack([atm["ec_w"], atm["gfs_w"], atm["icon_w"]])
    nwp_base_wind = np.median(w_stack, axis=0)

    g_stack = np.vstack([atm["ec_g"], atm["gfs_g"], atm["icon_g"]])
    g_med = np.median(g_stack, axis=0)
    g_mean = np.mean(g_stack, axis=0)
    g_spr = np.ptp(g_stack, axis=0)
    nwp_base_gust = np.where(g_spr > 8.0, 0.70 * g_med + 0.30 * g_mean, g_mean)

    temp_ml_active = False
    temp_ml_arch = "nwp_fallback"
    wind_ml_active = False
    gust_ml_active = False

    # Öncelik 1: Aktif Derin Öğrenme (1D-CNN + GRU) Şampiyonu varsa onu kullan
    deep_meta_path = os.path.join(MODELS_DIR, f"deep_temp_{resolved_loc.key}_meta.json")
    deep_npz_path = os.path.join(MODELS_DIR, f"deep_temp_{resolved_loc.key}.npz")
    deep_meta = _load_json_if_exists(deep_meta_path)
    if deep_meta and deep_meta.get("active", False) and os.path.exists(deep_npz_path):
        try:
            X_num_t = build_numerical_temp_matrix(atm)
            delta_t_deep = eval_deep_temp_gru_numpy(X_num_t, deep_npz_path, deep_meta)
            pred_temp = np.round(atm["ec_t"] + delta_t_deep, 1)
            temp_ml_active = True
            temp_ml_arch = "deep_1dcnn_gru"
        except Exception:
            temp_ml_active = False

    if not temp_ml_active and num_payload and num_payload.get("temp_model", {}).get("active", False):
        X_num_t = build_numerical_temp_matrix(atm)
        delta_t_ml = eval_json_regressor(num_payload["temp_model"], X_num_t)
        pred_temp = np.round(atm["ec_t"] + delta_t_ml, 1)
        temp_ml_active = True
        temp_ml_arch = str(num_payload["temp_model"].get("model_type", "mos_ml"))
    elif not temp_ml_active:
        rad_cool = atm["effective_clear_night"] * 0.9
        pred_temp = np.round(nwp_base_temp - rad_cool, 1)

    if num_payload and num_payload.get("wind_model", {}).get("active", False):
        X_num_w = build_numerical_wind_matrix(atm)
        delta_w_ml = eval_json_regressor(num_payload["wind_model"], X_num_w)
        pred_wind = np.round(np.maximum(0.0, atm["ec_w"] + delta_w_ml), 1)
        wind_ml_active = True
    else:
        pred_wind = np.round(np.maximum(0.0, nwp_base_wind), 1)

    if num_payload and num_payload.get("gust_model", {}).get("active", False):
        X_num_g = build_numerical_wind_matrix(atm)
        delta_g_ml = eval_json_regressor(num_payload["gust_model"], X_num_g)
        pred_gust = np.round(np.maximum(pred_wind, atm["ec_g"] + delta_g_ml), 1)
        gust_ml_active = True
    else:
        orog_drag = np.where((atm["mountain_blockage"] >= 0.55) & (nwp_base_gust >= 25.0), 1.0 - 0.18 * atm["mountain_blockage"], 1.0)
        pred_gust = np.round(np.maximum(pred_wind, nwp_base_gust * orog_drag), 1)

    # Yağış miktarı: çoklu model uzlaşısı + alt katman nem doygunluğu (virga düzeltmesi)
    p_stack = np.vstack([atm["ec_p"], atm["gfs_p"], atm["icon_p"]])
    p_med = np.median(p_stack, axis=0)
    p_mean = np.mean(p_stack, axis=0)
    rain_models = np.sum(p_stack >= 0.1, axis=0)
    raw_p = np.where(rain_models <= 1, p_med, 0.60 * p_med + 0.40 * p_mean)

    dp_dep = np.maximum(0.0, pred_temp - np.minimum(pred_temp, atm["dew_c"]))
    # 700 hPa üretim katmanı doygun ve alt katman kuruysa virga sönümlemesi uygula
    sublim_k = np.where(pred_temp <= 1.5, 0.035, 0.10)
    evap_fac = np.where(atm["rh700"] >= 70.0, np.exp(-sublim_k * dp_dep), np.exp(-1.25 * sublim_k * dp_dep))
    pred_precip = np.where(raw_p <= 0.02, 0.0, np.round(raw_p * evap_fac, 1))
    pred_precip = np.where((raw_p * evap_fac >= 0.03) & (pred_precip < 0.1), 0.1, pred_precip)

    # 3. GPS / Noktasal Modda Mekânsal-Topoğrafik ML Düzeltmesi
    topo_adjustment_meta: dict[str, Any] = {"applied": False, "source": "district_general_mode"}
    eff_elev = resolved_loc.elevation_m
    if exact_point_mode:
        if point_topo is None and point_lat is not None and point_lon is not None:
            point_topo = extract_topographic_profile(point_lat, point_lon, exact_point_mode=True)
        if point_topo is not None:
            eff_elev = point_topo.get("elev") or eff_elev
            pred_temp, pred_wind, pred_gust, topo_adjustment_meta = apply_spatial_topographic_ml(
                pred_temp,
                pred_wind,
                pred_gust,
                atm,
                station_loc=resolved_loc,
                point_topo=point_topo,
            )

    # 4. Çok Katmanlı Hadise Sınıflandırması + Fiziksel Kar Örtüsü (SLR cm)
    event_labels, event_colors, sky_labels, event_probs = classify_comprehensive_events(
        atm, pred_temp, pred_wind, pred_gust, pred_precip, eff_elev, location_key=resolved_loc.key
    )
    snow_cm_hourly, slr_ratio, snow_stick_fac = estimate_snow_accumulation_cm(
        atm, pred_temp, pred_wind, pred_precip, event_labels
    )

    # 5. Afet / Risk Sınıflandırma Modeli (8-özellik v5 & 14-özellik v6 + GBDT hibrit uyumlu)
    X_haz_full = build_hazard_feature_matrix(atm, temp_ref=pred_temp, precip_ref=pred_precip, gust_ref=pred_gust)
    weights = np.asarray(hazard_payload.get("weights", [0.35, -0.05, 0.1, -0.1, 0.85, 0.01, 2.1, -0.7]), dtype=float)
    n_w = len(weights)
    X_haz = X_haz_full[:, :n_w]
    mean_h = np.asarray(hazard_payload.get("mean", np.zeros(n_w)), dtype=float)[:n_w]
    std_h = np.asarray(hazard_payload.get("std", np.ones(n_w)), dtype=float)[:n_w]
    bias_h = float(hazard_payload.get("bias", -1.5))

    X_haz_norm = (X_haz - mean_h) / np.maximum(std_h, 1e-8)
    logreg_logits = np.dot(X_haz_norm, weights) + bias_h
    logreg_prob = np.asarray(sigmoid(logreg_logits), dtype=float)

    gbdt_spec = hazard_payload.get("gbdt_classifier")
    if isinstance(gbdt_spec, dict) and gbdt_spec.get("trees"):
        gbdt_n = int(gbdt_spec.get("n_features", n_w))
        gbdt_raw = np.full(X_haz_full.shape[0], float(gbdt_spec.get("init_logit", 0.0)), dtype=float)
        lr_g = float(gbdt_spec.get("learning_rate", 0.08))
        for tree in gbdt_spec["trees"]:
            gbdt_raw += lr_g * eval_json_tree(tree, X_haz_full[:, :gbdt_n])
        gbdt_prob = np.asarray(sigmoid(gbdt_raw), dtype=float)
        blend_alpha = float(gbdt_spec.get("blend_weight", 0.55))
        final_prob = blend_alpha * gbdt_prob + (1.0 - blend_alpha) * logreg_prob
    else:
        final_prob = logreg_prob

    risk_pct = np.round(np.clip(final_prob * 100.0, 0.0, 99.9), 1)
    opt_thr_pct = round(float(hazard_payload.get("optimal_threshold", 0.40)) * 100.0, 1)

    # 5b. 6 Ayrı Olay Uzman ML Modeli (aktif ve 2024 kör testini geçmişse fiziksel olasılığın yerini alır)
    specialist_ml_active: list[str] = []
    spec_models = hazard_payload.get("specialist_models")
    if isinstance(spec_models, dict):
        for ev_k in ("frost", "snow", "rain", "fog", "storm", "convective"):
            sp = spec_models.get(ev_k)
            if isinstance(sp, dict) and sp.get("active", False) and sp.get("weights"):
                try:
                    w_sp = np.asarray(sp["weights"], dtype=float)
                    n_sp = len(w_sp)
                    m_sp = np.asarray(sp["mean"], dtype=float)[:n_sp]
                    s_sp = np.maximum(np.asarray(sp["std"], dtype=float)[:n_sp], 1e-8)
                    b_sp = float(sp.get("bias", -2.0))
                    X_sp_n = (X_haz_full[:, :n_sp] - m_sp) / s_sp
                    p_sp_lr = np.asarray(sigmoid(np.dot(X_sp_n, w_sp) + b_sp), dtype=float)
                    sp_gbdt = sp.get("gbdt")
                    if isinstance(sp_gbdt, dict) and sp_gbdt.get("trees"):
                        g_n = int(sp_gbdt.get("n_features", n_sp))
                        g_raw = np.full(X_haz_full.shape[0], float(sp_gbdt.get("init_logit", 0.0)), dtype=float)
                        g_lr = float(sp_gbdt.get("learning_rate", 0.08))
                        for tr_sp in sp_gbdt["trees"]:
                            g_raw += g_lr * eval_json_tree(tr_sp, X_haz_full[:, :g_n])
                        p_sp_g = np.asarray(sigmoid(g_raw), dtype=float)
                        bw = float(sp_gbdt.get("blend_weight", 0.5))
                        p_sp = bw * p_sp_g + (1.0 - bw) * p_sp_lr
                    else:
                        p_sp = p_sp_lr
                    event_probs[ev_k] = np.round(np.clip(p_sp * 100.0, 0.0, 99.9), 1)
                    specialist_ml_active.append(ev_k)
                except Exception:
                    pass

    # 6. Tüm Özellikler İçin XAI Katkı Matrisi (n_hours x n_features)
    xai_contributions = X_haz_norm * weights[None, :]
    xai_meta = HAZARD_FEATURE_METADATA[:n_w]

    return {
        "temp_c": pred_temp,
        "wind_kmh": pred_wind,
        "gust_kmh": pred_gust,
        "precip_mm": pred_precip,
        "snow_cm": snow_cm_hourly,
        "slr_ratio": slr_ratio,
        "snow_stick_factor": snow_stick_fac,
        "total_snow_cm": round(float(np.sum(snow_cm_hourly)), 1),
        "cloud_pct": np.round(atm["cloud_total"], 0),
        "cloud_low_pct": np.round(atm["cloud_low"], 0),
        "cloud_mid_pct": np.round(atm["cloud_mid"], 0),
        "cloud_high_pct": np.round(atm["cloud_high"], 0),
        "effective_ir_cloud_pct": np.round(atm["effective_ir_cloud"], 0),
        "rh_pct": np.round(atm["rh_pct"], 0),
        "dew_point_c": np.round(atm["dew_c"], 1),
        "wet_bulb_c": np.round(atm["wet_bulb_c"], 1),
        "pressure_hpa": np.round((atm["ec_pres"] + atm["gfs_pres"] + atm["icon_pres"]) / 3.0, 1),
        "wind_dir_deg": np.round(atm["w_dir"], 0),
        "risk_pct": risk_pct,
        "optimal_threshold_pct": opt_thr_pct,
        "event_labels": event_labels,
        "event_colors": event_colors,
        "sky_labels": sky_labels,
        "event_probabilities": event_probs,
        "xai_contributions": xai_contributions,
        "xai_feature_meta": xai_meta,
        "atm": atm,
        "model_meta": {
            "resolved_location_key": resolved_loc.key,
            "resolved_location_name": resolved_loc.display_name,
            "proxy_distance_km": proxy_dist_km,
            "temp_ml_active": temp_ml_active,
            "temp_ml_arch": temp_ml_arch,
            "wind_ml_active": wind_ml_active,
            "gust_ml_active": gust_ml_active,
            "specialist_ml_active": specialist_ml_active,
            "numerical_metrics": (num_payload or {}).get("metrics", {}),
            "numerical_samples": (num_payload or {}).get("sample_counts", {}),
            "hazard_feature_count": n_w,
            "hazard_has_gbdt": bool(isinstance(gbdt_spec, dict) and gbdt_spec.get("trees")),
            "hazard_last_calibrated": hazard_payload.get("last_calibrated_timestamp", "Bilinmiyor"),
            "hazard_live_records": int(hazard_payload.get("live_station_records", 0)),
            "hazard_total_records": int(hazard_payload.get("total_logs_trained", 0)),
            "topo_adjustment": topo_adjustment_meta,
        },
    }


def fetch_and_predict_extended_regime_14d(
    lat: float,
    lon: float,
    location_key: str,
    *,
    exact_point_mode: bool = False,
    point_topo: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """8–14. günler için uydurma saatlik derece yerine çoklu-model olasılıksal sinoptik rejim tahmini üretir."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "wet_bulb_temperature_2m",
            "precipitation",
            "snowfall",
            "wind_speed_10m",
            "wind_gusts_10m",
            "wind_direction_10m",
            "cloud_cover",
            "cloud_cover_low",
            "cloud_cover_mid",
            "cloud_cover_high",
            "surface_pressure",
            "temperature_850hPa",
            "temperature_700hPa",
            "temperature_500hPa",
            "relative_humidity_700hPa",
            "wind_speed_850hPa",
            "freezing_level_height",
            "boundary_layer_height",
            "soil_temperature_0cm",
            "cape",
            "lifted_index",
        ],
        "models": ["ecmwf_ifs", "gfs_seamless", "icon_seamless"],
        "forecast_days": 14,
        "timezone": "Europe/Istanbul",
    }
    try:
        resp = requests.get(url, params=params, timeout=12)
        if resp.status_code != 200:
            return []
        hourly = resp.json().get("hourly", {})
        if not hourly or not hourly.get("time"):
            return []
        df_14 = pd.DataFrame(hourly)
        df_14["time"] = pd.to_datetime(df_14["time"])
    except Exception:
        return []

    ml_14 = predict_location_hourly(
        df_14,
        location_key,
        exact_point_mode=exact_point_mode,
        point_lat=lat,
        point_lon=lon,
        point_topo=point_topo,
    )
    df_14["date"] = df_14["time"].dt.date
    atm = ml_14["atm"]

    unique_dates = sorted(df_14["date"].unique())
    if len(unique_dates) <= 7:
        return []

    gunler_tr = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    out_days: list[dict[str, Any]] = []

    for d_obj in unique_dates[7:14]:
        mask = (df_14["date"] == d_obj).to_numpy()
        if not np.any(mask):
            continue

        t_ml = ml_14["temp_c"][mask]
        ec_d = atm["ec_t"][mask]
        gf_d = atm["gfs_t"][mask]
        ic_d = atm["icon_t"][mask]
        t850_d = atm["t850"][mask]

        # 3 küresel model arasındaki günlük yayılım -> belirsizlik bandı ve güven skoru
        spread_hourly = np.ptp(np.vstack([ec_d, gf_d, ic_d]), axis=0)
        mean_spread = float(np.mean(spread_hourly))
        half_band = max(1.2, round(mean_spread * 0.55, 1))

        t_max_center = float(np.max(t_ml))
        t_min_center = float(np.min(t_ml))

        p_ec = float(np.sum(atm["ec_p"][mask]))
        p_gf = float(np.sum(atm["gfs_p"][mask]))
        p_ic = float(np.sum(atm["icon_p"][mask]))
        wet_votes = sum(1 for pv in (p_ec, p_gf, p_ic) if pv >= 0.8)
        precip_prob = int(round(min(92.0, wet_votes * 26.0 + min(20.0, (p_ec + p_gf + p_ic) * 1.5))))

        frost_hours = int(np.sum(t_ml <= 0.5))
        frost_prob = int(round(min(95.0, max(float(np.max(ml_14["event_probabilities"]["frost"][mask])), frost_hours * 8.0))))
        snow_prob = int(round(float(np.max(ml_14["event_probabilities"]["snow"][mask])))) if precip_prob >= 20 else 0
        storm_prob = int(round(float(np.max(ml_14["event_probabilities"]["storm"][mask]))))

        consensus_pct = int(round(np.clip(100.0 - mean_spread * 11.5, 22.0, 88.0)))

        if snow_prob >= 45 and precip_prob >= 35:
            regime_title = "❄️ Soğuk & Kar Yağışlı Rejim"
            regime_color = "#38bdf8"
        elif precip_prob >= 45:
            regime_title = "🌧️ Cephesel Yağışlı Rejim"
            regime_color = "#0288d1"
        elif frost_prob >= 55:
            regime_title = "🧊 Yüksek Basınç & Gece Ayazı"
            regime_color = "#60a5fa"
        elif storm_prob >= 50:
            regime_title = "💨 Kuvvetli Rüzgâr / Geçiş Rejimi"
            regime_color = "#f59e0b"
        else:
            regime_title = "🌤️ Kararlı / Mevsimsel Rejim"
            regime_color = "#22c55e"

        out_days.append({
            "date": d_obj,
            "date_str": d_obj.strftime("%d.%m.%Y"),
            "weekday": gunler_tr[d_obj.weekday()],
            "regime_title": regime_title,
            "regime_color": regime_color,
            "t_max_band": f"{t_max_center - half_band:.0f}° .. {t_max_center + half_band:.0f}°",
            "t_min_band": f"{t_min_center - half_band:.0f}° .. {t_min_center + half_band:.0f}°",
            "t850_mean": round(float(np.mean(t850_d)), 1),
            "precip_prob_pct": precip_prob,
            "snow_prob_pct": snow_prob,
            "frost_prob_pct": frost_prob,
            "storm_prob_pct": storm_prob,
            "consensus_pct": consensus_pct,
            "model_spread_c": round(mean_spread, 1),
        })

    return out_days
