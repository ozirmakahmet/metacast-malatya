"""Malatya Havzası mikro-topoğrafya ve arazi geometrisi çıkarım modülü.

Tasarım ilkeleri:
1. İlçe / İstasyon listesinden yapılan genel seçimlerde (`exact_point_mode=False`)
   noktasal vadi/tepe uyarısı veya mikro-ofset uygulanmaz; ilçenin kendi genel
   modeli çalışır.
2. 'Konumumu Kullan' (GPS) veya Rota Asistanı ara noktalarında (`exact_point_mode=True`)
   3x3 yükseklik matrisinden gerçek rakım, TPI (Topographic Position Index),
   eğim (derece), bakı (kuzey/güney güneşlenme indeksi), yerel engebelilik (relief)
   ve Karakaya Barajı mesafesi hesaplanır.
3. Hiçbir sabit/uydurma sıcaklık veya rüzgâr katsayısı içermez; çıkardığı saf
   fiziksel arazi vektörünü Mekânsal-Topoğrafik ML motoruna (`ml_engine.py`) sunar.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import requests

try:
    from src.locations import haversine_km
except ImportError:
    from locations import haversine_km

ELEVATION_CACHE_PATH = os.path.join("data", "elevation_grid_cache.json")

# Karakaya Baraj Gölü ana eksen referans noktaları (Malatya doğu sınırı su kütlesi)
KARAKAYA_AXIS_POINTS: tuple[tuple[float, float], ...] = (
    (38.680, 38.480),
    (38.550, 38.550),
    (38.450, 38.650),
    (38.415, 38.770),
    (38.350, 38.920),
    (38.280, 39.040),
)


def distance_to_karakaya_km(lat: float, lon: float) -> float:
    """Noktanın Karakaya Baraj Gölü eksenine en kısa kuş uçuşu mesafesini (km) hesaplar."""
    return round(min(haversine_km(lat, lon, p_lat, p_lon) for p_lat, p_lon in KARAKAYA_AXIS_POINTS), 2)


def _load_elevation_cache() -> dict[str, list[float]]:
    if not os.path.exists(ELEVATION_CACHE_PATH):
        return {}
    try:
        with open(ELEVATION_CACHE_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_elevation_cache(cache: dict[str, list[float]]) -> None:
    try:
        os.makedirs(os.path.dirname(ELEVATION_CACHE_PATH) or ".", exist_ok=True)
        # Önbellek boyutunu sınırlı tut (en son 1500 nokta)
        if len(cache) > 1500:
            keys = list(cache.keys())[-1500:]
            cache = {k: cache[k] for k in keys}
        with open(ELEVATION_CACHE_PATH, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, ensure_ascii=False)
    except Exception:
        pass


def fetch_3x3_elevation_grid(lat: float, lon: float, d_lat: float = 0.011, d_lon: float = 0.014) -> list[float] | None:
    """Merkez ve çevresindeki 8 yön noktasının (~1.2 km yarıçap) rakımlarını döndürür.

    Sıralama:
      0: Merkez (C)
      1: Kuzey (N), 2: Kuzeydoğu (NE), 3: Doğu (E), 4: Güneydoğu (SE),
      5: Güney (S), 6: Güneybatı (SW), 7: Batı (W), 8: Kuzeybatı (NW)
    """
    cache_key = f"{lat:.4f},{lon:.4f}"
    cache = _load_elevation_cache()
    cached = cache.get(cache_key)
    if isinstance(cached, list) and len(cached) == 9:
        return [float(x) for x in cached]

    lats = [
        lat,
        lat + d_lat,
        lat + d_lat,
        lat,
        lat - d_lat,
        lat - d_lat,
        lat - d_lat,
        lat,
        lat + d_lat,
    ]
    lons = [
        lon,
        lon,
        lon + d_lon,
        lon + d_lon,
        lon + d_lon,
        lon,
        lon - d_lon,
        lon - d_lon,
        lon - d_lon,
    ]

    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={
                "latitude": ",".join(f"{x:.5f}" for x in lats),
                "longitude": ",".join(f"{x:.5f}" for x in lons),
            },
            timeout=8,
        )
        if resp.status_code == 200:
            elevs = resp.json().get("elevation", [])
            if isinstance(elevs, list) and len(elevs) == 9:
                parsed = [float(e) for e in elevs if e is not None and math.isfinite(float(e))]
                if len(parsed) == 9:
                    cache[cache_key] = [round(v, 1) for v in parsed]
                    _save_elevation_cache(cache)
                    return parsed
    except Exception:
        pass
    return None


def extract_topographic_profile(
    lat: float,
    lon: float,
    *,
    exact_point_mode: bool = True,
    d_lat: float = 0.011,
    d_lon: float = 0.014,
) -> dict[str, Any]:
    """Verilen koordinatın tam fiziksel arazi profilini hesaplar.

    Döndürülen metrikler:
    - elev: Merkez rakımı (m)
    - tpi: Topographic Position Index (m, merkez - çevre ortalaması)
    - relief_m: 3x3 penceredeki maksimum - minimum yükseklik farkı (m)
    - slope_deg: Arazi eğimi (derece)
    - aspect_deg: Bakı açısı (0=Kuzey, 90=Doğu, 180=Güney, 270=Batı yamacı)
    - southness: Güneşlenme yönelim indeksi (-1 kuzey dik yamaç .. +1 güney dik yamaç)
    - karakaya_dist_km: Karakaya Baraj Gölü'ne mesafe (km)
    - terrain_type, terrain_label, aspect_label, transparency_note
    """
    grid = fetch_3x3_elevation_grid(lat, lon, d_lat=d_lat, d_lon=d_lon)
    karakaya_km = distance_to_karakaya_km(lat, lon)

    if grid is None:
        return {
            "elev": None,
            "tpi": None,
            "relief_m": None,
            "slope_deg": None,
            "aspect_deg": None,
            "southness": 0.0,
            "karakaya_dist_km": karakaya_km,
            "terrain_type": "unknown",
            "terrain_label": "Topoğrafya verisi alınamadı",
            "aspect_label": "Belirsiz",
            "elevation_status": "unavailable",
            "exact_point_mode": exact_point_mode,
            "transparency_note": None,
        }

    z_c, z_n, z_ne, z_e, z_se, z_s, z_sw, z_w, z_nw = grid
    center_elev = int(round(z_c))
    surrounding_mean = sum(grid[1:]) / 8.0
    tpi_val = round(z_c - surrounding_mean, 1)
    relief_val = round(max(grid) - min(grid), 1)

    # Horn (1981) 3x3 sonlu farklar eğim ve bakı hesabı
    dy_m = d_lat * 111_320.0
    dx_m = d_lon * 111_320.0 * max(0.2, math.cos(math.radians(lat)))

    dz_dx = ((z_ne + 2.0 * z_e + z_se) - (z_nw + 2.0 * z_w + z_sw)) / (8.0 * dx_m)
    dz_dy = ((z_nw + 2.0 * z_n + z_ne) - (z_sw + 2.0 * z_s + z_se)) / (8.0 * dy_m)

    slope_rad = math.atan(math.hypot(dz_dx, dz_dy))
    slope_deg = round(math.degrees(slope_rad), 1)

    if slope_deg < 1.2:
        aspect_deg = None
        aspect_label = "Düz / Yönelimsiz"
        southness = 0.0
    else:
        # Yükselti azalış yönü = yamacın baktığı yön (0° Kuzey, 90° Doğu, 180° Güney, 270° Batı)
        down_dx = -dz_dx
        down_dy = -dz_dy
        aspect_raw = (math.degrees(math.atan2(down_dx, down_dy)) + 360.0) % 360.0
        aspect_deg = round(aspect_raw, 0)
        dirs = ["Kuzey Bakılı", "Kuzeydoğu Bakılı", "Doğu Bakılı", "Güneydoğu Bakılı",
                "Güney Bakılı", "Güneybatı Bakılı", "Batı Bakılı", "Kuzeybatı Bakılı"]
        aspect_label = dirs[int((aspect_raw + 22.5) % 360 // 45)]
        # Güneye bakan eğimli yamaçlar pozitif (+), kuzeye bakan gölgeli yamaçlar negatif (-)
        southness = round(-math.cos(math.radians(aspect_raw)) * math.sin(slope_rad), 4)

    if tpi_val <= -40.0:
        terrain_type = "vadi_tabani"
        terrain_label = f"🏞️ Derin Vadi Tabanı (çevresine göre {abs(tpi_val):.0f} m alçakta, eğim {slope_deg:.1f}°)"
    elif tpi_val <= -15.0:
        terrain_type = "cukur"
        terrain_label = f"🕳️ Çukur / Ova Tabanı (çevresine göre {abs(tpi_val):.0f} m alçakta)"
    elif tpi_val < 15.0:
        if slope_deg >= 6.0:
            terrain_type = "yamac"
            terrain_label = f"⛰️ Dağ Yamacı ({aspect_label}, eğim {slope_deg:.1f}°)"
        elif center_elev >= 1350:
            terrain_type = "yuksek_plato"
            terrain_label = f"🏔️ Yüksek Yayla / Plato ({center_elev} m)"
        else:
            terrain_type = "duzluk"
            terrain_label = f"➖ Ova / Düzlük ({center_elev} m)"
    elif tpi_val < 40.0:
        terrain_type = "yamac_sirt"
        terrain_label = f"⛰️ Sırt / Yüksek Yamaç (çevresine göre +{tpi_val:.0f} m, {aspect_label})"
    else:
        terrain_type = "tepe_zirve"
        terrain_label = f"🏔️ Dağ Sırtı / Tepe (çevresine göre +{tpi_val:.0f} m yüksekte)"

    transparency_note = None
    if exact_point_mode and terrain_type in ("vadi_tabani", "cukur", "yamac_sirt", "tepe_zirve", "yamac"):
        transparency_note = (
            f"🛰️ **GPS Noktasal Mikro-Topoğrafya Aktif:** `{terrain_label}` • "
            f"Engebelilik: `{relief_val:.0f} m` • Karakaya Barajı mesafesi: `{karakaya_km:.1f} km`."
        )

    return {
        "elev": center_elev,
        "tpi": tpi_val,
        "relief_m": relief_val,
        "slope_deg": slope_deg,
        "aspect_deg": aspect_deg,
        "southness": southness,
        "karakaya_dist_km": karakaya_km,
        "terrain_type": terrain_type,
        "terrain_label": terrain_label,
        "aspect_label": aspect_label,
        "elevation_status": "ok",
        "exact_point_mode": exact_point_mode,
        "transparency_note": transparency_note,
    }
