"""Read-only batch geography audit for the 24 Malatya MGM feed stations.

Uses source-separated candidate coordinates already recorded in
``data/mgm_malatya_station_geography_audit.json`` and samples Copernicus DEM
GLO-30 public Cloud-Optimized GeoTIFF tiles from AWS Open Data.

Important interpretation:
- Copernicus GLO-30 is a Digital Surface Model (DSM), not a bare-earth DTM.
- It can include buildings, infrastructure and vegetation.
- Copernicus heights are metres with EGM2008 vertical datum.
- A DEM sample at an MGM web-map marker is NOT proof of the exact sensor-mast
  elevation. All coordinate sources are sampled separately; none is selected
  as the official station location by this script.
- This script does not access or modify SQLite, application files or catalogs.

References:
- AWS Open Data Registry: https://registry.opendata.aws/copernicus-dem/
- Product readme: https://copernicus-dem-30m.s3.amazonaws.com/readme.html
- Copernicus DEM product description: https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "data" / "mgm_malatya_station_geography_audit.json"
DEM_BUCKETS = {
    30: "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com",
    90: "https://copernicus-dem-90m.s3.eu-central-1.amazonaws.com",
}
DEM_SEMANTICS = "DSM (digital surface model; may include buildings/vegetation), not bare-earth DTM"
VERTICAL_DATUM = "EGM2008 (orthometric height), metres"


@dataclass(frozen=True)
class CoordinateCandidate:
    station_id: str
    station_name: str
    district: str
    source_kind: str
    source_name: str
    source_url: str
    latitude: float
    longitude: float
    coordinate_note: str
    published_elevation_m: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only Copernicus GLO-30 station-coordinate audit")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG,
                        help="Station geography audit JSON (default: data/mgm_malatya_station_geography_audit.json)")
    parser.add_argument("--buffer-pixels", type=int, default=1,
                        help="Radius in pixels for neighborhood statistics; 1 means 3x3 (default: 1)")
    parser.add_argument("--max-points", type=int, default=0,
                        help="Optional limit for debugging; 0 means all available coordinate candidates")
    return parser.parse_args()


def load_catalog(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Station geography JSON not found: {path}\n"
            "Upload data/mgm_malatya_station_geography_audit.json to the repository first."
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("stations"), list):
        raise ValueError("Invalid catalogue: expected an object containing a 'stations' list.")
    return payload


def valid_coordinate(latitude: Any, longitude: Any) -> bool:
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False
    return math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180


def add_candidate(
    candidates: list[CoordinateCandidate],
    station: dict[str, Any],
    source_kind: str,
    source_name: str,
    source_url: str,
    latitude: Any,
    longitude: Any,
    coordinate_note: str,
    published_elevation_m: Any = None,
) -> None:
    if not valid_coordinate(latitude, longitude):
        return
    try:
        elevation = float(published_elevation_m) if published_elevation_m is not None else None
        if elevation is not None and not math.isfinite(elevation):
            elevation = None
    except (TypeError, ValueError):
        elevation = None

    candidates.append(CoordinateCandidate(
        station_id=str(station.get("feed_staind", "")).strip(),
        station_name=str(station.get("feed_station_name", "Unknown station")),
        district=str(station.get("feed_district_raw", "")),
        source_kind=source_kind,
        source_name=source_name,
        source_url=source_url,
        latitude=float(latitude),
        longitude=float(longitude),
        coordinate_note=coordinate_note,
        published_elevation_m=elevation,
    ))


def extract_candidates(payload: dict[str, Any]) -> list[CoordinateCandidate]:
    candidates: list[CoordinateCandidate] = []
    for station in payload["stations"]:
        if not isinstance(station, dict):
            continue
        map_marker = station.get("mgm_network_map_marker")
        if isinstance(map_marker, dict):
            add_candidate(
                candidates, station, "mgm_map_marker",
                "MGM Meteoroloji 13. Bölge Müdürlüğü istasyon ağı harita işareti",
                str(map_marker.get("source_url") or ""),
                map_marker.get("latitude"), map_marker.get("longitude"),
                str(map_marker.get("position_semantics") or "MGM web-map marker; exact sensor position not confirmed."),
            )

        academic = station.get("historical_academic_station_reference")
        if isinstance(academic, dict):
            add_candidate(
                candidates, station, "historical_academic_reference",
                str(academic.get("source_title") or "Historical academic source"),
                str(academic.get("source_url") or ""),
                academic.get("latitude"), academic.get("longitude"),
                "Historical academic station coordinate; not a current surveyed sensor-position certificate.",
                academic.get("elevation_m"),
            )

        airport = station.get("airport_reference_data")
        if isinstance(airport, dict):
            add_candidate(
                candidates, station, "airport_reference_point",
                str(airport.get("source_title") or "Airport reference point"),
                str(airport.get("source_url") or ""),
                airport.get("airport_reference_point_latitude"),
                airport.get("airport_reference_point_longitude"),
                "Airport reference point only; NOT the MGM meteorological sensor coordinate.",
                airport.get("airport_elevation_m"),
            )
    return candidates


def tile_component(value: float, axis: str) -> str:
    """Return the Copernicus 1-degree tile component containing a coordinate."""
    if axis == "lat":
        degree = math.floor(value)
        hemisphere = "N" if degree >= 0 else "S"
        return f"{hemisphere}{abs(degree):02d}_00"
    degree = math.floor(value)
    hemisphere = "E" if degree >= 0 else "W"
    return f"{hemisphere}{abs(degree):03d}_00"


def dem_tile_url(latitude: float, longitude: float, resolution_m: int = 30) -> str:
    """Build the documented public S3 COG URL for GLO-30 or GLO-90."""
    if resolution_m not in DEM_BUCKETS:
        raise ValueError("Only Copernicus GLO-30 and GLO-90 are supported.")
    northing = tile_component(latitude, "lat")
    easting = tile_component(longitude, "lon")
    resolution_code = 10 if resolution_m == 30 else 30  # product naming uses arc-seconds
    tile_name = f"Copernicus_DSM_COG_{resolution_code}_{northing}_{easting}_DEM"
    return f"{DEM_BUCKETS[resolution_m]}/{tile_name}/{tile_name}.tif"


def read_dem_sample(url: str, latitude: float, longitude: float, buffer_pixels: int) -> dict[str, Any]:
    try:
        import numpy as np
        import rasterio
        from rasterio.windows import Window
    except ImportError as error:
        raise RuntimeError("Missing rasterio/numpy. Install requirements: pip install rasterio numpy") from error

    # Rasterio/GDAL uses HTTP range requests to read only the relevant COG blocks.
    env_options = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_TIMEOUT": "60",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
        "GDAL_CACHEMAX": 64,
    }
    with rasterio.Env(**env_options):
        with rasterio.open(url) as dataset:
            row, col = dataset.index(longitude, latitude)
            if row < 0 or col < 0 or row >= dataset.height or col >= dataset.width:
                raise ValueError("Coordinate falls outside the selected 1-degree DEM tile.")

            center_window = Window(col, row, 1, 1)
            center = dataset.read(1, window=center_window, masked=True).astype("float64")
            center_value = None if np.ma.is_masked(center[0, 0]) else float(center[0, 0])

            radius = max(0, min(int(buffer_pixels), 5))
            left = max(0, col - radius)
            top = max(0, row - radius)
            right = min(dataset.width, col + radius + 1)
            bottom = min(dataset.height, row + radius + 1)
            window = Window(left, top, right - left, bottom - top)
            values = dataset.read(1, window=window, masked=True).astype("float64")
            valid = np.asarray(values.compressed(), dtype="float64")
            valid = valid[np.isfinite(valid)]
            if dataset.nodata is not None:
                valid = valid[valid != float(dataset.nodata)]

            transform = dataset.transform
            pixel_width_m_approx = abs(transform.a) * 111_320.0 * math.cos(math.radians(latitude))
            pixel_height_m_approx = abs(transform.e) * 111_320.0
            result: dict[str, Any] = {
                "dem_product": "Copernicus DEM GLO-30 Public" if abs(transform.a) < (2 / 3600) else "Copernicus DEM GLO-90",
                "dem_resolution_label": "approximately 30 m" if abs(transform.a) < (2 / 3600) else "approximately 90 m",
                "dem_semantics": DEM_SEMANTICS,
                "vertical_datum": VERTICAL_DATUM,
                "crs": str(dataset.crs),
                "raster_resolution_degrees": [abs(transform.a), abs(transform.e)],
                "pixel_width_m_approx": round(pixel_width_m_approx, 2),
                "pixel_height_m_approx": round(pixel_height_m_approx, 2),
                "center_nearest_pixel_m": round(center_value, 2) if center_value is not None else None,
                "neighborhood_radius_pixels": radius,
                "neighborhood_valid_pixel_count": int(valid.size),
                "neighborhood_min_m": round(float(np.min(valid)), 2) if valid.size else None,
                "neighborhood_median_m": round(float(np.median(valid)), 2) if valid.size else None,
                "neighborhood_max_m": round(float(np.max(valid)), 2) if valid.size else None,
                "neighborhood_std_m": round(float(np.std(valid, ddof=0)), 2) if valid.size else None,
                "nodata_value": dataset.nodata,
            }
            return result


def read_best_dem_sample(latitude: float, longitude: float, buffer_pixels: int) -> dict[str, Any]:
    """Try public GLO-30 first; fall back to globally available GLO-90."""
    errors: list[str] = []
    for resolution_m in (30, 90):
        url = dem_tile_url(latitude, longitude, resolution_m)
        try:
            result = read_dem_sample(url, latitude, longitude, buffer_pixels)
            result["source_url"] = url
            result["requested_resolution_order"] = [30, 90]
            result["fallback_used"] = resolution_m == 90
            if errors:
                result["higher_resolution_attempt_note"] = errors[0]
            return result
        except Exception as error:
            errors.append(f"GLO-{resolution_m}: {type(error).__name__}: {error}")
    raise RuntimeError("; ".join(errors))


def main() -> int:
    args = parse_args()
    print("MGM MALATYA İSTASYON COĞRAFYA / COPERNICUS DEM TOPLU DENETİMİ")
    print("Salt okunur: SQLite, uygulama kodları ve katalog dosyaları değiştirilmez.")
    print("Koordinat kaynakları ayrı ayrı örneklenir; otomatik olarak tek konum seçilmez.")
    print(f"Katalog: {args.catalog}")
    print("Yükselti kaynağı: Copernicus DEM GLO-30 Public; tile erişilemezse GLO-90 yedeği")
    print(f"Yüzey türü: {DEM_SEMANTICS}")
    print(f"Düşey datum: {VERTICAL_DATUM}\n")

    try:
        payload = load_catalog(args.catalog)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"HATA: {error}")
        return 2

    stations = payload["stations"]
    candidates = extract_candidates(payload)
    if args.max_points > 0:
        candidates = candidates[:args.max_points]

    print(f"Katalogdaki MGM akış istasyonu: {len(stations)}")
    print(f"Koordinat kaynağı olarak tanımlanan nokta: {len(candidates)}")
    unique_coords = {(round(c.latitude, 6), round(c.longitude, 6)) for c in candidates}
    print(f"Örneklenmesi gereken benzersiz koordinat: {len(unique_coords)}")
    print("\nNOT: DSM yüksekliği, sensörün resmî rakımı veya çıplak zemin DTM rakımı değildir.\n")

    cache: dict[tuple[float, float], dict[str, Any]] = {}
    failures: dict[tuple[float, float], str] = {}

    for candidate in candidates:
        key = (round(candidate.latitude, 6), round(candidate.longitude, 6))
        if key not in cache and key not in failures:
            try:
                cache[key] = read_best_dem_sample(candidate.latitude, candidate.longitude, args.buffer_pixels)
            except Exception as error:  # Keep the audit running if public tiles are unavailable.
                failures[key] = f"{type(error).__name__}: {error}"

    success_count = 0
    for index, candidate in enumerate(candidates, start=1):
        key = (round(candidate.latitude, 6), round(candidate.longitude, 6))
        tile_url_30 = dem_tile_url(candidate.latitude, candidate.longitude, 30)
        tile_url_90 = dem_tile_url(candidate.latitude, candidate.longitude, 90)
        print(f"[{index}] {candidate.station_id} — {candidate.station_name}")
        print(f"  İlçe ham: {candidate.district or '(yok)'}")
        print(f"  Koordinat kaynağı türü: {candidate.source_kind}")
        print(f"  Kaynak: {candidate.source_name}")
        print(f"  Kaynak URL: {candidate.source_url or '(bildirilmedi)'}")
        print(f"  Koordinat: {candidate.latitude:.6f}, {candidate.longitude:.6f}")
        print(f"  Konum notu: {candidate.coordinate_note}")
        if candidate.published_elevation_m is not None:
            print(f"  Kaynakta yayımlanan rakım: {candidate.published_elevation_m:.2f} m (ayrı kaynak değeri)")
        print(f"  Copernicus GLO-30 COG: {tile_url_30}")
        print(f"  Copernicus GLO-90 fallback COG: {tile_url_90}")

        if key in failures:
            print(f"  DEM örnekleme: BAŞARISIZ — {failures[key]}")
        else:
            sample = cache[key]
            success_count += 1
            print(f"  Kullanılan DEM ürünü: {sample['dem_product']} ({sample['dem_resolution_label']})")
            print(f"  Kullanılan COG adresi: {sample['source_url']}")
            if sample.get("fallback_used"):
                print(f"  GLO-30 notu: {sample.get('higher_resolution_attempt_note', 'Tile erişilemedi; GLO-90 kullanıldı.')}")
            print(f"  Merkez piksel yüzey yüksekliği: {sample['center_nearest_pixel_m']} m")
            print(
                "  3x3 komşuluk özeti: "
                f"geçerli={sample['neighborhood_valid_pixel_count']}, "
                f"min={sample['neighborhood_min_m']} m, "
                f"medyan={sample['neighborhood_median_m']} m, "
                f"maks={sample['neighborhood_max_m']} m, "
                f"std={sample['neighborhood_std_m']} m"
            )
            print(
                "  Yaklaşık piksel boyutu: "
                f"doğu-batı={sample['pixel_width_m_approx']} m, "
                f"kuzey-güney={sample['pixel_height_m_approx']} m"
            )
            if candidate.published_elevation_m is not None and sample["neighborhood_median_m"] is not None:
                delta = sample["neighborhood_median_m"] - candidate.published_elevation_m
                print(f"  DSM komşuluk medyanı - yayımlanmış rakım: {delta:+.2f} m (doğrudan doğruluk farkı değildir)")
        print()

    located_station_ids = {candidate.station_id for candidate in candidates}
    no_coordinate = [
        station for station in stations
        if str(station.get("feed_staind", "")).strip() not in located_station_ids
    ]

    print("TOPLU DENETİM ÖZETİ")
    print(f"  Örneklenen koordinat kaynağı: {success_count}/{len(candidates)}")
    print(f"  DEM erişim/örnekleme hatası olan kaynak: {len(failures)}")
    print(f"  Hiç koordinat kaynağı bulunmayan MGM istasyonu: {len(no_coordinate)}")
    if no_coordinate:
        for station in no_coordinate:
            print(f"    - {station.get('feed_staind')} / {station.get('feed_station_name')}")
    print("\nYORUM SINIRLARI")
    print("  1) Copernicus GLO-30 bir DSM'dir; bina ve bitki örtüsünü içerebilir.")
    print("  2) MGM web harita işareti, sensör direğinin kesin koordinatı sayılmaz.")
    print("  3) Tarihsel akademik koordinat, güncel sensör konumu garantisi vermez.")
    print("  4) Havalimanı referans noktası, MGM sensör konumundan ayrı tutulur.")
    print("  5) GLO-30 Public bazı ülkelerde tile kapsamı bakımından sınırlıdır; bulunamazsa GLO-90 denenir.")
    print("  6) Bu rapor rakım/konum keşfidir; istasyon rakımı sertifikası veya topoğrafik özellik onayı değildir.")
    print("SONUÇ: Coğrafi kaynaklar ve DEM yüzey örnekleri salt okunur biçimde raporlandı.")
    return 0 if success_count > 0 or not candidates else 1


if __name__ == "__main__":
    raise SystemExit(main())
