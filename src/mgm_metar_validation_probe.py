"""Read-only diagnostic comparing the MGM LTAT feed record with LTAT METAR.

This is an exploratory cross-check, NOT an operational verification score.
It does not write to SQLite, alter the archive, or feed values to machine learning.

MGM values are retrieved from mgm_station_registry.latest_fields_json and remain
raw strings. The script tests two timestamp interpretations (UTC and Europe/Istanbul)
because the XML timestamp semantics have not yet been confirmed by MGM.
Only when one timestamp hypothesis is within the configurable time window does it
show side-by-side numeric differences; those differences remain exploratory because
sensor exposure, reporting intervals, and averaging periods may differ.

AviationWeather.gov official references:
- API overview: https://aviationweather.gov/data/api/
- METAR product details: https://aviationweather.gov/help/data/
  The product documentation describes temperature/dew point in Celsius and wind
  direction/speed coding, including KT units where the report's wind group ends in KT.

MGM feed:
- https://www.mgm.gov.tr/FTPDATA/analiz/SonDurumlarTumu.xml
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

MGM_FEED_URL = "https://www.mgm.gov.tr/FTPDATA/analiz/SonDurumlarTumu.xml"
METAR_API_URL = "https://aviationweather.gov/api/data/metar"
METAR_ICAO = "LTAT"
REQUEST_TIMEOUT = (10, 25)
USER_AGENT = "MetaCast-Malatya-read-only-validation/1.0 (contact: project-maintainer)"
DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "metacast_logs.db"
TIME_MATCH_WINDOW_MINUTES = 15.0  # diagnostic threshold only; not a WMO rule
KNOT_TO_MPS = 0.514444


def parse_number(raw: Any) -> float | None:
    """Parse a numeric XML string for display only; preserve raw value elsewhere."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text in {"", "-99", "-99,0", "-99.0", "-999", "-999,0", "-999.0"}:
        return None
    text = text.replace(",", ".")
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def normalize_province(raw: str | None) -> str:
    return (raw or "").strip().casefold().replace("ı", "i")


def read_latest_mgm_ltat(db_path: Path) -> dict[str, Any]:
    """Read the latest archived LTAT row using SQLite read-only mode."""
    if not db_path.exists():
        raise FileNotFoundError(f"MGM archive database not found: {db_path}")

    # mode=ro prevents this diagnostic from creating or modifying database content.
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='mgm_station_registry'"
        ).fetchone()
        if table is None:
            raise RuntimeError("mgm_station_registry table is missing; run the MGM collector first.")

        row = connection.execute(
            """
            SELECT station_key, feed_staind, province_raw, district_raw,
                   station_name_raw, last_seen_utc, latest_tarih_raw,
                   latest_rasat_t_raw, latest_fields_json
            FROM mgm_station_registry
            WHERE UPPER(COALESCE(feed_staind, '')) = ?
               OR UPPER(station_key) = ?
            ORDER BY last_seen_utc DESC
            LIMIT 1
            """,
            (METAR_ICAO, METAR_ICAO),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"No MGM archive row found for exact feed station ID {METAR_ICAO}.")
        if normalize_province(row["province_raw"]) != "malatya":
            raise RuntimeError(
                f"Station {METAR_ICAO} was found, but province is {row['province_raw']!r}, not MALATYA."
            )

        try:
            fields = json.loads(row["latest_fields_json"])
        except (TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not decode latest MGM fields JSON: {error}") from error
        if not isinstance(fields, dict):
            raise RuntimeError("latest_fields_json is not a JSON object.")

        return {
            "station_key": row["station_key"],
            "feed_staind": row["feed_staind"],
            "province_raw": row["province_raw"],
            "district_raw": row["district_raw"],
            "station_name_raw": row["station_name_raw"],
            "last_seen_utc": row["last_seen_utc"],
            "latest_tarih_raw": row["latest_tarih_raw"],
            "latest_rasat_t_raw": row["latest_rasat_t_raw"],
            "fields": fields,
        }
    finally:
        connection.close()


def fetch_metar_history() -> list[dict[str, Any]]:
    """Fetch a small LTAT-only METAR history window from AviationWeather.gov."""
    response = requests.get(
        METAR_API_URL,
        params={"ids": METAR_ICAO, "hours": 6, "format": "json"},
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=REQUEST_TIMEOUT,
    )
    if response.status_code == 204:
        return []
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("AviationWeather METAR API did not return a JSON list.")

    reports: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        if str(item.get("icaoId", "")).strip().upper() != METAR_ICAO:
            continue
        try:
            obs_epoch = int(item["obsTime"])
        except (KeyError, TypeError, ValueError):
            continue
        report = dict(item)
        report["_obs_datetime_utc"] = datetime.fromtimestamp(obs_epoch, tz=timezone.utc)
        reports.append(report)
    reports.sort(key=lambda item: item["_obs_datetime_utc"], reverse=True)
    return reports


def parse_mgm_timestamp_candidate(raw: Any) -> datetime | None:
    """Parse YYMMDDHHmm as a naive wall-clock candidate; timezone is not assumed."""
    text = str(raw or "").strip()
    if not re.fullmatch(r"\d{10}", text):
        return None
    try:
        return datetime.strptime(text, "%y%m%d%H%M")
    except ValueError:
        return None


def timestamp_hypotheses(raw: Any, metar_time_utc: datetime) -> list[dict[str, Any]]:
    """Compare a raw MGM time under UTC and Türkiye-local hypotheses, not conclusions."""
    candidate = parse_mgm_timestamp_candidate(raw)
    if candidate is None:
        return []

    utc_candidate = candidate.replace(tzinfo=timezone.utc)
    tr_candidate = candidate.replace(tzinfo=ZoneInfo("Europe/Istanbul")).astimezone(timezone.utc)
    rows = []
    for label, converted in (("UTC varsayımı", utc_candidate), ("Türkiye saati varsayımı", tr_candidate)):
        gap = abs((converted - metar_time_utc).total_seconds()) / 60.0
        rows.append({"hypothesis": label, "candidate_utc": converted, "gap_minutes": gap})
    return rows


def circular_direction_difference(a: float, b: float) -> float:
    """Smallest absolute angular separation in degrees (0..180)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def parse_raw_wind_group(raw_ob: str) -> dict[str, Any] | None:
    """Find a METAR wind group and retain its explicit unit token."""
    match = re.search(
        r"(?:^|\s)(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?(KT|MPS|KMH)(?:\s|$)",
        raw_ob.upper(),
    )
    if not match:
        return None
    return {
        "direction_code": match.group(1),
        "speed_code": int(match.group(2)),
        "gust_code": int(match.group(3)) if match.group(3) else None,
        "unit": match.group(4),
        "is_calm_group": match.group(1) == "000" and int(match.group(2)) == 0,
    }


def print_value(label: str, value: Any) -> None:
    print(f"  {label}: {value if value is not None else 'yok / raporlanmamış'}")


def report_comparison(mgm: dict[str, Any], metar: dict[str, Any], matched_time: dict[str, Any]) -> None:
    fields = mgm["fields"]
    print("\nZAMANA YAKIN GÖZLEMLER İÇİN KEŞİFSEL ALAN KARŞILAŞTIRMASI")
    print("UYARI: Bu bir doğrulama puanı değildir; sensör/ortalama periyotları farklı olabilir.")
    print(
        f"Eşleşme adayı: {matched_time['field']} / {matched_time['hypothesis']} / "
        f"zaman farkı={matched_time['gap_minutes']:.1f} dakika"
    )

    mgm_temp = parse_number(fields.get("tmp"))
    metar_temp = parse_number(metar.get("temp"))
    print("\nSıcaklık (METAR temp birimi: °C):")
    print_value("MGM tmp ham", fields.get("tmp"))
    print_value("METAR temp", metar.get("temp"))
    if mgm_temp is not None and metar_temp is not None:
        print(f"  Aday fark (MGM - METAR): {mgm_temp - metar_temp:+.2f} °C")
    else:
        print("  Sayısal fark hesaplanmadı (eksik/geçersiz alan).")

    mgm_dew = parse_number(fields.get("dew"))
    metar_dew = parse_number(metar.get("dewp"))
    print("\nÇiğ noktası (METAR dewp birimi: °C):")
    print_value("MGM dew ham", fields.get("dew"))
    print_value("METAR dewp", metar.get("dewp"))
    if mgm_dew is not None and metar_dew is not None:
        print(f"  Aday fark (MGM - METAR): {mgm_dew - metar_dew:+.2f} °C")
    else:
        print("  Sayısal fark hesaplanmadı (eksik/geçersiz alan).")

    mgm_ws = parse_number(fields.get("ws"))
    metar_ws_value = parse_number(metar.get("wspd"))
    print("\nRüzgâr hızı – birim hipotezleri:")
    print_value("MGM ws ham", fields.get("ws"))
    print_value("METAR wspd (API alanı; birim ham rapor grubuyla kontrol edilmeli)", metar.get("wspd"))
    wind_group = parse_raw_wind_group(str(metar.get("rawOb") or ""))
    print_value("METAR rawOb içindeki rüzgâr grubu/birim", wind_group)
    if mgm_ws is not None and metar_ws_value is not None and wind_group:
        unit = wind_group["unit"]
        if unit == "KT":
            metar_ws_mps = metar_ws_value * KNOT_TO_MPS
            print(f"  METAR rawOb birimi KT; METAR hız m/s dönüşümü: {metar_ws_mps:.3f}")
            print(f"  MGM ws m/s hipotezi farkı: {mgm_ws - metar_ws_mps:+.3f} m/s")
            print(f"  MGM ws knot hipotezi farkı: {mgm_ws - metar_ws_value:+.3f} knot")
        elif unit == "MPS":
            print(f"  METAR rawOb birimi MPS; MGM ws m/s hipotezi farkı: {mgm_ws - metar_ws_value:+.3f} m/s")
        elif unit == "KMH":
            metar_ws_mps = metar_ws_value / 3.6
            print(f"  METAR rawOb birimi KMH; METAR hız m/s dönüşümü: {metar_ws_mps:.3f}")
            print(f"  MGM ws m/s hipotezi farkı: {mgm_ws - metar_ws_mps:+.3f} m/s")
        print("  NOT: Sayısal yakınlık MGM birimini kanıtlamaz; sensör konumu ve ortalama periyotları da eşdeğer olmalıdır.")
    else:
        print("  Rüzgâr hızı karşılaştırması yapılmadı (MGM/METAR alanı eksik veya METAR ham raporunda birim grubu tanınmadı).")

    mgm_wd = parse_number(fields.get("wd"))
    metar_wd = parse_number(metar.get("wdir"))
    raw_ob = str(metar.get("rawOb") or "")
    is_calm = bool(wind_group and wind_group["is_calm_group"])
    print("\nRüzgâr yönü:")
    print_value("MGM wd ham", fields.get("wd"))
    print_value("METAR wdir", metar.get("wdir"))
    if mgm_wd is not None and metar_wd is not None and not is_calm and 0 <= mgm_wd <= 360 and 0 <= metar_wd <= 360:
        print(f"  Aday dairesel yön farkı: {circular_direction_difference(mgm_wd, metar_wd):.1f}°")
    else:
        print("  Yön farkı hesaplanmadı (eksik, değişken veya sakin rüzgâr olabilir).")

    print("\nDoğrudan karşılaştırılmayan alanlar:")
    print_value("MGM nem ham", fields.get("nem"))
    print_value("MGM press ham", fields.get("press"))
    print_value("METAR altim (basınç tanımı farklı olabilir)", metar.get("altim"))
    print_value("METAR slp (deniz seviyesine indirgenmiş basınç)", metar.get("slp"))
    print_value("MGM vv ham (kod/birim doğrulanmadı)", fields.get("vv"))
    print("  Nem için METAR'dan ayrıca türetilmiş RH hesaplanmadı; basınç ve görüş eşdeğerliği varsayılmadı.")


def run(db_path: Path) -> int:
    print("MGM – METAR LTAT OKUNUR KARŞILAŞTIRMA TESTİ")
    print("Salt okunur: SQLite veritabanına veya uygulama dosyalarına yazılmaz.")
    print("MGM istasyonu: exact feed_staind=LTAT, ili=MALATYA")
    print("METAR kaynağı: AviationWeather.gov Data API, ICAO=LTAT, son 6 saat\n")

    try:
        mgm = read_latest_mgm_ltat(db_path)
    except (OSError, sqlite3.Error, RuntimeError, FileNotFoundError) as error:
        print("HATA: MGM arşivindeki LTAT kaydı okunamadı:", error)
        return 1

    try:
        reports = fetch_metar_history()
    except (requests.RequestException, ValueError) as error:
        print("HATA: AviationWeather METAR verisi alınamadı:", error)
        return 1
    if not reports:
        print("SONUÇ: LTAT için son 6 saatte METAR raporu bulunamadı.")
        return 2

    metar = reports[0]
    metar_time = metar["_obs_datetime_utc"]
    fields = mgm["fields"]

    print("MGM arşiv kaydı:")
    print_value("İstasyon", mgm["station_name_raw"])
    print_value("MGM akış kimliği", mgm["feed_staind"])
    print_value("İlçe", mgm["district_raw"])
    print_value("Son arşivlenme zamanı (UTC)", mgm["last_seen_utc"])
    print_value("Tarih ham", fields.get("Tarih"))
    print_value("rasatT ham", fields.get("rasatT"))
    for key in ("tmp", "dew", "ws", "wd", "press", "vv", "nem", "Durum", "DurumNo", "HadiseNo"):
        print_value(f"MGM {key} ham", fields.get(key))

    print("\nAviationWeather METAR kaydı:")
    print_value("ICAO", metar.get("icaoId"))
    print_value("Gözlem zamanı (UTC)", metar_time.isoformat())
    print_value("Rapor zamanı", metar.get("reportTime"))
    for key in ("temp", "dewp", "wdir", "wspd", "wgst", "altim", "slp", "visib", "qcField"):
        print_value(f"METAR {key}", metar.get(key))
    print_value("METAR rawOb", metar.get("rawOb"))

    # Treat MGM date strings as candidates only. Do not choose a timezone by assumption.
    candidates: list[dict[str, Any]] = []
    for field_name in ("Tarih", "rasatT"):
        raw_time = fields.get(field_name)
        hypotheses = timestamp_hypotheses(raw_time, metar_time)
        print(f"\n{field_name} zaman hipotezleri (ham={raw_time!r}):")
        if not hypotheses:
            print("  Beklenen YYMMDDHHmm biçiminde değil; parse edilmedi.")
            continue
        for hypothesis in hypotheses:
            print(
                f"  {hypothesis['hypothesis']}: aday UTC={hypothesis['candidate_utc'].isoformat()}, "
                f"METAR farkı={hypothesis['gap_minutes']:.1f} dakika"
            )
            candidates.append({"field": field_name, **hypothesis})

    if not candidates:
        print("\nSONUÇ: MGM zamanı çözümlenemedi; sayısal karşılaştırma yapılmadı.")
        return 0

    best = min(candidates, key=lambda item: item["gap_minutes"])
    print(
        f"\nEn yakın zaman adayı: {best['field']} / {best['hypothesis']} / "
        f"{best['gap_minutes']:.1f} dakika"
    )
    if best["gap_minutes"] <= TIME_MATCH_WINDOW_MINUTES:
        report_comparison(mgm, metar, best)
        print("\nSONUÇ: Zamana yakın bir karşılaştırma adayı bulundu; MGM zaman dilimi ve alan birimleri resmen doğrulanmadığından bu sonuç doğrulama skoru veya eğitim verisi değildir.")
    else:
        print(
            f"SONUÇ: En yakın zaman farkı {best['gap_minutes']:.1f} dakika. "
            f"{TIME_MATCH_WINDOW_MINUTES:.0f} dakikalık keşif penceresinin dışında; alan farkları hesaplanmadı."
        )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only MGM LTAT vs METAR diagnostic")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"SQLite path (opened read-only; default: {DEFAULT_DB_PATH})",
    )
    args = parser.parse_args()
    return run(args.db_path)


if __name__ == "__main__":
    raise SystemExit(main())
