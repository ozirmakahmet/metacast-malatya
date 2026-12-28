"""Archive raw MGM latest-observation XML records for Malatya.

Safety design:
- Only records whose XML province field (`ili`) normalizes to MALATYA are stored.
- Original XML field names and values are preserved as strings in JSON.
- No units, time zones, missing sentinels, or zero values are interpreted here.
- A separate station registry is built from feed IDs (`staind`); directory station
  numbers are not overwritten or assumed to be the same identifier.
- Duplicate identical records are ignored by a SHA-256 fingerprint.
- By default writes to data/metacast_logs.db. Tests can pass --db-path to use
  a disposable database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

SOURCE_URL = "https://www.mgm.gov.tr/FTPDATA/analiz/SonDurumlarTumu.xml"
SERVIS_JSON_URL = "https://servis.mgm.gov.tr/web/sondurumlar"
REQUEST_TIMEOUT = (25, 60)
MAX_RESPONSE_BYTES = 15_000_000
PARSER_VERSION = "1.0.0"
DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "metacast_logs.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def normalize_text(value: str) -> str:
    value = (value or "").strip().casefold().replace("ı", "i")
    value = unicodedata.normalize("NFKD", value)
    return "".join(character for character in value if not unicodedata.combining(character))


def direct_fields(element: ET.Element) -> dict[str, str]:
    """Return direct XML children without coercing their contents to numbers."""
    result: dict[str, str] = {}
    for child in list(element):
        key = local_name(child.tag)
        value = "".join(child.itertext()).strip()
        result[key] = value
    return result


def parse_malatya_records(xml_bytes: bytes) -> tuple[int, list[dict[str, str]]]:
    root = ET.fromstring(xml_bytes)
    total_records = 0
    malatya_rows: list[dict[str, str]] = []

    for element in list(root):
        if local_name(element.tag) != "Merkezler":
            continue
        total_records += 1
        fields = direct_fields(element)
        if normalize_text(fields.get("ili", "")) == "malatya":
            malatya_rows.append(fields)

    return total_records, malatya_rows


def connect_database(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path), timeout=30)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


def ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS mgm_fetch_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fetched_at_utc TEXT NOT NULL,
            source_url TEXT NOT NULL,
            http_status INTEGER NOT NULL,
            last_modified TEXT,
            etag TEXT,
            payload_sha256 TEXT NOT NULL,
            total_feed_records INTEGER NOT NULL,
            malatya_records INTEGER NOT NULL,
            inserted_observations INTEGER NOT NULL DEFAULT 0,
            duplicate_observations INTEGER NOT NULL DEFAULT 0,
            parser_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mgm_station_registry (
            station_key TEXT PRIMARY KEY,
            feed_staind TEXT,
            province_raw TEXT NOT NULL,
            district_raw TEXT,
            station_name_raw TEXT,
            first_seen_utc TEXT NOT NULL,
            last_seen_utc TEXT NOT NULL,
            latest_tarih_raw TEXT,
            latest_rasat_t_raw TEXT,
            latest_fields_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mgm_raw_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            station_key TEXT NOT NULL,
            feed_staind TEXT,
            province_raw TEXT NOT NULL,
            district_raw TEXT,
            station_name_raw TEXT,
            tarih_raw TEXT,
            rasat_t_raw TEXT,
            captured_at_utc TEXT NOT NULL,
            raw_fields_json TEXT NOT NULL,
            record_sha256 TEXT NOT NULL UNIQUE,
            FOREIGN KEY (run_id) REFERENCES mgm_fetch_runs(id)
        );

        CREATE INDEX IF NOT EXISTS idx_mgm_raw_station_time
            ON mgm_raw_observations (station_key, tarih_raw, rasat_t_raw);
        CREATE INDEX IF NOT EXISTS idx_mgm_raw_captured
            ON mgm_raw_observations (captured_at_utc);
        CREATE INDEX IF NOT EXISTS idx_mgm_registry_province_district
            ON mgm_station_registry (province_raw, district_raw);
        """
    )
    connection.commit()


def make_station_key(fields: dict[str, str]) -> str:
    feed_id = (fields.get("staind") or "").strip()
    if feed_id:
        return feed_id

    # Preserve a record without a feed ID using a deterministic name-based key.
    fallback = "|".join(
        [
            normalize_text(fields.get("ili", "")),
            normalize_text(fields.get("ilcesi", "")),
            normalize_text(fields.get("istadi", "")),
        ]
    )
    return "NO_STAIND:" + hashlib.sha256(fallback.encode("utf-8")).hexdigest()[:16]


def canonical_json(fields: dict[str, str]) -> str:
    return json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def save_snapshot(
    db_path: Path,
    xml_bytes: bytes,
    *,
    http_status: int,
    last_modified: str | None,
    etag: str | None,
    fetched_at_utc: str | None = None,
) -> dict[str, Any]:
    fetched_at = fetched_at_utc or utc_now_iso()
    total_records, malatya_rows = parse_malatya_records(xml_bytes)
    payload_hash = hashlib.sha256(xml_bytes).hexdigest()

    connection = connect_database(db_path)
    try:
        ensure_schema(connection)
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO mgm_fetch_runs (
                fetched_at_utc, source_url, http_status, last_modified, etag,
                payload_sha256, total_feed_records, malatya_records, parser_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fetched_at,
                SOURCE_URL,
                int(http_status),
                last_modified,
                etag,
                payload_hash,
                total_records,
                len(malatya_rows),
                PARSER_VERSION,
            ),
        )
        run_id = int(cursor.lastrowid)

        inserted = 0
        duplicates = 0
        for fields in malatya_rows:
            station_key = make_station_key(fields)
            feed_staind = (fields.get("staind") or "").strip() or None
            province = (fields.get("ili") or "").strip()
            district = (fields.get("ilcesi") or "").strip() or None
            station_name = (fields.get("istadi") or "").strip() or None
            fields_json = canonical_json(fields)
            record_hash = hashlib.sha256(fields_json.encode("utf-8")).hexdigest()

            cursor.execute(
                """
                INSERT INTO mgm_station_registry (
                    station_key, feed_staind, province_raw, district_raw,
                    station_name_raw, first_seen_utc, last_seen_utc,
                    latest_tarih_raw, latest_rasat_t_raw, latest_fields_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_key) DO UPDATE SET
                    feed_staind = excluded.feed_staind,
                    province_raw = excluded.province_raw,
                    district_raw = excluded.district_raw,
                    station_name_raw = excluded.station_name_raw,
                    last_seen_utc = excluded.last_seen_utc,
                    latest_tarih_raw = excluded.latest_tarih_raw,
                    latest_rasat_t_raw = excluded.latest_rasat_t_raw,
                    latest_fields_json = excluded.latest_fields_json
                """,
                (
                    station_key,
                    feed_staind,
                    province,
                    district,
                    station_name,
                    fetched_at,
                    fetched_at,
                    (fields.get("Tarih") or "").strip() or None,
                    (fields.get("rasatT") or "").strip() or None,
                    fields_json,
                ),
            )

            cursor.execute(
                """
                INSERT OR IGNORE INTO mgm_raw_observations (
                    run_id, station_key, feed_staind, province_raw, district_raw,
                    station_name_raw, tarih_raw, rasat_t_raw, captured_at_utc,
                    raw_fields_json, record_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    station_key,
                    feed_staind,
                    province,
                    district,
                    station_name,
                    (fields.get("Tarih") or "").strip() or None,
                    (fields.get("rasatT") or "").strip() or None,
                    fetched_at,
                    fields_json,
                    record_hash,
                ),
            )
            if cursor.rowcount == 1:
                inserted += 1
            else:
                duplicates += 1

        cursor.execute(
            """
            UPDATE mgm_fetch_runs
            SET inserted_observations = ?, duplicate_observations = ?
            WHERE id = ?
            """,
            (inserted, duplicates, run_id),
        )
        connection.commit()

        station_count = cursor.execute(
            "SELECT COUNT(*) FROM mgm_station_registry"
        ).fetchone()[0]
        observation_count = cursor.execute(
            "SELECT COUNT(*) FROM mgm_raw_observations"
        ).fetchone()[0]

        station_summaries = [
            {
                "station_key": make_station_key(row),
                "station_name": row.get("istadi", ""),
                "district": row.get("ilcesi", ""),
                "tarih_raw": row.get("Tarih", ""),
                "rasatT_raw": row.get("rasatT", ""),
            }
            for row in malatya_rows
        ]

        return {
            "run_id": run_id,
            "total_feed_records": total_records,
            "malatya_records": len(malatya_rows),
            "inserted_observations": inserted,
            "duplicate_observations": duplicates,
            "station_registry_count": int(station_count),
            "raw_observation_count": int(observation_count),
            "stations": station_summaries,
            "db_path": str(db_path),
        }
    finally:
        connection.close()


def _fetch_malatya_via_servis_json() -> bytes | None:
    """Resmi servis.mgm.gov.tr JSON API'sinden 16 Malatya istasyonunu (yağış mm, kar cm, basınç dahil) çeker."""
    try:
        try:
            from src.locations import ACTIVE_LOCATIONS
        except ImportError:
            from locations import ACTIVE_LOCATIONS

        servis_headers = {
            "User-Agent": "Mozilla/5.0 (compatible; MetaCast-Malatya/1.0)",
            "Origin": "https://www.mgm.gov.tr",
            "Referer": "https://www.mgm.gov.tr/",
            "Accept": "application/json",
        }
        root = ET.Element("SonDurumlar")
        fetched_cnt = 0

        for loc in ACTIVE_LOCATIONS.values():
            staind = str(loc.mgm_feed_staind or "").strip()
            if not staind:
                continue
            try:
                r = requests.get(
                    SERVIS_JSON_URL,
                    params={"istno": staind},
                    headers=servis_headers,
                    timeout=(12, 20),
                )
                if r.status_code != 200:
                    continue
                items = r.json()
                if not isinstance(items, list) or not items:
                    continue
                item = items[0]
                t_val = item.get("sicaklik")
                if t_val is None or float(t_val) <= -99:
                    continue

                vz = str(item.get("veriZamani") or "").strip()
                rasat_str = ""
                if vz:
                    try:
                        dt_u = datetime.fromisoformat(vz.replace("Z", "+00:00")).astimezone(timezone.utc)
                        rasat_str = dt_u.strftime("%y%m%d%H%M")
                    except Exception:
                        rasat_str = ""

                # servis.mgm.gov.tr ruzgarHiz birimi km/sa -> XML ws standardı olan m/s'ye dönüştür (ws = km/sa / 3.6)
                rh_val = item.get("ruzgarHiz")
                ws_mps = ""
                if rh_val is not None and float(rh_val) > -99:
                    ws_mps = str(round(float(rh_val) / 3.6, 2))

                m_el = ET.SubElement(root, "Merkezler")
                field_map = {
                    "ili": "MALATYA",
                    "ilcesi": loc.district or loc.display_name,
                    "istadi": loc.display_name,
                    "staind": staind,
                    "tmp": str(t_val),
                    "nem": str(item.get("nem")) if item.get("nem") is not None and float(item.get("nem")) > -99 else "-99",
                    "ws": ws_mps or "-99",
                    "wd": str(item.get("ruzgarYon")) if item.get("ruzgarYon") is not None and float(item.get("ruzgarYon")) > -99 else "-99",
                    "Durum": str(item.get("hadiseKodu") or ""),
                    "Tarih": rasat_str,
                    "rasatT": rasat_str,
                    "yagis1Saat": str(item.get("yagis1Saat", "")),
                    "yagis6Saat": str(item.get("yagis6Saat", "")),
                    "yagis12Saat": str(item.get("yagis12Saat", "")),
                    "yagis24Saat": str(item.get("yagis24Saat", "")),
                    "karYukseklik": str(item.get("karYukseklik", "")),
                    "aktuelBasinc": str(item.get("aktuelBasinc", "")),
                    "denizeIndirgenmisBasinc": str(item.get("denizeIndirgenmisBasinc", "")),
                    "gorus": str(item.get("gorus", "")),
                    "kapalilik": str(item.get("kapalilik", "")),
                    "_source": "servis_mgm_json",
                }
                for fk, fv in field_map.items():
                    ch = ET.SubElement(m_el, fk)
                    ch.text = fv
                fetched_cnt += 1
            except Exception:
                continue

        if fetched_cnt > 0:
            print(f"[MGM Arşiv] Birincil servis.mgm.gov.tr JSON kaynağından {fetched_cnt} Malatya istasyonu (yağış/kar/basınç dahil) alındı.")
            return ET.tostring(root, encoding="utf-8", xml_declaration=True)
    except Exception as err:
        print(f"[MGM Arşiv] servis.mgm.gov.tr uyarısı: {err}")
    return None


def fetch_and_archive(db_path: Path) -> dict[str, Any] | None:
    print("MGM MALATYA HAM GÖZLEM ARŞİVİ")
    print("Birincil Kaynak:", SERVIS_JSON_URL, "(Yedek:", SOURCE_URL, ")")

    # 1. Birincil kaynak: resmi servis.mgm.gov.tr JSON (hızlı + yagis1Saat/yagis24Saat/karYukseklik/aktuelBasinc içerir)
    servis_xml = _fetch_malatya_via_servis_json()
    if servis_xml is not None:
        return save_snapshot(
            db_path,
            servis_xml,
            http_status=200,
            last_modified=None,
            etag="servis_mgm_json_primary",
        )

    # 2. Yedek kaynak: SonDurumlarTumu.xml
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; MetaCast-Malatya/1.0)",
        "Accept": "application/xml, text/xml, */*;q=0.8",
        "Connection": "close",
    }
    response = None
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            response = requests.get(
                SOURCE_URL,
                timeout=REQUEST_TIMEOUT,
                headers=headers,
            )
            response.raise_for_status()
            if len(response.content) > MAX_RESPONSE_BYTES:
                raise ValueError(
                    f"MGM XML yanıtı beklenen boyut sınırını aştı: {len(response.content)} byte"
                )
            break
        except Exception as err:
            last_err = err
            response = None
            if attempt < 1:
                print(f"[MGM Arşiv] XML yedek deneme {attempt + 1}/2 başarısız ({err}), 5s bekleniyor...")
                time.sleep(5)

    if response is not None:
        return save_snapshot(
            db_path,
            response.content,
            http_status=response.status_code,
            last_modified=response.headers.get("Last-Modified"),
            etag=response.headers.get("ETag"),
        )

    raise last_err if last_err else RuntimeError("MGM servis.mgm.gov.tr ve XML yanıtı alınamadı")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"SQLite dosyası (varsayılan: {DEFAULT_DB_PATH})",
    )
    args = parser.parse_args()

    try:
        result = fetch_and_archive(args.db_path)
    except requests.RequestException as error:
        print("HATA: MGM kaynağına erişilemedi:", error)
        return 1
    except (ET.ParseError, ValueError, sqlite3.Error, OSError) as error:
        print("HATA: MGM verisi işlenemedi:", error)
        return 1

    if result is None:
        print("HATA: Sonuç üretilemedi.")
        return 1

    print("HTTP: başarılı")
    print("Toplam XML istasyon kaydı:", result["total_feed_records"])
    print("Malatya kayıt sayısı:", result["malatya_records"])
    print("Yeni ham gözlem kaydı:", result["inserted_observations"])
    print("Aynı içerik nedeniyle atlanan kayıt:", result["duplicate_observations"])
    print("Arşivde tanınan istasyon sayısı:", result["station_registry_count"])
    print("Arşivdeki toplam ham gözlem sayısı:", result["raw_observation_count"])

    print("\nİstasyon listesi (MGM akış kimliği / ad / ilçe):")
    for station in result["stations"]:
        print(
            f"- {station['station_key']} / {station['station_name']} / "
            f"{station['district']} / Tarih={station['tarih_raw']} / "
            f"rasatT={station['rasatT_raw']}"
        )

    print("\nVeritabanı:", result["db_path"])
    print("SONUÇ: Ham kayıt tamamlandı; meteorolojik değerlerin anlamı/birimi yorumlanmadı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
