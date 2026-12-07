"""Read-only quality audit for archived raw MGM Malatya observations.

This module does not modify SQLite, convert units, infer missing values, or feed
any data into machine learning. It summarizes stored raw XML values, checks a
small set of broad physical-plausibility conditions under explicitly labelled
field hypotheses, and reports how many distinct LTAT observation timestamps
are available for further MGM/METAR comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "metacast_logs.db"
MISSING_TOKENS = {"", "-99", "-99,0", "-99.0", "-999", "-999,0", "-999.0"}
NUMERIC_FIELDS = ("tmp", "dew", "ws", "wd", "press", "vv", "nem")
LTAT_ID = "LTAT"


def normalize_text(value: Any) -> str:
    text = str(value or "").strip().casefold().replace("ı", "i")
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def parse_number(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text in MISSING_TOKENS:
        return None
    try:
        value = float(text.replace(",", "."))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def open_read_only(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite veritabanı bulunamadı: {db_path}")
    uri = f"file:{quote(str(db_path.resolve()), safe='/')}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def read_observations(connection: sqlite3.Connection, limit: int) -> list[dict[str, Any]]:
    table = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='mgm_raw_observations'"
    ).fetchone()
    if table is None:
        raise RuntimeError(
            "mgm_raw_observations tablosu bulunamadı. Önce MGM ham gözlem toplayıcısını çalıştırın."
        )

    rows = connection.execute(
        """
        SELECT id, station_key, feed_staind, province_raw, district_raw,
               station_name_raw, tarih_raw, rasat_t_raw, captured_at_utc,
               raw_fields_json
        FROM mgm_raw_observations
        WHERE lower(trim(province_raw)) = 'malatya'
        ORDER BY captured_at_utc DESC, id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    result: list[dict[str, Any]] = []
    for row in rows:
        try:
            fields = json.loads(row["raw_fields_json"])
        except (TypeError, json.JSONDecodeError):
            fields = {}
        if not isinstance(fields, dict):
            fields = {}
        item = dict(row)
        item["fields"] = fields
        result.append(item)
    return result


def parse_raw_timestamp(raw: Any) -> datetime | None:
    text = str(raw or "").strip()
    if len(text) != 10 or not text.isdigit():
        return None
    try:
        return datetime.strptime(text, "%y%m%d%H%M")
    except ValueError:
        return None


def timestamp_diagnostics(rows: list[dict[str, Any]], station_id: str) -> None:
    selected = [
        row for row in rows
        if str(row.get("feed_staind") or "").strip().upper() == station_id
    ]
    if not selected:
        print(f"\n{station_id} için arşivlenmiş gözlem bulunamadı.")
        return

    tarih_values = {str(row.get("tarih_raw") or "").strip() for row in selected}
    rasat_values = {str(row.get("rasat_t_raw") or "").strip() for row in selected}
    print(f"\n{station_id} ZAMAN GEÇMİŞİ")
    print(f"  Ham arşiv satırı: {len(selected)}")
    print(f"  Farklı Tarih değeri: {len(tarih_values)}")
    print(f"  Farklı rasatT değeri: {len(rasat_values)}")

    parsed_tarih: list[datetime] = []
    parsed_rasat: list[datetime] = []
    utc_capture_gaps: list[float] = []
    local_capture_gaps: list[float] = []
    istanbul = ZoneInfo("Europe/Istanbul")

    for row in selected:
        raw_tarih = parse_raw_timestamp(row.get("tarih_raw"))
        raw_rasat = parse_raw_timestamp(row.get("rasat_t_raw"))
        if raw_tarih:
            parsed_tarih.append(raw_tarih)
        if raw_rasat:
            parsed_rasat.append(raw_rasat)

        captured_raw = row.get("captured_at_utc")
        if not captured_raw or not raw_tarih:
            continue
        try:
            captured = datetime.fromisoformat(str(captured_raw).replace("Z", "+00:00"))
            if captured.tzinfo is None:
                captured = captured.replace(tzinfo=timezone.utc)
            captured = captured.astimezone(timezone.utc)
        except ValueError:
            continue

        utc_candidate = raw_tarih.replace(tzinfo=timezone.utc)
        local_candidate = raw_tarih.replace(tzinfo=istanbul).astimezone(timezone.utc)
        utc_capture_gaps.append(abs((captured - utc_candidate).total_seconds()) / 60.0)
        local_capture_gaps.append(abs((captured - local_candidate).total_seconds()) / 60.0)

    print(f"  YYMMDDHHmm biçiminde çözümlenebilen Tarih: {len(parsed_tarih)}")
    print(f"  YYMMDDHHmm biçiminde çözümlenebilen rasatT: {len(parsed_rasat)}")
    if utc_capture_gaps:
        print(
            "  captured_at_utc ile ham Tarih farkı — UTC varsayımı, dakika: "
            f"min={min(utc_capture_gaps):.1f}, medyan={statistics.median(utc_capture_gaps):.1f}, "
            f"maks={max(utc_capture_gaps):.1f}"
        )
        print(
            "  captured_at_utc ile ham Tarih farkı — Türkiye saati varsayımı, dakika: "
            f"min={min(local_capture_gaps):.1f}, medyan={statistics.median(local_capture_gaps):.1f}, "
            f"maks={max(local_capture_gaps):.1f}"
        )
        print("  NOT: İndirme zamanı ile fark, zaman dilimini tek başına kanıtlamaz.")

    print("  Son LTAT örnekleri (yakalama zamanı / Tarih / rasatT / tmp / ws / wd):")
    for row in selected[:8]:
        fields = row["fields"]
        print(
            "   - "
            f"{row.get('captured_at_utc')} / {row.get('tarih_raw')} / {row.get('rasat_t_raw')} / "
            f"{fields.get('tmp', '')} / {fields.get('ws', '')} / {fields.get('wd', '')}"
        )


def field_summary(rows: list[dict[str, Any]]) -> None:
    print("\nHAM ALAN DAĞILIMI")
    print("Değerler dönüştürülmeden ve birim varsayımı yapılmadan sayılır.")
    for field in NUMERIC_FIELDS:
        raw_values = [str(row["fields"].get(field, "")).strip() for row in rows]
        parsed = [parse_number(value) for value in raw_values]
        valid = [value for value in parsed if value is not None]
        missing_count = sum(value in MISSING_TOKENS for value in raw_values)
        zero_count = sum(value is not None and value == 0 for value in parsed)
        if valid:
            min_text = f"{min(valid):g}"
            max_text = f"{max(valid):g}"
        else:
            min_text = max_text = "yok"
        print(
            f"  {field}: toplam={len(raw_values)}, sayısal={len(valid)}, "
            f"eksik-sentinel/boş={missing_count}, sıfır={zero_count}, "
            f"min={min_text}, maks={max_text}"
        )


def plausibility_checks(rows: list[dict[str, Any]]) -> None:
    print("\nKEŞİFSEL FİZİKSEL TUTARLILIK KONTROLLERİ")
    print("Bunlar alan eşlemesini/birimi doğrulamaz; yalnızca şüpheli ham örnekleri işaretler.")

    checks: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        fields = row["fields"]
        label = f"{row.get('feed_staind') or row.get('station_key')} ({row.get('station_name_raw') or '?'})"
        tmp = parse_number(fields.get("tmp"))
        dew = parse_number(fields.get("dew"))
        ws = parse_number(fields.get("ws"))
        wd = parse_number(fields.get("wd"))
        nem = parse_number(fields.get("nem"))
        press = parse_number(fields.get("press"))

        # Wide, deliberately conservative ranges; these are not unit assertions.
        if tmp is not None and not (-90 <= tmp <= 60):
            checks["tmp geniş sıcaklık aralığı dışında (-90..60 hipotezi)"].append(label)
        if ws is not None and ws < 0:
            checks["ws negatif (sentinel değilse incele)"].append(label)
        if ws is not None and ws > 100:
            checks["ws 100 birimden büyük (birim/kod kontrolü gerekli)"].append(label)
        if wd is not None and not (0 <= wd <= 360):
            checks["wd 0..360 derece aralığı dışında"].append(label)
        if nem is not None and not (0 <= nem <= 100):
            checks["nem 0..100 yüzde aralığı dışında"].append(label)
        if dew is not None and tmp is not None and dew > tmp + 0.5:
            checks["dew > tmp (yalnız dew çiğ noktasıysa tutarsız)"].append(label)
        if press == 0:
            checks["press tam sıfır (basınç hipotezi altında şüpheli)"].append(label)

    if not checks:
        print("  Bu geniş kontrollerde işaretlenen kayıt yok.")
    else:
        for rule, labels in checks.items():
            unique_labels = list(dict.fromkeys(labels))
            print(f"  {rule}: {len(labels)} kayıt; örnekler: {', '.join(unique_labels[:6])}")

    print("  `vv` için aralık kontrolü yapılmadı; kod/birim anlamı henüz belirsiz.")
    print("  Hiçbir değer otomatik düzeltilmedi veya silinmedi.")


def run(db_path: Path, limit: int) -> int:
    print("MGM MALATYA HAM GÖZLEM KALİTE DENETİMİ")
    print("Salt okunur: veritabanına yazılmaz, tablo/şema değiştirilmez.")
    print("Birim dönüşümü yapılmaz; alan eşleştirmeleri kesin kabul edilmez.")
    print(f"Veritabanı: {db_path}\n")

    try:
        connection = open_read_only(db_path)
        try:
            rows = read_observations(connection, limit)
            station_count = connection.execute(
                """SELECT COUNT(DISTINCT station_key) FROM mgm_raw_observations
                   WHERE lower(trim(province_raw)) = 'malatya'"""
            ).fetchone()[0]
            fetch_runs = connection.execute(
                "SELECT COUNT(*) FROM mgm_fetch_runs"
            ).fetchone()[0] if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='mgm_fetch_runs'"
            ).fetchone() else 0
        finally:
            connection.close()
    except (OSError, sqlite3.Error, RuntimeError) as error:
        print("HATA:", error)
        return 1

    if not rows:
        print("SONUÇ: Malatya için arşivlenmiş ham gözlem bulunamadı.")
        return 2

    print(f"Okunan ham gözlem satırı: {len(rows)}")
    print(f"Arşivdeki farklı istasyon sayısı: {station_count}")
    print(f"MGM indirme/çalıştırma kaydı sayısı: {fetch_runs}")
    field_summary(rows)
    plausibility_checks(rows)
    timestamp_diagnostics(rows, LTAT_ID)

    print("\nSONUÇ: Denetim tamamlandı. Bu rapor kalite keşfidir; ölçüm standardı onayı veya model doğrulaması değildir.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"SQLite dosyası (salt okunur; varsayılan: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20000,
        help="En fazla kaç ham gözlem satırı okunacağı (varsayılan: 20000)",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit en az 1 olmalıdır.")
    return run(args.db_path, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
