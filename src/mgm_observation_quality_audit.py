"""Read-only quality and temporal-coverage audit for archived MGM observations.

This script does not write to SQLite, convert units, infer missing values, or
feed observations into machine learning. It summarizes raw fields and reports
temporal coverage for every Malatya station, plus detailed LTAT diagnostics.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "metacast_logs.db"
MISSING_TOKENS = {"", "-99", "-99,0", "-99.0", "-999", "-999,0", "-999.0"}
NUMERIC_FIELDS = ("tmp", "dew", "ws", "wd", "press", "vv", "nem")
LTAT_ID = "LTAT"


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


def parse_raw_timestamp(raw: Any) -> datetime | None:
    """Parse the observed 10-digit YYMMDDHHmm shape without assigning a timezone."""
    text = str(raw or "").strip()
    if len(text) != 10 or not text.isdigit():
        return None
    try:
        return datetime.strptime(text, "%y%m%d%H%M")
    except ValueError:
        return None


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
        SELECT id, run_id, station_key, feed_staind, province_raw, district_raw,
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


def field_summary(rows: list[dict[str, Any]]) -> None:
    print("\nHAM ALAN DAĞILIMI")
    print("Değerler dönüştürülmeden ve birim varsayımı yapılmadan sayılır.")
    for field in NUMERIC_FIELDS:
        raw_values = [str(row["fields"].get(field, "")).strip() for row in rows]
        parsed = [parse_number(value) for value in raw_values]
        valid = [value for value in parsed if value is not None]
        missing_count = sum(value in MISSING_TOKENS for value in raw_values)
        zero_count = sum(value is not None and value == 0 for value in parsed)
        min_text = f"{min(valid):g}" if valid else "yok"
        max_text = f"{max(valid):g}" if valid else "yok"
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
            print(f"  {rule}: {len(labels)} kayıt; örnekler: {', '.join(list(dict.fromkeys(labels))[:6])}")
    print("  `vv` için aralık kontrolü yapılmadı; kod/birim anlamı henüz belirsiz.")
    print("  Hiçbir değer otomatik düzeltilmedi veya silinmedi.")


def parse_capture_time(raw: Any) -> datetime | None:
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def station_history_summary(rows: list[dict[str, Any]]) -> None:
    """Report timestamp coverage for all stations, without inferring time zone."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = str(row.get("feed_staind") or row.get("station_key") or "UNKNOWN").strip()
        grouped[key].append(row)

    print("\nTÜM MALATYA İSTASYONLARI — ZAMAN GEÇMİŞİ VE KAPSAMA")
    print("YYMMDDHHmm dizgesi takvim zamanı olarak ayrıştırılır; burada UTC/yerel saat kararı verilmez.")
    print("Kayıt sayısı ham içerik sürümlerini, farklı Tarih sayısı kaynak gözlem zamanlarını gösterir.")
    print("Not: Aynı gözlem zamanı içinde içerik değişirse yeni ham sürüm oluşabilir.")

    summaries: list[dict[str, Any]] = []
    for key, station_rows in grouped.items():
        tarih_raw = {str(row.get("tarih_raw") or "").strip() for row in station_rows} - {""}
        rasat_raw = {str(row.get("rasat_t_raw") or "").strip() for row in station_rows} - {""}
        parsed = sorted({value for value in (parse_raw_timestamp(v) for v in tarih_raw) if value})
        capture_times = [value for value in (parse_capture_time(r.get("captured_at_utc")) for r in station_rows) if value]
        run_ids = {row.get("run_id") for row in station_rows if row.get("run_id") is not None}
        names = [str(row.get("station_name_raw") or "").strip() for row in station_rows]
        districts = [str(row.get("district_raw") or "").strip() for row in station_rows]
        parsed_intervals = [
            (later - earlier).total_seconds() / 60.0
            for earlier, later in zip(parsed, parsed[1:])
        ]
        mismatch_count = sum(
            bool(str(row.get("tarih_raw") or "").strip())
            and bool(str(row.get("rasat_t_raw") or "").strip())
            and str(row.get("tarih_raw")).strip() != str(row.get("rasat_t_raw")).strip()
            for row in station_rows
        )
        summaries.append({
            "key": key,
            "name": next((x for x in names if x), "?"),
            "district": next((x for x in districts if x), "?"),
            "rows": len(station_rows),
            "tarih_count": len(tarih_raw),
            "rasat_count": len(rasat_raw),
            "parsed_count": len(parsed),
            "latest_source_time": parsed[-1].isoformat(sep=" ") if parsed else "ayrıştırılamadı",
            "first_source_time": parsed[0].isoformat(sep=" ") if parsed else "ayrıştırılamadı",
            "latest_capture": max(capture_times).isoformat() if capture_times else "yok",
            "run_ids": len(run_ids),
            "intervals": parsed_intervals,
            "timestamp_mismatches": mismatch_count,
        })

    summaries.sort(key=lambda item: (item["district"].casefold(), item["name"].casefold(), item["key"]))
    print("\nİstasyon | İlçe | Ham satır | Farklı Tarih | Farklı rasatT | Farklı kaynak saati")
    for item in summaries:
        print(
            f"  {item['key']} | {item['district']} | {item['rows']} | "
            f"{item['tarih_count']} | {item['rasat_count']} | {item['parsed_count']}"
        )
        print(
            f"    Ad={item['name']} | İlk={item['first_source_time']} | "
            f"Son={item['latest_source_time']} | Son yakalama={item['latest_capture']} | "
            f"Satır bulunan farklı run_id={item['run_ids']} | Tarih/rasatT farkı={item['timestamp_mismatches']}"
        )
        if item["intervals"]:
            intervals = item["intervals"]
            print(
                f"    Kaynak zamanları arası fark (dakika; timezone atanmamış): "
                f"min={min(intervals):.1f}, medyan={statistics.median(intervals):.1f}, maks={max(intervals):.1f}"
            )
        else:
            print("    Kaynak zaman aralığı: hesaplanamadı (tek veya çözümlenemeyen zaman)")

    station_total = len(summaries)
    one_time = sum(item["parsed_count"] == 1 for item in summaries)
    multiple = sum(item["parsed_count"] > 1 for item in summaries)
    no_parse = sum(item["parsed_count"] == 0 for item in summaries)
    print("\nİSTASYON KAPSAMA ÖZETİ")
    print(f"  Raporlanan istasyon: {station_total}")
    print(f"  Bir farklı kaynak gözlem zamanı bulunan: {one_time}")
    print(f"  Birden fazla farklı kaynak gözlem zamanı bulunan: {multiple}")
    print(f"  Tarih alanı ayrıştırılamayan: {no_parse}")
    print("  Bu sayım istasyonların ölçüm sıklığını veya kesintisiz saatlik veri sağladığını kanıtlamaz.")


def ltat_time_diagnostics(rows: list[dict[str, Any]]) -> None:
    selected = [row for row in rows if str(row.get("feed_staind") or "").strip().upper() == LTAT_ID]
    if not selected:
        print("\nLTAT için arşivlenmiş gözlem bulunamadı.")
        return
    tarih_values = {str(row.get("tarih_raw") or "").strip() for row in selected}
    rasat_values = {str(row.get("rasat_t_raw") or "").strip() for row in selected}
    parsed = sorted({value for value in (parse_raw_timestamp(v) for v in tarih_values) if value})
    print("\nLTAT AYRINTILI ZAMAN GEÇMİŞİ")
    print(f"  Ham arşiv satırı: {len(selected)}")
    print(f"  Farklı Tarih değeri: {len(tarih_values)}")
    print(f"  Farklı rasatT değeri: {len(rasat_values)}")
    print(f"  Ayrıştırılabilen farklı kaynak zamanı: {len(parsed)}")
    if len(parsed) > 1:
        intervals = [(b - a).total_seconds() / 60.0 for a, b in zip(parsed, parsed[1:])]
        print(
            f"  Kaynak zamanları arası fark (dakika; timezone atanmamış): "
            f"min={min(intervals):.1f}, medyan={statistics.median(intervals):.1f}, maks={max(intervals):.1f}"
        )
    print("  Son LTAT örnekleri (yakalama zamanı / Tarih / rasatT / tmp / ws / wd):")
    for row in sorted(selected, key=lambda x: str(x.get("captured_at_utc") or ""), reverse=True)[:8]:
        fields = row["fields"]
        print(
            f"   - {row.get('captured_at_utc')} / {row.get('tarih_raw')} / {row.get('rasat_t_raw')} / "
            f"{fields.get('tmp', '')} / {fields.get('ws', '')} / {fields.get('wd', '')}"
        )


def run(db_path: Path, limit: int) -> int:
    print("MGM MALATYA HAM GÖZLEM KALİTE VE İSTASYON KAPSAMA DENETİMİ")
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
    station_history_summary(rows)
    ltat_time_diagnostics(rows)
    print("\nSONUÇ: Denetim tamamlandı. Bu rapor kalite/kapsama keşfidir; ölçüm standardı onayı veya model doğrulaması değildir.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--limit", type=int, default=20000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit en az 1 olmalıdır")
    return run(args.db_path, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
