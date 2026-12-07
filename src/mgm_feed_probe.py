"""Read-only, province-safe diagnostic for MGM latest-observation XML.

This script:
- downloads MGM's public latest-observation XML;
- selects records ONLY when the XML field `ili` equals MALATYA;
- never matches station names by substring;
- prints the complete field names and raw values for Malatya records;
- reports missing-sentinel and zero counts without silently interpreting them;
- checks whether a precipitation-amount field exists;
- does not write to SQLite or modify application data.
"""

from __future__ import annotations

import json
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
STATION_FILE = REPO_ROOT / "data" / "mgm_malatya_stations.json"
FEED_URL = "https://www.mgm.gov.tr/FTPDATA/analiz/SonDurumlarTumu.xml"
TIMEOUT = (8, 25)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def normalize(value: str) -> str:
    value = value.strip().casefold().replace("ı", "i")
    value = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in value if not unicodedata.combining(ch))


def direct_fields(record: ET.Element) -> dict[str, str]:
    """Read direct child fields only; do not search ancestor/descendant text."""
    result: dict[str, str] = {}
    for child in list(record):
        key = local_name(child.tag)
        value = "".join(child.itertext()).strip()
        result[key] = value
    return result


def load_catalog() -> list[dict[str, Any]]:
    if not STATION_FILE.exists():
        print(f"UYARI: İstasyon kataloğu bulunamadı: {STATION_FILE}")
        return []
    try:
        payload = json.loads(STATION_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"UYARI: İstasyon kataloğu okunamadı: {error}")
        return []
    stations = payload.get("stations", [])
    return stations if isinstance(stations, list) else []


def catalog_match(staind: str, stations: list[dict[str, Any]]) -> str | None:
    """Match only exact station number or exact ICAO identifier."""
    raw = staind.strip().upper()
    if not raw:
        return None
    for station in stations:
        number = str(station.get("station_number") or "").strip().upper()
        icao = str(station.get("icao") or "").strip().upper()
        if raw == number or raw == icao:
            district = station.get("district") or "?"
            name = station.get("station_name") or "?"
            return f"{district} / {name}"
    return None


def get_direct_records(root: ET.Element) -> list[ET.Element]:
    return [element for element in list(root) if local_name(element.tag) == "Merkezler"]


def is_missing(value: str) -> bool:
    return value.strip() in {"", "-99", "-99,0", "-99.0", "-999", "-999,0", "-999.0"}


def main() -> None:
    print("MGM SON GÖZLEM XML - MALATYA GÜVENLİ EŞLEŞTİRME TESTİ")
    print("Kaynak:", FEED_URL)
    print("Salt okunur: veritabanına kayıt yapılmaz.\n")

    try:
        response = requests.get(
            FEED_URL,
            timeout=TIMEOUT,
            headers={"User-Agent": "MetaCast-Malatya-observation-check/2.0"},
        )
        print("HTTP durum kodu:", response.status_code)
        print("Content-Type:", response.headers.get("Content-Type", "bilinmiyor"))
        print("Last-Modified:", response.headers.get("Last-Modified", "bildirilmedi"))
        print("İçerik uzunluğu (byte):", len(response.content))
        response.raise_for_status()
    except requests.RequestException as error:
        print("SONUÇ: MGM XML kaynağına erişilemedi.")
        print("Ayrıntı:", error)
        return

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as error:
        print("SONUÇ: XML çözümlenemedi:", error)
        return

    print("XML kök etiketi:", local_name(root.tag))
    all_records = get_direct_records(root)
    print("Toplam Merkezler kaydı:", len(all_records))

    rows: list[dict[str, str]] = []
    for record in all_records:
        fields = direct_fields(record)
        if normalize(fields.get("ili", "")) == "malatya":
            rows.append(fields)

    print("\nXML içindeki ili=MALATYA kayıt sayısı:", len(rows))
    if not rows:
        print("UYARI: İl alanı MALATYA olan kayıt bulunamadı.")
        print("İlk kayıt il alanı örnekleri:")
        for record in all_records[:10]:
            fields = direct_fields(record)
            print(" ", repr(fields.get("ili", "")), repr(fields.get("ilcesi", "")))
        return

    stations = load_catalog()
    for index, fields in enumerate(rows, start=1):
        print(f"\n[{index}] {fields.get('istadi', '(istasyon adı yok)')}")
        print("  İl / ilçe:", fields.get("ili", ""), "/", fields.get("ilcesi", ""))
        print("  staind:", fields.get("staind", ""))
        print("  Katalogda tam kod eşleşmesi:", catalog_match(fields.get("staind", ""), stations) or "YOK")
        print("  Tarih:", fields.get("Tarih", ""))
        print("  rasatT:", fields.get("rasatT", ""))
        for key, value in fields.items():
            if key not in {"Tarih", "rasatT", "staind", "ili", "ilcesi", "istadi"}:
                print(f"  {key} = {value if value else '<boş>'}")

    all_keys = sorted({key for row in rows for key in row})
    print("\nMALATYA KAYITLARINDA BULUNAN TÜM XML ALANLARI:")
    print(", ".join(all_keys))

    print("\nALAN KALİTE ÖZETİ (yalnız ham değer sayımı; anlam ataması yapılmadı):")
    for key in ("tmp", "dew", "ws", "wd", "press", "vv", "nem"):
        values = [row.get(key, "").strip() for row in rows]
        missing_count = sum(is_missing(value) for value in values)
        zero_count = sum(value in {"0", "0,0", "0.0"} for value in values)
        print(f"  {key}: kayıt={len(values)}, boş/-99={missing_count}, tam sıfır={zero_count}")

    rain_names = {"rain", "precip", "precipitation", "yagis", "yagismm", "rr", "rainfall"}
    rain_fields = [key for key in all_keys if normalize(key) in rain_names or "yagis" in normalize(key) or "precip" in normalize(key)]
    if rain_fields:
        print("\nYağışla ilişkili olabilecek alan adları:", ", ".join(rain_fields))
    else:
        print("\nYAĞIŞ BİRİKİM ALANI: Bu XML kayıtlarında açık bir yağış miktarı alanı bulunamadı.")
        print("Durum/Hadise kodları yağışın mm cinsinden ölçümü olarak yorumlanmamalıdır.")

    print("\nÖNEMLİ: -99, sıfır, birimler ve zaman dilimi için MGM alan dokümanı ayrıca doğrulanmalıdır.")
    print("Bu çıktı tek seferlik son gözlem akışıdır; geçmiş saatlik arşiv olduğu varsayılmamalıdır.")
    print("SONUÇ: Test salt okunurdur; hiçbir dosyaya veya veritabanına yazmaz.")


if __name__ == "__main__":
    main()
