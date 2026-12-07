"""Read-only diagnostic for MGM's publicly reachable latest-observation XML.

This script deliberately does NOT write to SQLite, change model data, or
interpret missing measurements as zero. It only reports the XML structure so
that a parser can be written against fields actually returned by MGM.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
STATION_FILE = REPO_ROOT / "data" / "mgm_malatya_stations.json"
FEED_URL = "https://www.mgm.gov.tr/FTPDATA/analiz/SonDurumlarTumu.xml"


def local_name(tag: str) -> str:
    """Return an XML tag without its optional namespace prefix."""
    return tag.rsplit("}", 1)[-1]


def normalize(value: str) -> str:
    """Normalize Turkish text for loose, accent-insensitive name matching."""
    value = value.strip().casefold().replace("ı", "i")
    value = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in value if not unicodedata.combining(ch))


def element_text(element: ET.Element) -> str:
    return " ".join(part.strip() for part in element.itertext() if part.strip())


def load_station_names() -> list[str]:
    if not STATION_FILE.exists():
        print(f"UYARI: İstasyon dosyası bulunamadı: {STATION_FILE}")
        return []

    try:
        payload: dict[str, Any] = json.loads(STATION_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"UYARI: İstasyon dosyası okunamadı: {error}")
        return []

    names: set[str] = set()
    for station in payload.get("stations", []):
        for key in ("station_name", "district"):
            value = station.get(key)
            if isinstance(value, str) and value.strip() and value.strip().casefold() != "merkez":
                names.add(value.strip())

    return sorted(names, key=len, reverse=True)


def print_tree_shape(root: ET.Element, max_depth: int = 2) -> None:
    """Print XML tag structure without dumping the full national feed."""
    print("\nXML YAPI ÖRNEĞİ (yalnızca etiket adları):")

    def walk(element: ET.Element, depth: int) -> None:
        indent = "  " * depth
        children = list(element)
        print(f"{indent}- {local_name(element.tag)} (alt öğe: {len(children)})")
        if depth < max_depth:
            for child in children[:8]:
                walk(child, depth + 1)

    walk(root, 0)


def find_station_records(root: ET.Element, station_names: list[str]) -> None:
    """Print the smallest XML subtrees that contain known Malatya names."""
    if not station_names:
        print("\nİstasyon adları yüklenemedi; yalnızca XML yapısı incelendi.")
        return

    normalized_names = [(name, normalize(name)) for name in station_names]
    matches: dict[str, tuple[int, ET.Element]] = {}

    for element in root.iter():
        children = list(element)
        if len(children) < 3:
            continue

        content = normalize(element_text(element))
        if not content:
            continue

        # Very large ancestor nodes are not station records.
        if len(content) > 12000:
            continue

        for original_name, normalized_name in normalized_names:
            if normalized_name and normalized_name in content:
                current = matches.get(original_name)
                if current is None or len(content) < current[0]:
                    matches[original_name] = (len(content), element)

    print("\nMALATYA İSTASYON/İLÇE EŞLEŞMELERİ:")
    if not matches:
        print("XML içinde istasyon kataloğundaki adlarla eşleşen kayıt bulunamadı.")
        print("Bu durum verinin olmadığı anlamına gelmez; adlandırma farklı olabilir.")
        return

    shown_elements: set[int] = set()
    for name in sorted(matches):
        _, element = matches[name]
        if id(element) in shown_elements:
            continue
        shown_elements.add(id(element))

        print(f"\nEşleşen ad: {name}")
        print(f"XML kayıt etiketi: {local_name(element.tag)}")
        if element.attrib:
            print("Öznitelikler:", element.attrib)

        fields = list(element)
        for field in fields[:35]:
            value = element_text(field)
            if not value:
                value = "<boş veya alt alanlarda>"
            print(f"  {local_name(field.tag)} = {value[:220]}")

    unmatched = [name for name in station_names if name not in matches]
    print("\nKatalogda olup XML içinde adı eşleşmeyen kayıt sayısı:", len(unmatched))
    if unmatched:
        print("Eşleşmeyen adlar:", ", ".join(unmatched[:25]))


def main() -> None:
    print("MGM SON GÖZLEM XML - SALT OKUNUR TEKNİK TEST")
    print("Kaynak:", FEED_URL)
    print("Not: Bu test hiçbir veriyi veritabanına kaydetmez.")

    try:
        response = requests.get(
            FEED_URL,
            timeout=(8, 25),
            headers={"User-Agent": "MetaCast-Malatya-observation-check/1.0"},
        )
        print("HTTP durum kodu:", response.status_code)
        print("Content-Type:", response.headers.get("Content-Type", "bilinmiyor"))
        print("Last-Modified:", response.headers.get("Last-Modified", "bildirilmedi"))
        print("İçerik uzunluğu (byte):", len(response.content))
        response.raise_for_status()
    except requests.RequestException as error:
        print("SONUÇ: MGM XML kaynağına erişilemedi.")
        print("Ayrıntı:", error)
        print("Bu bir bağlantı/erişim sonucudur; istasyonlarda gözlem olmadığı anlamına gelmez.")
        return

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as error:
        print("SONUÇ: Yanıt XML olarak çözümlenemedi.")
        print("Ayrıntı:", error)
        print("İlk 300 karakter:", response.text[:300])
        return

    print("XML kök etiketi:", local_name(root.tag))
    print("XML kök öznitelikleri:", root.attrib or "yok")
    print_tree_shape(root)
    find_station_records(root, load_station_names())

    print("\nSONUÇ: Bu çalışma yalnızca kaynak erişimini ve alan yapısını inceler.")
    print("Gözlem kalitesi, ölçüm birimleri, zaman dilimi ve veri kullanım izni ayrıca doğrulanmalıdır.")


if __name__ == "__main__":
    main()
