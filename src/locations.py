"""Merkezi konum kayıt defteri.

Her konumun eğitim/tahmin için kullanacağı koordinatı ve hangi
gerçek-gözlem kaynağından (ground truth) besleneceğini tek yerden tanımlar.
Böylece hiçbir model başka bir konumun verisiyle yanlışlıkla eğitilmez.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LocationConfig:
    key: str                 # dosya adlarında kullanılacak slug, örn. "erhac"
    display_name: str        # örn. "Erhaç Havalimanı (LTAT)"
    lat: float
    lon: float
    elevation_m: float
    ground_truth_source: str # "metar" veya "mgm"
    metar_station_id: str | None = None   # ground_truth_source == "metar" ise
    mgm_feed_staind: str | None = None    # ground_truth_source == "mgm" ise
    mgm_station_name: str | None = None   # feed_staind yoksa ada göre eşleştirme


LOCATIONS: dict[str, LocationConfig] = {
    "erhac": LocationConfig(
        key="erhac",
        display_name="Erhaç Havalimanı (LTAT)",
        lat=38.4312,
        lon=38.0898,
        elevation_m=862.0,
        ground_truth_source="metar",
        metar_station_id="LTAT",
    ),
    "merkez": LocationConfig(
        key="merkez",
        display_name="Malatya Merkez (Battalgazi / Yeşilyurt)",
        lat=38.3552,
        lon=38.3095,
        elevation_m=950.0,
        ground_truth_source="mgm",
        mgm_station_name="BATTALGAZİ",  # en yakın doğrulanmış MGM istasyonu; netleştirilecek
    ),
    "akcadag": LocationConfig(
        key="akcadag",
        display_name="Akçadağ",
        lat=38.3389,
        lon=37.9681,
        elevation_m=1065.0,
        ground_truth_source="mgm",
        mgm_station_name="AKÇADAĞ",
    ),
    "arapgir": LocationConfig(
        key="arapgir",
        display_name="Arapgir",
        lat=39.0414,
        lon=38.4936,
        elevation_m=1210.0,
        ground_truth_source="mgm",
        mgm_station_name="ARAPGİR",
    ),
    "arguvan": LocationConfig(
        key="arguvan",
        display_name="Arguvan",
        lat=38.7819,
        lon=38.2636,
        elevation_m=1140.0,
        ground_truth_source="mgm",
        mgm_station_name="ARGUVAN",
    ),
    "battalgazi": LocationConfig(
        key="battalgazi",
        display_name="Battalgazi",
        lat=38.4215,
        lon=38.3650,
        elevation_m=885.0,
        ground_truth_source="mgm",
        mgm_station_name="BATTALGAZİ",
    ),
    "darende": LocationConfig(
        key="darende",
        display_name="Darende",
        lat=38.5469,
        lon=37.5086,
        elevation_m=1045.0,
        ground_truth_source="mgm",
        mgm_station_name="DARENDE",
    ),
    "dogansehir": LocationConfig(
        key="dogansehir",
        display_name="Doğanşehir",
        lat=38.0942,
        lon=37.8825,
        elevation_m=1245.0,
        ground_truth_source="mgm",
        mgm_station_name="DOĞANŞEHİR",
    ),
    "doganyol": LocationConfig(
        key="doganyol",
        display_name="Doğanyol",
        lat=38.3008,
        lon=39.0267,
        elevation_m=965.0,
        ground_truth_source="mgm",
        mgm_station_name="DOĞANYOL",
    ),
    "hekimhan": LocationConfig(
        key="hekimhan",
        display_name="Hekimhan",
        lat=38.8172,
        lon=37.9317,
        elevation_m=1090.0,
        ground_truth_source="mgm",
        mgm_station_name="HEKİMHAN",
    ),
    "kale": LocationConfig(
        key="kale",
        display_name="Kale",
        lat=38.4064,
        lon=38.7653,
        elevation_m=745.0,
        ground_truth_source="mgm",
        mgm_station_name="KALE",
    ),
    "kuluncak": LocationConfig(
        key="kuluncak",
        display_name="Kuluncak",
        lat=38.8806,
        lon=37.6683,
        elevation_m=1295.0,
        ground_truth_source="mgm",
        mgm_station_name="KULUNCAK",
    ),
    "puturge": LocationConfig(
        key="puturge",
        display_name="Pütürge",
        lat=38.1967,
        lon=38.8719,
        elevation_m=1265.0,
        ground_truth_source="mgm",
        mgm_station_name="PÜTÜRGE",
    ),
    "yazihan": LocationConfig(
        key="yazihan",
        display_name="Yazıhan",
        lat=38.5947,
        lon=38.1872,
        elevation_m=890.0,
        ground_truth_source="mgm",
        mgm_station_name="YAZIHAN",
    ),
    "yesilyurt": LocationConfig(
        key="yesilyurt",
        display_name="Yeşilyurt",
        lat=38.2950,
        lon=38.2450,
        elevation_m=1015.0,
        ground_truth_source="mgm",
        mgm_station_name="YEŞİLYURT",
    ),
}


def get_location(key: str) -> LocationConfig:
    if key not in LOCATIONS:
        raise KeyError(f"Bilinmeyen konum: {key}")
    return LOCATIONS[key]


def all_location_keys() -> list[str]:
    return list(LOCATIONS.keys())
