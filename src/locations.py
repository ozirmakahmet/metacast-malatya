"""Merkezi konum kayıt defteri.

Her konumun eğitim/tahmin için kullanacağı koordinatı ve hangi
gerçek-gözlem kaynağından (ground truth) besleneceğini tek yerden tanımlar.
Böylece hiçbir model başka bir konumun verisiyle yanlışlıkla eğitilmez.

Yalnızca MGM resmi istasyon kayıtlarında (data/mgm_malatya_stations.json)
GERÇEKTEN var olan ve canlı XML akışında (feed_staind dolu) bulunabilen
istasyonlar burada "aktif" (has_live_feed=True) olarak işaretlenmiştir.
feed_staind'i null olan veya MGM kaydı hiç bulunmayan konumlar, gerçek
veri birikene kadar eğitim dışı tutulur (sadece gösterim amaçlı kalır).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LocationConfig:
    key: str                      # dosya adlarında kullanılacak slug
    display_name: str             # ekranda gösterilecek ad
    lat: float
    lon: float
    elevation_m: float | None     # MGM kaydında doğrulanmamışsa None
    ground_truth_source: str      # "metar", "mgm", veya "none"
    metar_station_id: str | None = None
    mgm_feed_staind: str | None = None
    mgm_station_name: str | None = None
    has_live_feed: bool = False   # feed_staind MGM canlı XML'de gerçekten var mı
    nearest_active_proxy_key: str | None = None  # gerçek gözlemi olmayan konumlar için,
    # coğrafi olarak en yakın AKTİF (gerçek veri akışı olan) istasyonun anahtarı.
    # Tahmin bu istasyonun modeliyle üretilir; asla ortalama veya uydurma değer değildir.
    nearest_active_proxy_distance_km: float | None = None  # şeffaflık için: gerçek mesafe


# --- Gerçek zamanlı gözlemi olan konumlar (model eğitiminde kullanılacak) ---
ACTIVE_LOCATIONS: dict[str, LocationConfig] = {
    "erhac": LocationConfig(
        key="erhac",
        display_name="Erhaç Havalimanı (LTAT)",
        lat=38.4343,
        lon=38.0934,
        elevation_m=None,
        ground_truth_source="metar",
        metar_station_id="LTAT",
        mgm_feed_staind="LTAT",
        mgm_station_name="Erhaç Havalimanı",
        has_live_feed=True,
    ),
    "malatya_malb": LocationConfig(
        key="malatya_malb",
        display_name="Malatya (MALB)",
        lat=38.3367,
        lon=38.2173,
        elevation_m=None,
        ground_truth_source="mgm",
        mgm_feed_staind="17199",
        mgm_station_name="Malatya",
        has_live_feed=True,
    ),
    "tulga_ltao": LocationConfig(
        key="tulga_ltao",
        display_name="Malatya Tulga Havalimanı (LTAO)",
        lat=38.35,
        lon=38.25,
        elevation_m=None,
        ground_truth_source="mgm",
        mgm_feed_staind="LTAO",
        mgm_station_name="Malatya Tulga Havalimanı",
        has_live_feed=True,
    ),
    "akcadag": LocationConfig(
        key="akcadag",
        display_name="Akçadağ (Sultansuyu Tigem)",
        lat=38.3406,
        lon=38.0586,
        elevation_m=None,
        ground_truth_source="mgm",
        mgm_feed_staind="17706",
        mgm_station_name="Sultansuyu Tigem",
        has_live_feed=True,
    ),
    "arapgir": LocationConfig(
        key="arapgir",
        display_name="Arapgir",
        lat=39.0405,
        lon=38.4875,
        elevation_m=None,
        ground_truth_source="mgm",
        mgm_feed_staind="17764",
        mgm_station_name="Arapgir",
        has_live_feed=True,
    ),
    "arguvan": LocationConfig(
        key="arguvan",
        display_name="Arguvan",
        lat=38.7806,
        lon=38.2639,
        elevation_m=1170.0,
        ground_truth_source="mgm",
        mgm_feed_staind="18189",
        mgm_station_name="Arguvan",
        has_live_feed=True,
    ),
    "balaban": LocationConfig(
        key="balaban",
        display_name="Balaban",
        lat=38.4728,
        lon=37.5913,
        elevation_m=None,
        ground_truth_source="mgm",
        mgm_feed_staind="17842",
        mgm_station_name="Balaban",
        has_live_feed=True,
    ),
    "dogansehir": LocationConfig(
        key="dogansehir",
        display_name="Doğanşehir",
        lat=38.0958,
        lon=37.8873,
        elevation_m=None,
        ground_truth_source="mgm",
        mgm_feed_staind="17872",
        mgm_station_name="Doğanşehir",
        has_live_feed=True,
    ),
    "kale": LocationConfig(
        key="kale",
        display_name="Kale",
        lat=38.4073,
        lon=38.7507,
        elevation_m=None,
        ground_truth_source="mgm",
        mgm_feed_staind="17845",
        mgm_station_name="Kale",
        has_live_feed=True,
    ),
}


# --- MGM kaydı var ama canlı feed_staind boş (henüz gerçek veri akışı doğrulanmadı) ---
PENDING_LOCATIONS: dict[str, LocationConfig] = {
    "battalgazi": LocationConfig(
        key="battalgazi",
        display_name="Battalgazi (Meyvecilik Arş.)",
        lat=38.4118,
        lon=38.3864,
        elevation_m=None,
        ground_truth_source="none",
        mgm_station_name="Meyvecilik Arş. (TAGEM)",
        has_live_feed=False,
    ),
    "darende": LocationConfig(
        key="darende",
        display_name="Darende",
        lat=38.55,
        lon=37.51,
        elevation_m=None,
        ground_truth_source="none",
        mgm_station_name="Darende",
        has_live_feed=False,
    ),
    "hekimhan": LocationConfig(
        key="hekimhan",
        display_name="Hekimhan",
        lat=38.8163,
        lon=37.9329,
        elevation_m=None,
        ground_truth_source="none",
        mgm_station_name="Hekimhan",
        has_live_feed=False,
    ),
    "kuluncak": LocationConfig(
        key="kuluncak",
        display_name="Kuluncak",
        lat=38.8857,
        lon=37.6703,
        elevation_m=None,
        ground_truth_source="none",
        mgm_station_name="Kuluncak",
        has_live_feed=False,
    ),
    "puturge": LocationConfig(
        key="puturge",
        display_name="Pütürge",
        lat=38.2,
        lon=38.87,
        elevation_m=None,
        ground_truth_source="none",
        mgm_station_name="Pütürge",
        has_live_feed=False,
    ),
    "yazihan": LocationConfig(
        key="yazihan",
        display_name="Yazıhan",
        lat=38.5968,
        lon=38.1878,
        elevation_m=None,
        ground_truth_source="none",
        mgm_station_name="Yazıhan",
        has_live_feed=False,
    ),
}


# --- MGM kaydı hiç yok (gösterim amaçlı NWP-only; model eğitimine girmez) ---
DISPLAY_ONLY_LOCATIONS: dict[str, LocationConfig] = {
        "merkez_bolge": LocationConfig(
        key="merkez_bolge",
        display_name="Malatya Merkez (Hürriyet Parkı / Şehir Merkezi)",
        lat=38.3552,
        lon=38.3095,
        elevation_m=None,
        ground_truth_source="none",
        has_live_feed=False,
        # Şehir merkezinde (Hürriyet Parkı çevresi) gerçek bir MGM istasyonu yok.
        # Coğrafi olarak en yakın, canlı veri akışı doğrulanmış istasyon: Tulga
        # Havalimanı (LTAO), yaklaşık 5.2 km uzaklıkta. Tahmin bu istasyonun
        # gerçek modeliyle üretilir; iki noktanın verisi karıştırılmaz.
        nearest_active_proxy_key="tulga_ltao",
        nearest_active_proxy_distance_km=5.2,
    ),
    "yesilyurt": LocationConfig(
        key="yesilyurt",
        display_name="Yeşilyurt",
        lat=38.2950,
        lon=38.2450,
        elevation_m=None,
        ground_truth_source="none",
        has_live_feed=False,
    ),
    "doganyol": LocationConfig(
        key="doganyol",
        display_name="Doğanyol",
        lat=38.3008,
        lon=39.0267,
        elevation_m=None,
        ground_truth_source="none",
        has_live_feed=False,
    ),
}


def get_active_location(key: str) -> LocationConfig:
    """Yalnızca gerçek canlı veri akışı doğrulanmış (model eğitimine uygun) konumu döndürür."""
    if key not in ACTIVE_LOCATIONS:
        raise KeyError(
            f"'{key}' aktif/eğitilebilir konumlar arasında değil. "
            f"Mevcut aktif konumlar: {list(ACTIVE_LOCATIONS.keys())}"
        )
    return ACTIVE_LOCATIONS[key]


def all_active_location_keys() -> list[str]:
    """Model eğitiminde kullanılacak, gerçek veri akışı olan konum anahtarlarının listesi."""
    return list(ACTIVE_LOCATIONS.keys())


def get_any_location(key: str) -> LocationConfig:
    """Aktif, bekleyen veya gösterim-amaçlı fark etmeksizin herhangi bir konumu döndürür."""
    for registry in (ACTIVE_LOCATIONS, PENDING_LOCATIONS, DISPLAY_ONLY_LOCATIONS):
        if key in registry:
            return registry[key]
    raise KeyError(f"Bilinmeyen konum: {key}")


def resolve_to_active_location(key: str) -> LocationConfig:
    """Verilen konum anahtarını, gerçek model tahmini üretilebilecek AKTİF bir
    konuma çözümler. Konum zaten aktifse kendisini döndürür; değilse ve bir
    'nearest_active_proxy_key' tanımlıysa, o gerçek istasyonun konfigürasyonunu
    döndürür. Hiçbir proxy tanımlı değilse hata fırlatır (sessizce uydurma
    tahmin üretmek yerine)."""
    location = get_any_location(key)
    if location.key in ACTIVE_LOCATIONS:
        return location
    if location.nearest_active_proxy_key:
        return get_active_location(location.nearest_active_proxy_key)
    raise KeyError(
        f"'{key}' için ne gerçek veri akışı ne de tanımlı bir yakın-istasyon "
        f"proxy'si var. Bu konum için model tahmini üretilemez."
    )
