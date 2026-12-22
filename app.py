import json
import math
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

# ==============================================================================
# 📍 METACAST ÇİFT NOKTA KOORDİNAT MİMARİSİ
# ==============================================================================
LAT_MERKEZ = 38.3552
LON_MERKEZ = 38.3095

LAT_ERHAC = 38.4350
LON_ERHAC = 38.0910
TR_TZ = timezone(timedelta(hours=3))


def qnh_to_station_hpa(qnh_hpa, elev_m=862.0):
    """Deniz seviyesine indirgenmiş METAR QNH basıncını istasyon rakımına (hPa) dönüştürür."""
    if qnh_hpa is None:
        return None
    return round(float(qnh_hpa) * ((1.0 - (0.0065 * float(elev_m)) / 288.15) ** 5.255), 1)


MALATYA_DISTRICTS = {
    "Malatya Merkez (Battalgazi / Yeşilyurt)": {"lat": 38.3552, "lon": 38.3095, "elev": 950, "tag": "merkez", "profile": "Çanak & Merkez Havza"},
    "Akçadağ": {"lat": 38.3389, "lon": 37.9681, "elev": 1065, "tag": "akcadag", "profile": "Batı Platosu & Levent Vadisi"},
    "Arapgir": {"lat": 39.0414, "lon": 38.4936, "elev": 1210, "tag": "arapgir", "profile": "Kuzey Yüksek Plato & Sert Kış"},
    "Arguvan": {"lat": 38.7819, "lon": 38.2636, "elev": 1140, "tag": "arguvan", "profile": "Kuzey Rüzgâr Koridoru"},
    "Battalgazi": {"lat": 38.4215, "lon": 38.3650, "elev": 885, "tag": "battalgazi", "profile": "Ova Tabanı & Enverziyon Çukuru"},
    "Darende": {"lat": 38.5469, "lon": 37.5086, "elev": 1045, "tag": "darende", "profile": "Tohma Kanyonu & Batı Geçidi"},
    "Doğanşehir": {"lat": 38.0942, "lon": 37.8825, "elev": 1245, "tag": "dogansehir", "profile": "Sürgü Boğazı & Yüksek Kar Kuşağı"},
    "Doğanyol": {"lat": 38.3008, "lon": 39.0267, "elev": 965, "tag": "doganyol", "profile": "Fırat Vadisi & Güneydoğu Eşiği"},
    "Hekimhan": {"lat": 38.8172, "lon": 37.9317, "elev": 1090, "tag": "hekimhan", "profile": "Kuzeybatı Dağ Geçidi"},
    "Kale": {"lat": 38.4064, "lon": 38.7653, "elev": 745, "tag": "kale", "profile": "Karakaya Baraj Kıyısı & Ilıman Mikroiklim"},
    "Kuluncak": {"lat": 38.8806, "lon": 37.6683, "elev": 1295, "tag": "kuluncak", "profile": "Yüksek Yayla & Erken Ayaz Kuşağı"},
    "Pütürge": {"lat": 38.1967, "lon": 38.8719, "elev": 1265, "tag": "puturge", "profile": "Kubbe Dağı & Güneydoğu Toros Yamacı"},
    "Yazıhan": {"lat": 38.5947, "lon": 38.1872, "elev": 890, "tag": "yazihan", "profile": "Kuzey Ovası & Açık Rüzgâr Hattı"},
    "Yeşilyurt": {"lat": 38.2950, "lon": 38.2450, "elev": 1015, "tag": "yesilyurt", "profile": "Beydağı Eteği & Termal Kemer"},
}


def _parse_mgm_float(fields: dict, candidate_keys: tuple):
    """MGM XML alanlarından sayısal değeri okur; -99/-9999 eksik sensör kodlarını eler."""
    if not isinstance(fields, dict):
        return None
    for k in candidate_keys:
        if k in fields and fields[k] is not None:
            raw_val = str(fields[k]).strip().replace(",", ".")
            if not raw_val or raw_val in ("-", "None", "null", "NA"):
                continue
            try:
                val = float(raw_val)
                if math.isfinite(val) and -90.0 < val < 900.0:
                    return val
            except ValueError:
                continue
    return None


@st.cache_data(ttl=120)
def load_mgm_stations_and_observations():
    """
    data/mgm_malatya_stations.json (koordinat denetimi) ile
    data/metacast_logs.db -> mgm_raw_observations (24 istasyon canlı XML akışı)
    verilerini birleştirir. Doğrulanmamış istasyonlar için sahte koordinat üretmez.
    """
    import json

    verified_stations = {}
    station_meta_by_feed = {}
    station_meta_by_name = {}

    stations_json_path = os.path.join("data", "mgm_malatya_stations.json")
    if os.path.exists(stations_json_path):
        try:
            with open(stations_json_path, "r", encoding="utf-8") as f:
                sdata = json.load(f)
            for st_item in sdata.get("stations", []):
                feed_id = str(st_item.get("feed_staind") or "").strip()
                st_name = str(st_item.get("station_name") or "").strip()
                if feed_id:
                    station_meta_by_feed[feed_id] = st_item
                if st_name:
                    station_meta_by_name[st_name.upper()] = st_item

                lat = st_item.get("latitude")
                lon = st_item.get("longitude")
                if lat is not None and lon is not None:
                    elev_val = st_item.get("elevation_m")
                    district_name = st_item.get("district") or "Malatya"
                    st_num = st_item.get("station_number") or feed_id
                    icao_code = st_item.get("icao")
                    code_badge = f"{icao_code} / {st_num}" if icao_code else f"MGM {st_num}"
                    label = f"📡 MGM İstasyonu • {st_name} ({district_name})"
                    verified_stations[label] = {
                        "lat": float(lat),
                        "lon": float(lon),
                        "elev": int(round(float(elev_val))) if elev_val is not None else None,
                        "tag": f"mgm_{st_num}",
                        "profile": f"{code_badge} • {st_item.get('coordinate_status', 'Doğrulanmış Konum')}",
                        "district": district_name,
                        "station_name": st_name,
                        "station_number": str(st_num),
                        "feed_staind": feed_id,
                        "coordinate_status": st_item.get("coordinate_status", "verified"),
                        "live_obs": None,
                    }
        except Exception:
            pass

    all_live_rows = []
    db_path = os.path.join("data", "metacast_logs.db")
    if os.path.exists(db_path):
        try:
            uri = f"file:{os.path.abspath(db_path)}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=5)
            cur = conn.cursor()
            cur.execute("""
                SELECT m.station_key, m.feed_staind, m.district_raw, m.station_name_raw,
                       m.rasat_t_raw, m.captured_at_utc, m.raw_fields_json
                FROM mgm_raw_observations m
                INNER JOIN (
                    SELECT station_key, MAX(id) AS max_id
                    FROM mgm_raw_observations
                    GROUP BY station_key
                ) latest ON m.id = latest.max_id
                ORDER BY m.district_raw ASC, m.station_name_raw ASC
            """)
            rows = cur.fetchall()
            conn.close()

            for r in rows:
                st_key, feed_id, dist_raw, name_raw, rasat_t, cap_utc, raw_json_str = r
                try:
                    fields = json.loads(raw_json_str) if raw_json_str else {}
                except Exception:
                    fields = {}

                obs_summary = {
                    "station_key": st_key,
                    "feed_staind": str(feed_id or "").strip(),
                    "district": str(dist_raw or "").strip(),
                    "station_name": str(name_raw or "").strip(),
                    "rasat_time": str(rasat_t or cap_utc or "").strip(),
                    "temp": _parse_mgm_float(fields, ("sicaklik", "Sicaklik", "temp")),
                    "humidity": _parse_mgm_float(fields, ("nem", "Nem", "humidity")),
                    "wind_kmh": _parse_mgm_float(fields, ("ruzgarHiz", "RuzgarHiz", "wind_speed")),
                    "precip_now": _parse_mgm_float(fields, ("yagis00Now", "yagis1Saat", "yagis24Saat")),
                    "coordinate_status": "unverified",
                    "lat": None,
                    "lon": None,
                    "elev": None,
                }

                meta = station_meta_by_feed.get(obs_summary["feed_staind"]) or station_meta_by_name.get(obs_summary["station_name"].upper())
                if meta and meta.get("latitude") is not None and meta.get("longitude") is not None:
                    obs_summary["coordinate_status"] = meta.get("coordinate_status", "verified")
                    obs_summary["lat"] = float(meta["latitude"])
                    obs_summary["lon"] = float(meta["longitude"])
                    obs_summary["elev"] = meta.get("elevation_m")

                all_live_rows.append(obs_summary)

                for v_label, v_info in verified_stations.items():
                    if (
                        (obs_summary["feed_staind"] and v_info["feed_staind"] == obs_summary["feed_staind"])
                        or (obs_summary["station_name"].upper() == v_info["station_name"].upper())
                    ):
                        v_info["live_obs"] = obs_summary
        except Exception:
            pass

    return verified_stations, all_live_rows
    


@st.cache_data(ttl=3600)
def analyze_micro_topography(lat: float, lon: float, reverse_geocode: bool = True):
    """
    Konumun rakımını Open-Meteo Elevation API üzerinden alır ve çevresindeki
    8 noktayla karşılaştırarak TPI (Topographic Position Index) hesaplar.

    TPI, konumun kendi rakımı ile çevresindeki noktaların ortalama rakımı
    arasındaki farktır. Negatif TPI vadi/çukur, pozitif TPI tepe/sırt
    anlamına gelir. Bu sınıflandırma şu an yalnızca BİLGİLENDİRME amaçlıdır:
    sıcaklık/rüzgâr tahminine sayısal bir düzeltme uygulanmaz (temp_offset=0.0,
    wind_mult=1.0), çünkü bu düzeltmeyi güvenilir biçimde kalibre edecek kadar
    geçmiş gözlem verisi henüz birikmemiştir. Bunun yerine kullanıcıya, arazi
    tipi nedeniyle gerçek değerin bölgesel tahminden sapabileceği şeffafça
    bildirilir (transparency_note).
    """
    d_lat = 0.011
    d_lon = 0.014

    lats = [
        lat, lat + d_lat, lat + d_lat, lat,
        lat - d_lat, lat - d_lat, lat - d_lat,
        lat, lat + d_lat
    ]
    lons = [
        lon, lon, lon + d_lon, lon + d_lon,
        lon + d_lon, lon, lon - d_lon,
        lon - d_lon, lon - d_lon
    ]

    center_elev = None
    elevation_status = "unavailable"
    tpi_value = None
    terrain_type = "unknown"
    terrain_label = "Topoğrafya sınıflandırması yapılmadı"
    transparency_note = None

    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={
                "latitude": ",".join(f"{x:.5f}" for x in lats),
                "longitude": ",".join(f"{x:.5f}" for x in lons),
            },
            timeout=8,
        )

        if r.status_code == 200:
            res_elev = r.json().get("elevation", [])

            if isinstance(res_elev, list) and len(res_elev) == 9:
                valid_elevations = [
                    float(e) for e in res_elev
                    if e is not None and np.isfinite(float(e))
                ]

                if len(valid_elevations) == 9:
                    center_elev = int(round(valid_elevations[0]))
                    elevation_status = "ok"

                    surrounding_mean = sum(valid_elevations[1:]) / 8.0
                    tpi_value = round(valid_elevations[0] - surrounding_mean, 1)

                    if tpi_value <= -40.0:
                        terrain_type = "vadi_tabani"
                        terrain_label = f"🏞️ Vadi Tabanı (çevresine göre {abs(tpi_value):.0f} m alçakta)"
                        transparency_note = (
                            "📍 Bulunduğunuz nokta derin bir vadi tabanında. Bölgesel tahmin "
                            "size en yakın gerçek istasyona dayanır; vadilerde gece soğuması "
                            "ve nem birikimi nedeniyle gerçek sıcaklık ve rüzgâr, bu tahminden "
                            "belirgin ölçüde farklı (genelde daha soğuk ve daha az rüzgârlı) "
                            "olabilir. Bu fark için henüz sayısal bir düzeltme uygulanmıyor."
                        )
                    elif tpi_value <= -15.0:
                        terrain_type = "coukur"
                        terrain_label = f"🕳️ Çukur/Alçak Alan (çevresine göre {abs(tpi_value):.0f} m alçakta)"
                        transparency_note = (
                            "📍 Bulunduğunuz nokta çevresine göre alçak bir alanda. Gerçek "
                            "sıcaklık ve rüzgâr, bölgesel tahminden hafifçe farklı olabilir."
                        )
                    elif tpi_value < 15.0:
                        terrain_type = "duzluk"
                        terrain_label = "➖ Düzlük / Ova (belirgin yükseklik farkı yok)"
                        transparency_note = None
                    elif tpi_value < 40.0:
                        terrain_type = "yamac_sirt"
                        terrain_label = f"⛰️ Yamaç/Sırt (çevresine göre {tpi_value:.0f} m yüksekte)"
                        transparency_note = (
                            "📍 Bulunduğunuz nokta çevresine göre yüksek bir yamaç/sırt üzerinde. "
                            "Gerçek rüzgâr ve sıcaklık, bölgesel tahminden hafifçe farklı olabilir."
                        )
                    else:
                        terrain_type = "tepe_zirve"
                        terrain_label = f"🏔️ Tepe/Zirve (çevresine göre {tpi_value:.0f} m yüksekte)"
                        transparency_note = (
                            "📍 Bulunduğunuz nokta belirgin bir tepe/zirve üzerinde. Bölgesel "
                            "tahmin size en yakın gerçek istasyona dayanır; yükseklerde rüzgâr "
                            "genelde daha kuvvetli, sıcaklık ise daha düşük olabilir. Bu fark "
                            "için henüz sayısal bir düzeltme uygulanmıyor."
                        )

    except Exception:
        pass

    place_title = "GPS Konumu"

    if reverse_geocode:
        try:
            geo_r = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={
                    "format": "json",
                    "lat": f"{lat:.5f}",
                    "lon": f"{lon:.5f}",
                    "zoom": 14,
                    "accept-language": "tr",
                },
                headers={"User-Agent": "MetaCastMalatya/2.0"},
                timeout=5,
            )

            if geo_r.status_code == 200:
                addr = geo_r.json().get("address", {})
                district = (
                    addr.get("town")
                    or addr.get("county")
                    or addr.get("city_district")
                    or addr.get("province")
                    or ""
                )
                village = (
                    addr.get("village")
                    or addr.get("suburb")
                    or addr.get("neighbourhood")
                    or addr.get("hamlet")
                    or ""
                )

                parts = [p for p in [district, village] if p]

                if parts:
                    place_title = " • ".join(parts)

        except Exception:
            pass

    return {
        "elev": center_elev,
        "tpi": tpi_value,
        "terrain_type": terrain_type,
        "terrain_label": terrain_label,
        "temp_offset": 0.0,
        "wind_mult": 1.0,
        "frost_boost": False,
        "elevation_status": elevation_status,
        "place_title": place_title,
        "transparency_note": transparency_note,
    }



@st.cache_data(ttl=1800)
def geocode_place_turkey(query_text: str):
    """Okul, köy, mahalle veya ilçe adını Malatya öncelikli koordinata çevirir."""
    if not query_text or not query_text.strip():
        return None
    q = query_text.strip()
    q_search = f"{q}, Malatya, Türkiye" if "malatya" not in q.lower() else f"{q}, Türkiye"
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": q_search, "format": "json", "limit": 1, "accept-language": "tr"},
            headers={"User-Agent": "MetaCastRouteAI/2.0"},
            timeout=6,
        )
        if r.status_code == 200 and len(r.json()) > 0:
            item = r.json()[0]
            return {
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "display_name": item.get("display_name", query_text).split(", Türkiye")[0],
            }
        r2 = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query_text.strip(), "format": "json", "limit": 1, "accept-language": "tr"},
            headers={"User-Agent": "MetaCastRouteAI/2.0"},
            timeout=6,
        )
        if r2.status_code == 200 and len(r2.json()) > 0:
            item = r2.json()[0]
            return {
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "display_name": item.get("display_name", query_text).split(", Türkiye")[0],
            }
    except Exception:
        pass
    return None


@st.cache_data(ttl=900)
def analyze_route_weather_4d(start_lat: float, start_lon: float, end_lat: float, end_lon: float, depart_dt: datetime):
    """OSRM ile karayolu güzergâhını 8 kontrol noktasına böler ve hava/arazi risklerini hesaplar."""
    route_coords = [(start_lat, start_lon), (end_lat, end_lon)]
    total_dist_km = 0.0
    total_dur_min = 45.0

    try:
        osrm_url = f"https://router.project-osrm.org/route/v1/driving/{start_lon:.5f},{start_lat:.5f};{end_lon:.5f},{end_lat:.5f}?overview=full&geometries=geojson"
        r = requests.get(osrm_url, timeout=8)
        if r.status_code == 200:
            data = r.json()
            if data.get("routes"):
                rt = data["routes"][0]
                total_dist_km = round(float(rt["distance"]) / 1000.0, 1)
                total_dur_min = max(5.0, round(float(rt["duration"]) / 60.0, 0))
                raw_coords = rt["geometry"]["coordinates"]
                route_coords = [(float(c[1]), float(c[0])) for c in raw_coords]
    except Exception:
        dlat = np.radians(end_lat - start_lat)
        dlon = np.radians(end_lon - start_lon)
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(start_lat)) * np.cos(np.radians(end_lat)) * np.sin(dlon / 2) ** 2
        total_dist_km = round(6371.0 * 2 * np.arcsin(np.sqrt(a)) * 1.35, 1)
        total_dur_min = max(10.0, round((total_dist_km / 55.0) * 60.0, 0))

    n_pts = 8
    if len(route_coords) >= n_pts:
        idxs = np.linspace(0, len(route_coords) - 1, n_pts, dtype=int)
        waypoints = [route_coords[i] for i in idxs]
    else:
        waypoints = [
            (
                start_lat + (end_lat - start_lat) * (i / (n_pts - 1)),
                start_lon + (end_lon - start_lon) * (i / (n_pts - 1)),
            )
            for i in range(n_pts)
        ]

    lat_str = ",".join(f"{p[0]:.5f}" for p in waypoints)
    lon_str = ",".join(f"{p[1]:.5f}" for p in waypoints)
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat_str}&longitude={lon_str}"
        f"&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,snowfall,wind_speed_10m,wind_gusts_10m,weather_code"
        f"&timezone=Europe%2FIstanbul&forecast_days=2"
    )
    w_resp = []
    try:
        raw_w = requests.get(weather_url, timeout=10).json()
        w_resp = [raw_w] if isinstance(raw_w, dict) else (raw_w if isinstance(raw_w, list) else [])
    except Exception:
        w_resp = []

    segments = []
    for i, (w_lat, w_lon) in enumerate(waypoints):
        frac = i / (n_pts - 1)
        eta_min = int(round(total_dur_min * frac))
        km_mark = round(total_dist_km * frac, 1)
        eta_dt = depart_dt + timedelta(minutes=eta_min)

        topo = analyze_micro_topography(w_lat, w_lon, reverse_geocode=(i in (0, n_pts - 1)))
        elev = topo["elev"]

        item = w_resp[i] if i < len(w_resp) else (w_resp[0] if w_resp else {})
        hourly = item.get("hourly", {})
        times = hourly.get("time", [])
        target_hour_str = eta_dt.strftime("%Y-%m-%dT%H:00")
        h_idx = times.index(target_hour_str) if target_hour_str in times else max(0, len(times) - 1)

        def _safe_val(key, default_v):
            arr = hourly.get(key, [])
            if arr and len(arr) > h_idx and arr[h_idx] is not None:
                return float(arr[h_idx])
            return float(default_v)

        raw_t = _safe_val("temperature_2m", 2.0) + topo["temp_offset"]
        rh = _safe_val("relative_humidity_2m", 70.0)
        dew = _safe_val("dew_point_2m", raw_t - 3.0)
        precip = _safe_val("precipitation", 0.0)
        snow = _safe_val("snowfall", 0.0)
        gust = _safe_val("wind_gusts_10m", 20.0) * topo["wind_mult"]

        risks = []
        risk_level = 0

        if snow >= 0.3 or (precip >= 0.4 and raw_t <= 0.8):
            risks.append("❄️ Yoğun Kar / Tipi")
            risk_level = 2
        elif precip >= 0.2 and raw_t <= 2.2:
            risks.append("🌨️ Karla Karışık Yağmur")
            risk_level = max(risk_level, 1)
        elif precip >= 0.3:
            risks.append("🌧️ Yağmurlu Zemin")
            risk_level = max(risk_level, 1)

        if raw_t <= 1.0 and (rh >= 80 or precip > 0):
            risks.append("🧊 Gizli Buzlanma (Kara Buz)")
            risk_level = 2

        if gust >= 50.0:
            risks.append("💨 Geçit Yan Rüzgâr Savrulması")
            risk_level = max(risk_level, 2 if gust >= 55 else 1)

        if (raw_t - dew) <= 1.4:
            risks.append("🌫️ Vadi Sisi / Düşük Görüş")
            risk_level = max(risk_level, 1)

        if not risks:
            risks.append("✅ Yol Zemini Açık")

        place_short = topo["place_title"].split("•")[-1].strip() if topo["place_title"] != "GPS Konumu" else f"{km_mark}. km"
        segments.append({
            "step": i + 1,
            "lat": w_lat,
            "lon": w_lon,
            "km": km_mark,
            "eta_min": eta_min,
            "eta_time": eta_dt.strftime("%H:%M"),
            "place": place_short,
            "elev": elev,
            "terrain": topo["terrain_label"],
            "temp": round(raw_t, 1),
            "precip": round(precip, 1),
            "snow": round(snow, 1),
            "gust": round(gust, 0),
            "risks": risks,
            "risk_level": risk_level,
        })

    return {
        "route_coords": route_coords,
        "total_dist_km": total_dist_km,
        "total_dur_min": int(total_dur_min),
        "segments": segments,
    }


@st.cache_data(ttl=86400)
def load_rainviewer_universal_blue_palette():
    """
    RainViewer'ın yayımladığı resmî Universal Blue RGBA renk tablosunu
    yükler ve renkleri dBZ değerleriyle eşleştirir.
    """
    import csv

    palette_url = (
        "https://www.rainviewer.com/files/"
        "rainviewer_api_colors_table.csv"
    )

    response = requests.get(palette_url, timeout=10)
    response.raise_for_status()

    rows = csv.reader(response.text.splitlines())
    header = next(rows)

    color_index = header.index("Universal Blue")
    palette = {}
    previous_dbz = None

    for row in rows:
        if len(row) <= color_index:
            continue

        dbz = int(float(row[0]))

        # CSV'de yağmur tablosundan kar tablosuna geçişi durdur.
        if previous_dbz is not None and dbz < previous_dbz:
            break

        previous_dbz = dbz

        color_hex = row[color_index].strip().lstrip("#")

        if len(color_hex) != 8:
            continue

        if color_hex == "00000000":
            continue

        rgba = tuple(
            int(color_hex[i:i + 2], 16)
            for i in (0, 2, 4, 6)
        )

        palette[rgba] = dbz

    if not palette:
        raise ValueError("RainViewer renk tablosu çözümlenemedi.")

    return palette


@st.cache_data(ttl=60)
def analyze_live_radar_echo_malatya(lat: float, lon: float):
    """
    RainViewer radar verisini RGBA piksel değerlerinden çözümler.

    Sadece radar yansıtırlığını (dBZ) inceler.
    Yağış miktarı, yağış türü, cephe veya konvektif hücre
    teşhisi üretmez.
    """

    from io import BytesIO
    from PIL import Image

    try:
        # Koordinat kontrolü
        if not (
            math.isfinite(lat)
            and math.isfinite(lon)
            and -90 <= lat <= 90
            and -180 <= lon <= 180
        ):
            raise ValueError("Geçersiz koordinat.")

        # 1. Radar kare bilgilerini al
        metadata_url = (
            "https://api.rainviewer.com/public/weather-maps.json"
        )

        response = requests.get(metadata_url, timeout=10)
        response.raise_for_status()

        rv = response.json()

        frames = rv.get("radar", {}).get("past", [])
        host = rv.get("host")

        if not frames or not host:
            return {
                "active": False,
                "status": "unknown",
                "summary": "Radar kare bilgisi mevcut değil.",
                "echo_type": "unclassified",
                "trend": "unknown",
            }

        frame = frames[-1]

        if "path" not in frame or "time" not in frame:
            raise ValueError("Radar kare metadata bilgisi eksik.")

        frame_time = datetime.fromtimestamp(
            int(frame["time"]),
            tz=TR_TZ
        )

        frame_time_str = frame_time.strftime("%Y-%m-%d %H:%M")

        # Bu zaman, RainViewer'ın kare üretim zamanıdır;
        # kesin radar ölçüm zamanı olduğu varsayılmaz.

        # 2. Resmî renk tablosunu yükle
        palette = load_rainviewer_universal_blue_palette()

        # 3. Koordinat merkezli radar karosunu indir
        zoom = 7
        tile_size = 256

        radar_url = (
            f"{host}{frame['path']}/"
            f"{tile_size}/{zoom}/"
            f"{lat:.5f}/{lon:.5f}/2/0_0.png"
        )

        radar_response = requests.get(
            radar_url,
            timeout=10
        )
        radar_response.raise_for_status()

        radar_image = Image.open(
            BytesIO(radar_response.content)
        ).convert("RGBA")

        radar_array = np.asarray(radar_image)

        if radar_array.shape != (256, 256, 4):
            raise ValueError("Radar görüntüsü beklenen boyutta değil.")

        # 4. Radar kapsama katmanını indir
        coverage_url = (
            f"{host}/v2/coverage/0/"
            f"{tile_size}/{zoom}/"
            f"{lat:.5f}/{lon:.5f}/0/0_0.png"
        )

        coverage_response = requests.get(
            coverage_url,
            timeout=10
        )
        coverage_response.raise_for_status()

        coverage_image = Image.open(
            BytesIO(coverage_response.content)
        ).convert("RGBA")

        coverage_array = np.asarray(coverage_image)

        if coverage_array.shape != (256, 256, 4):
            raise ValueError("Radar kapsama görüntüsü hatalı.")

        # RainViewer dokümantasyonuna göre:
        # Şeffaf alan = radar kapsaması mevcut
        # Siyah alan = radar kapsaması mevcut değil
        coverage_mask = coverage_array[:, :, 3] == 0

        # 5. Yaklaşık 12-15 km çevredeki alanı seç
        center_x = 128
        center_y = 128
        radius_px = 12

        yy, xx = np.ogrid[:256, :256]

        area_mask = (
            (xx - center_x) ** 2
            + (yy - center_y) ** 2
        ) <= radius_px ** 2

        # Merkez noktasında kapsama yoksa
        # çevredeki verilerle merkez için teşhis üretme.
        if not coverage_mask[center_y, center_x]:
            return {
                "active": False,
                "status": "no_coverage",
                "summary": (
                    f"{frame_time_str} radar karesinde "
                    "hedef koordinatta radar kapsaması bulunmuyor."
                ),
                "echo_type": "unclassified",
                "trend": "unknown",
                "source": "RainViewer",
            }

        valid_area = area_mask & coverage_mask

        valid_count = int(np.count_nonzero(valid_area))
        total_count = int(np.count_nonzero(area_mask))

        if valid_count < total_count * 0.50:
            return {
                "active": False,
                "status": "insufficient_coverage",
                "summary": (
                    "İncelenen çevrenin yeterli bölümünde "
                    "radar kapsaması bulunmadığından "
                    "yansıtırlık değerlendirmesi yapılamadı."
                ),
                "echo_type": "unclassified",
                "trend": "unknown",
                "source": "RainViewer",
            }

        # 6. Radar görüntüsündeki gerçek RGBA renklerini çöz
        radar_alpha = radar_array[:, :, 3]

        echo_mask = (
            valid_area
            & (radar_alpha > 0)
        )

        echo_pixels = radar_array[echo_mask]

        if echo_pixels.size == 0:
            return {
                "active": False,
                "status": "no_echo",
                "summary": (
                    f"{frame_time_str} tarihli radar karesinde "
                    "incelenen ve kapsama bulunan alanda "
                    "renk kodlu radar yansıtırlık ekosu saptanmadı."
                ),
                "echo_type": "unclassified",
                "trend": "unknown",
                "coverage_pixels": valid_count,
                "source": "RainViewer",
            }

        # Renkleri tam eşleşmeyle çöz.
        # Yaklaşık renk eşleştirmesi yapılmaz.
        unique_colors, color_counts = np.unique(
            echo_pixels,
            axis=0,
            return_counts=True
        )

        dbz_values = []
        unmatched_pixels = 0

        for color, count in zip(unique_colors, color_counts):

            rgba = tuple(int(v) for v in color)

            dbz = palette.get(rgba)

            if dbz is None:
                unmatched_pixels += int(count)
            else:
                dbz_values.extend([dbz] * int(count))

        # Tanınmayan renkler varsa sonucu zorlamayalım.
        if unmatched_pixels > 0:
            return {
                "active": False,
                "status": "unknown",
                "summary": (
                    "Radar görüntüsünde renk tablosuyla "
                    "eşleştirilemeyen pikseller bulundu. "
                    "Güvenilir dBZ sonucu üretilemedi."
                ),
                "echo_type": "unclassified",
                "trend": "unknown",
                "source": "RainViewer",
            }

        if not dbz_values:
            return {
                "active": False,
                "status": "unknown",
                "summary": "Radar yansıtırlık değerleri çözümlenemedi.",
                "echo_type": "unclassified",
                "trend": "unknown",
                "source": "RainViewer",
            }

        # 7. Yansıtırlık istatistikleri
        dbz_array = np.asarray(dbz_values, dtype=float)

        max_dbz = float(np.max(dbz_array))
        mean_dbz = float(np.mean(dbz_array))
        median_dbz = float(np.median(dbz_array))

        echo_pixel_count = int(len(dbz_array))

        echo_area_percent = round(
            100.0 * echo_pixel_count / valid_count,
            2
        )

        return {
            "active": True,
            "status": "echo_detected",
            "time": frame_time_str,
            "summary": (
                f"{frame_time_str} üretim zamanlı RainViewer "
                f"radar karesinde incelenen alanda "
                f"yansıtırlık ekosu saptandı. "
                f"Maksimum: {max_dbz:.0f} dBZ, "
                f"ortalama: {mean_dbz:.1f} dBZ."
            ),
            "echo_type": "unclassified",
            "trend": "unknown",
            "max_dbz": round(max_dbz, 1),
            "mean_dbz": round(mean_dbz, 1),
            "median_dbz": round(median_dbz, 1),
            "echo_pixels": echo_pixel_count,
            "echo_area_percent": echo_area_percent,
            "coverage_pixels": valid_count,
            "source": "RainViewer",
        }

    except Exception as exc:

        return {
            "active": False,
            "status": "unknown",
            "summary": (
            "Radar analizi yapılamadı. "
            f"Hata türü: {type(exc).__name__}"
            ),
            "echo_type": "unclassified",
            "trend": "unknown",
            "source": "RainViewer",
        }


@st.cache_data(ttl=300)
def analyze_radar_nowcast(lat: float, lon: float):
    """
    RainViewer'ın sağladığı SON BİRKAÇ radar karesini (genelde ~10 dakika
    aralıklı) karşılaştırarak yağış kütlesinin GERÇEK hareket yönünü, hızını
    ve şiddet eğilimini ölçer. Tek bir karenin anlık durumuna bakmaz;
    piksel-tabanlı ağırlık merkezi takibiyle hesaplanan bir ölçümdür.

    Hiçbir sabit katsayı veya varsayım kullanılmaz: yön/hız doğrudan ardışık
    karelerin gerçek piksel konumlarından, zaman damgalarından ve tile
    coğrafyasından hesaplanır. Yetersiz veri varsa (az kare, zayıf kapsama,
    tutarsız hareket) sistem bunu açıkça "düşük güven" olarak işaretler.
    """
    from io import BytesIO
    from PIL import Image

    try:
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Geçersiz koordinat.")

        metadata_url = "https://api.rainviewer.com/public/weather-maps.json"
        meta_resp = requests.get(metadata_url, timeout=10)
        meta_resp.raise_for_status()
        rv = meta_resp.json()

        frames_meta = rv.get("radar", {}).get("past", [])
        host = rv.get("host")
        if not frames_meta or not host:
            return {"status": "no_metadata", "confidence": "yok", "summary": "Radar kare bilgisi mevcut değil."}

        frames_meta = frames_meta[-6:]
        palette = load_rainviewer_universal_blue_palette()

        zoom = 7
        tile_size = 256
        center_x, center_y = 128, 128
        radius_px = 12
        yy, xx = np.ogrid[:256, :256]
        area_mask = ((xx - center_x) ** 2 + (yy - center_y) ** 2) <= radius_px ** 2

        frame_samples = []
        for frame in frames_meta:
            if "path" not in frame or "time" not in frame:
                continue
            try:
                radar_url = f"{host}{frame['path']}/{tile_size}/{zoom}/{lat:.5f}/{lon:.5f}/2/0_0.png"
                coverage_url = f"{host}/v2/coverage/0/{tile_size}/{zoom}/{lat:.5f}/{lon:.5f}/0/0_0.png"

                radar_r = requests.get(radar_url, timeout=8)
                radar_r.raise_for_status()
                radar_arr = np.asarray(Image.open(BytesIO(radar_r.content)).convert("RGBA"))
                if radar_arr.shape != (256, 256, 4):
                    continue

                cov_r = requests.get(coverage_url, timeout=8)
                cov_r.raise_for_status()
                cov_arr = np.asarray(Image.open(BytesIO(cov_r.content)).convert("RGBA"))
                if cov_arr.shape != (256, 256, 4):
                    continue
                coverage_mask = cov_arr[:, :, 3] == 0

                valid_area = area_mask & coverage_mask
                if np.count_nonzero(valid_area) < np.count_nonzero(area_mask) * 0.5:
                    continue

                echo_mask = valid_area & (radar_arr[:, :, 3] > 0)
                echo_px_count = int(np.count_nonzero(echo_mask))
                if echo_px_count == 0:
                    frame_samples.append({
                        "time": int(frame["time"]), "echo_px": 0, "mean_dbz": 0.0,
                        "centroid": None,
                    })
                    continue

                ys_echo, xs_echo = np.nonzero(echo_mask)
                colors = radar_arr[echo_mask][:, :4]
                dbz_vals = []
                for color in colors:
                    rgba = tuple(int(v) for v in color)
                    dbz = palette.get(rgba)
                    if dbz is not None:
                        dbz_vals.append(dbz)
                if not dbz_vals:
                    continue
                mean_dbz = float(np.mean(dbz_vals))
                centroid = (float(np.mean(xs_echo)), float(np.mean(ys_echo)))

                frame_samples.append({
                    "time": int(frame["time"]), "echo_px": echo_px_count,
                    "mean_dbz": mean_dbz, "centroid": centroid,
                })
            except Exception:
                continue

        valid_frames = [f for f in frame_samples if f["centroid"] is not None]
        if len(valid_frames) < 2:
            return {
                "status": "insufficient_frames",
                "confidence": "yok",
                "frames_used": len(valid_frames),
                "summary": (
                    f"Hareket analizi için yeterli ardışık radar karesi bulunamadı "
                    f"({len(valid_frames)} geçerli kare)."
                ),
            }

        last_frame_time = frame_samples[-1]["time"]
        frame_age_min = max(0.0, (datetime.now(TR_TZ).timestamp() - last_frame_time) / 60.0)

        meters_per_pixel = 40075016.686 * math.cos(math.radians(lat)) / (tile_size * (2 ** zoom))

        total_dx_m, total_dy_m, total_dt_min = 0.0, 0.0, 0.0
        for i in range(1, len(valid_frames)):
            f0, f1 = valid_frames[i - 1], valid_frames[i]
            dt_min = (f1["time"] - f0["time"]) / 60.0
            if dt_min <= 0:
                continue
            dx_px = f1["centroid"][0] - f0["centroid"][0]
            dy_px = f1["centroid"][1] - f0["centroid"][1]
            total_dx_m += dx_px * meters_per_pixel
            total_dy_m += dy_px * meters_per_pixel
            total_dt_min += dt_min

        if total_dt_min <= 0:
            return {
                "status": "insufficient_frames",
                "confidence": "yok",
                "frames_used": len(valid_frames),
                "summary": "Kareler arası zaman farkı hesaplanamadı.",
            }

        avg_dx_m_per_min = total_dx_m / total_dt_min
        avg_dy_m_per_min = total_dy_m / total_dt_min
        speed_m_per_min = math.hypot(avg_dx_m_per_min, avg_dy_m_per_min)
        speed_kmh = round((speed_m_per_min * 60.0) / 1000.0, 1)

        bearing_deg = (math.degrees(math.atan2(avg_dx_m_per_min, -avg_dy_m_per_min)) + 360.0) % 360.0
        compass_dirs = ["Kuzey", "Kuzeydoğu", "Doğu", "Güneydoğu", "Güney", "Güneybatı", "Batı", "Kuzeybatı"]
        direction_name = compass_dirs[int((bearing_deg + 22.5) % 360 // 45)]

        first_dbz = valid_frames[0]["mean_dbz"]
        last_dbz = valid_frames[-1]["mean_dbz"]
        first_px = valid_frames[0]["echo_px"]
        last_px = valid_frames[-1]["echo_px"]

        dbz_change_pct = round(((last_dbz - first_dbz) / first_dbz) * 100.0, 0) if first_dbz > 0 else 0.0
        area_change_pct = round(((last_px - first_px) / first_px) * 100.0, 0) if first_px > 0 else 0.0

        if dbz_change_pct >= 15:
            intensity_trend = f"güçleniyor (son {int(total_dt_min)} dk içinde yansıtırlık %{dbz_change_pct:.0f} arttı)"
        elif dbz_change_pct <= -15:
            intensity_trend = f"zayıflıyor (son {int(total_dt_min)} dk içinde yansıtırlık %{abs(dbz_change_pct):.0f} azaldı)"
        else:
            intensity_trend = "şiddeti belirgin değişmiyor"

        if speed_kmh < 3.0:
            confidence = "düşük"
            horizon_min = 20
            movement_desc = "durağan veya çok yavaş hareket ediyor"
        elif frame_age_min > 25 or len(valid_frames) < 4:
            confidence = "orta"
            horizon_min = 45
            movement_desc = f"{direction_name} yönünde, saatte ~{speed_kmh:.0f} km hızla ilerliyor"
        else:
            confidence = "yüksek"
            horizon_min = 90
            movement_desc = f"{direction_name} yönünde, saatte ~{speed_kmh:.0f} km hızla ilerliyor"

        summary = (
            f"Yağış/radar yankısı {movement_desc}; {intensity_trend}. "
            f"Bu eğilim mevcut haliyle sürerse önümüzdeki ~{horizon_min} dakika için güvenilir sayılabilir "
            f"(güven seviyesi: {confidence}, kare tazeliği: {frame_age_min:.0f} dk önce)."
        )

        return {
            "status": "ok",
            "confidence": confidence,
            "frames_used": len(valid_frames),
            "frame_age_min": round(frame_age_min, 1),
            "speed_kmh": speed_kmh,
            "direction_name": direction_name,
            "bearing_deg": round(bearing_deg, 0),
            "dbz_change_pct": dbz_change_pct,
            "area_change_pct": area_change_pct,
            "horizon_min": horizon_min,
            "summary": summary,
        }

    except Exception as exc:
        return {
            "status": "unknown",
            "confidence": "yok",
            "summary": f"Nowcasting analizi yapılamadı. Hata türü: {type(exc).__name__}",
        }


def diagnose_forecast_error_malatya(
    lat: float,
    lon: float,
    target_hour_str: str,
    target_model_temp: float,
    target_model_precip: float,
    target_model_wind: float,
    metar_live: dict = None,
):
    """
    Erhaç (LTAT) yer istasyonu telemetrisi mevcutsa ve incelenen konum
    istasyonun temsil yarıçapı (<= 25 km) içindeyse gerçek termal sapmayı
    hesaplar. Uzak ilçeler için sahte istasyon doğrulaması üretmez.
    """
    dlat = math.radians(lat - LAT_ERHAC)
    dlon = math.radians(lon - LON_ERHAC)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(LAT_ERHAC))
        * math.cos(math.radians(lat))
        * math.sin(dlon / 2.0) ** 2
    )
    dist_to_ltat_km = 6371.0 * 2.0 * math.asin(math.sqrt(a))

    if dist_to_ltat_km > 25.0:
        return {
            "status": "unknown",
            "obs_time": target_hour_str,
            "obs_snapshot": f"📋 Seçili konum Erhaç (LTAT) istasyonuna {dist_to_ltat_km:.1f} km uzaklıkta.",
            "reasons": [
                "İstasyon temsil yarıçapı (>25 km) dışında kalındığından LTAT ölçümüyle yerel hata kalibrasyonu uygulanmadı."
            ],
            "bias_t": 0.0,
            "err_p": 0.0,
            "precip_factor": 1.0,
            "mechanism": "none",
            "obs_wdir": None,
            "obs_rh": None,
            "obs_cloud": None,
            "dew_spread": None,
        }

    if not metar_live or metar_live.get("status") != "online" or metar_live.get("temp_c") is None:
        return {
            "status": "unknown",
            "obs_time": target_hour_str,
            "obs_snapshot": f"📋 {target_hour_str} dilimi için canlı LTAT istasyon ölçümü alınamadı.",
            "reasons": [
                "Yer istasyonu verisi çevrimdışı veya eksik olduğundan tahmin hatası hesaplanmadı."
            ],
            "bias_t": 0.0,
            "err_p": 0.0,
            "precip_factor": 1.0,
            "mechanism": "none",
            "obs_wdir": None,
            "obs_rh": None,
            "obs_cloud": None,
            "dew_spread": None,
        }

    obs_t = float(metar_live["temp_c"])
    obs_wspd = float(metar_live.get("speed_kmh", 0.0))
    obs_gust = float(metar_live.get("gust_kmh", obs_wspd))
    _raw_wdir = metar_live.get("wdir_deg")
    try:
        obs_wdir = float(_raw_wdir) if _raw_wdir is not None else 180.0
    except (ValueError, TypeError):
        obs_wdir = 180.0
    obs_rh = float(metar_live.get("rh_pct")) if metar_live.get("rh_pct") is not None else 65.0
    dew_c = float(metar_live["dewp_c"]) if metar_live.get("dewp_c") is not None else (obs_t - 3.0)
    dew_spread = round(max(0.0, obs_t - dew_c), 1)

    err_t = round(float(target_model_temp) - obs_t, 2)
    is_diagnosed = abs(err_t) >= 1.2
    status_val = "diagnosed" if is_diagnosed else "accurate"

    reasons = []
    if is_diagnosed:
        direction_txt = "sıcak (pozitif sapma)" if err_t > 0 else "soğuk (negatif sapma)"
        reasons.append(
            f"LTAT gerçek ölçümü {obs_t:.1f}°C iken model tahmini {target_model_temp:.1f}°C ({err_t:+.1f}°C {direction_txt})."
        )
    else:
        reasons.append(
            f"Model tahmini ({target_model_temp:.1f}°C) ile LTAT ölçümü ({obs_t:.1f}°C) ±1.2°C tolerans bandında uyumlu."
        )

    return {
        "status": status_val,
        "obs_time": target_hour_str,
        "obs_snapshot": (
            f"📡 LTAT Yer Ölçümü ({dist_to_ltat_km:.1f} km): {obs_t:.1f}°C | "
            f"Rüzgâr: {obs_wdir:.0f}° ({obs_wspd:.0f}/{obs_gust:.0f} km/s) | Nem: %{obs_rh:.0f}"
        ),
        "reasons": reasons,
        "bias_t": err_t if is_diagnosed else 0.0,
        "err_p": 0.0,
        "precip_factor": 1.0,
        "mechanism": "none",
        "obs_wdir": obs_wdir,
        "obs_rh": obs_rh,
        "obs_cloud": 50.0,
        "dew_spread": dew_spread,
    }
def init_learning_memory_db():
    """2020-2026 temel iklim bilgisinin üzerine canlı saha hatalarını ve nedenlerini biriktiren SQLite tablosu."""
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect("data/metacast_logs.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS forecast_error_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at TEXT,
            place_name TEXT,
            elev REAL,
            terrain_type TEXT,
            wind_dir REAL,
            humidity REAL,
            cloud_cover REAL,
            dew_spread REAL,
            err_temp REAL,
            err_precip REAL,
            precip_ratio REAL,
            mechanism TEXT,
            explanation TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_and_query_learning_memory(
    place_name: str, elev: float, terrain_type: str,
    wind_dir: float, humidity: float, cloud_cover: float, dew_spread: float,
    err_temp: float, err_precip: float, precip_ratio: float,
    mechanism: str, explanation: str,
    closed_hour_tag: str = ""
):
    """Fiziksel sınır filtresi, dairesel rüzgâr eşleşmesi ve sönümlemeli hafıza sorgusu yapar."""
    init_learning_memory_db()
    conn = sqlite3.connect("data/metacast_logs.db")
    cur = conn.cursor()
    hour_prefix = closed_hour_tag if closed_hour_tag else datetime.now(TR_TZ).strftime("%Y-%m-%d %H")
    now_str = f"{hour_prefix}:00"
    # 1. Fiziksel aykırı değer (outlier) koruması: sensör hatası/kesintisini öğrenme setine sokma
    is_physically_valid = (-6.5 <= err_temp <= 6.5) and (0.15 <= precip_ratio <= 3.5) and (-25.0 <= err_precip <= 25.0)
    is_meaningful_event = (abs(err_temp) >= 1.2 or abs(err_precip) >= 0.4 or mechanism != "none")

    cur.execute(
        "SELECT id FROM forecast_error_memory WHERE recorded_at LIKE ? AND place_name = ?",
        (f"{hour_prefix}%", place_name)
    )
    if not cur.fetchone() and is_physically_valid and is_meaningful_event:
        cur.execute("""
            INSERT INTO forecast_error_memory
            (recorded_at, place_name, elev, terrain_type, wind_dir, humidity, cloud_cover, dew_spread, err_temp, err_precip, precip_ratio, mechanism, explanation)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            now_str,
            place_name, elev, terrain_type, wind_dir, humidity, cloud_cover, dew_spread,
            round(err_temp, 2), round(err_precip, 2), round(precip_ratio, 3), mechanism, explanation
        ))
        conn.commit()

    # 2. Dairesel rüzgâr açısı (±35°), nem (±15%) ve benzer rakım (±350 m) eşleşmesi
    cur.execute("""
        SELECT err_temp, precip_ratio
        FROM forecast_error_memory
        WHERE (ABS(wind_dir - ?) <= 35 OR ABS(wind_dir - ?) >= 325)
          AND ABS(humidity - ?) <= 15
          AND ABS(elev - ?) <= 350
          AND ABS(err_temp) >= 1.2
    """, (wind_dir, wind_dir, humidity, elev))
    rows = cur.fetchall()
    conn.close()

    similar_count = len(rows)
    if similar_count > 0:
        # Sönümleme (confidence weight): 1 olayda %25, 4+ olayda tam %100 ağırlık
        confidence = min(1.0, similar_count / 4.0)
        raw_avg_t = sum(float(r[0]) for r in rows if r[0] is not None) / similar_count
        raw_avg_p = sum(float(r[1]) for r in rows if r[1] is not None) / similar_count
        hist_avg_err_t = round(raw_avg_t * confidence, 2)
        hist_avg_precip_ratio = round(1.0 + (raw_avg_p - 1.0) * confidence, 2)
    else:
        hist_avg_err_t = 0.0
        hist_avg_precip_ratio = 1.0

    return {
        "similar_count": similar_count,
        "hist_avg_err_t": hist_avg_err_t,
        "hist_avg_precip_ratio": hist_avg_precip_ratio,
    }
today_date = datetime.now(TR_TZ).date()
RADAR_ARCHIVE_DIR = "data/radar_archive"
RADAR_NPY_PATH = os.path.join(RADAR_ARCHIVE_DIR, "malatya_winter_radar.npy")
RADAR_META_PATH = os.path.join(RADAR_ARCHIVE_DIR, "archive_meta.json")

def archive_live_radar_sequence(frames_128x128: np.ndarray, frame_timestamps: list):
    """Canlı radar karelerini (6, 128, 128) yağış ekosu varsa .npy eğitim setine ekler."""
    try:
        os.makedirs(RADAR_ARCHIVE_DIR, exist_ok=True)
        arr = np.asarray(frames_128x128, dtype=np.float32)

        if arr.ndim != 3 or arr.shape[1:] != (128, 128) or arr.shape[0] < 6:
            return False, "Yetersiz kare boyutu"

        # Yağış aktivitesi filtresi (hava açıksa diski doldurma)
        if float(np.mean(arr > 0.12)) < 0.005:
            return False, "Hava açık"

        latest_ts = str(frame_timestamps[-1]) if frame_timestamps else datetime.now(TR_TZ).strftime("%Y%m%d_%H%M")
        meta = {"saved_timestamps": [], "total_sequences": 0}
        if os.path.exists(RADAR_META_PATH):
            with open(RADAR_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)

        if latest_ts in meta["saved_timestamps"]:
            return False, "Zaten arşivlendi"

        seq_block = arr[-6:][None, :, :, :]
        if os.path.exists(RADAR_NPY_PATH):
            existing = np.load(RADAR_NPY_PATH)
            updated = np.concatenate([existing, seq_block], axis=0)[-1500:]
        else:
            updated = seq_block

        np.save(RADAR_NPY_PATH, updated.astype(np.float32))

        meta["saved_timestamps"] = (meta["saved_timestamps"] + [latest_ts])[-2000:]
        meta["total_sequences"] = int(updated.shape[0])
        meta["last_updated"] = datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M:%S")
        with open(RADAR_META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        return True, f"Arşivlendi ({updated.shape[0]} sekans)"
    except Exception as e:
        return False, f"Hata: {e}"

st.set_page_config(
    page_title="MetaCast Malatya - Karar Destek & Meteorolojik Doğrulama",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- MODERN DARK-GLASS CSS TEMASI ---
st.markdown(
    """
<style>
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 98% !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.38rem !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.82rem !important;
    color: #94a3b8 !important;
}
.alert-strip {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 10px;
    padding: 10px 16px;
    margin-bottom: 16px;
    font-size: 0.88rem;
    color: #e2e8f0;
}
.directive-card {
    background-color: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 14px 16px;
    height: 100%;
}
.benchmark-box {
    background-color: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
}
.region-card {
    background-color: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 12px 14px;
    height: 100%;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.region-card:hover {
    transform: translateY(-2px);
    border-color: rgba(144, 202, 249, 0.3);
}
.day-summary-card {
    background: rgba(255, 255, 255, 0.028);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 11px 8px;
    text-align: center;
    height: 100%;
    transition: all 0.2s ease;
}
.day-summary-card:hover {
    border-color: rgba(56, 189, 248, 0.4);
    transform: translateY(-2px);
}
.hourly-scroll-container::-webkit-scrollbar {
    height: 6px;
}
.hourly-scroll-container::-webkit-scrollbar-track {
    background: rgba(255, 255, 255, 0.02);
    border-radius: 10px;
}
.hourly-scroll-container::-webkit-scrollbar-thumb {
    background: rgba(148, 163, 184, 0.3);
    border-radius: 10px;
}
button[data-baseweb="tab"] {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    padding: 10px 18px !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# 🧮 FİZİK & MİKROKLİMA MOTORU FONKSİYONLARI
# ==============================================================================
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -25, 25)))


def get_clean_series(df_source, col_name, default_val=0.0, fallback_series=None):
    if col_name in df_source.columns:
        s = pd.to_numeric(df_source[col_name], errors="coerce")
    else:
        s = pd.Series(default_val, index=df_source.index)

    if fallback_series is not None:
        s = s.fillna(fallback_series)
    return s.fillna(default_val).astype(float)


def calculate_gaussian_blockage(wind_dir, peak_angle=215.0, spread=35.0):
    diff = (wind_dir - peak_angle + 180) % 360 - 180
    return np.exp(-(diff**2) / (2 * (spread**2)))


def calculate_feels_like(temp_c, wind_kmh, rh=50.0):
    if temp_c is None:
        return None
    if temp_c <= 10.0 and wind_kmh is not None and wind_kmh > 4.8:
        wc = 13.12 + 0.6215 * temp_c - 11.37 * (wind_kmh ** 0.16) + 0.3965 * temp_c * (wind_kmh ** 0.16)
        return round(wc, 1)
    elif temp_c >= 27.0 and rh is not None and rh >= 40.0:
        t_val, r_val = float(temp_c), float(rh)
        hi = (
            -8.78469475556
            + 1.61139411 * t_val
            + 2.33854883889 * r_val
            - 0.14611605 * t_val * r_val
            - 0.012308094 * (t_val ** 2)
            - 0.016424828 * (r_val ** 2)
            + 0.002211732 * (t_val ** 2) * r_val
            + 0.00072546 * t_val * (r_val ** 2)
            - 0.000003582 * (t_val ** 2) * (r_val ** 2)
        )
        return round(hi, 1)
    return round(temp_c, 1)

def calculate_snow_accumulation_cm(temps, precips, hours=24, soil_temps=None):
    total_snow_cm = 0.0
    valid_hours = min(len(temps), len(precips), hours)

    for i in range(valid_hours):
        t = float(temps[i])
        p = float(precips[i])
        s_t = float(soil_temps[i]) if (soil_temps is not None and i < len(soil_temps)) else t

        if p <= 0.05:
            continue

        if t <= -12.0:
            slr = 20.0
        elif t <= -7.0:
            slr = 17.0
        elif t <= -3.0:
            slr = 14.0
        elif t <= 0.0:
            slr = 11.0
        elif t <= 1.2:
            slr = 6.0
        else:
            slr = 0.0

        ground_retention = 0.5 if s_t > 1.0 else (0.8 if s_t > 0.0 else 1.0)
        snow_depth_cm = ((p * slr) / 10.0) * ground_retention
        total_snow_cm += snow_depth_cm

    return round(total_snow_cm, 1), valid_hours


def transfer_erhac_to_merkez(erhac_temp, erhac_gust, erhac_precip, wind_dir, cloud_cover, hour):
    blk = float(calculate_gaussian_blockage(wind_dir))
    is_night = (hour >= 21) or (hour <= 7)
    rad_diff = -0.5 if (is_night and cloud_cover <= 35.0) else 0.0
    merkez_temp = round(erhac_temp - 0.55 + rad_diff, 1) if erhac_temp is not None else None

    urban_and_orog_factor = 0.88 * (1.0 - 0.14 * blk)
    merkez_gust = round(erhac_gust * urban_and_orog_factor, 1) if erhac_gust is not None else None

    rain_shadow = 0.78 if (blk >= 0.65 and erhac_precip is not None and erhac_precip > 0.2) else 1.0
    merkez_precip = round(erhac_precip * rain_shadow, 1) if erhac_precip is not None else None
    return merkez_temp, merkez_gust, merkez_precip


def apply_merkez_local_physics(raw_temp, raw_precip, raw_gust, wind_dir, cloud_cover, dew_point, hour):
    """Ham model tahminini çiy noktası açığı (virga) ve gece açık hava radyasyon kaybına göre işler."""
    is_night = (hour >= 20) or (hour <= 7)
    rad_cooling = (1.0 - cloud_cover / 100.0) * np.exp(-0.05 * raw_gust) if (is_night and cloud_cover <= 35.0 and raw_gust <= 15.0) else 0.0
    adj_temp = round(float(raw_temp - rad_cooling), 1)
    adj_gust = round(float(raw_gust), 1)
    eff_dew = min(adj_temp, float(dew_point))

    if raw_precip <= 0.02:
        adj_precip = 0.0
    else:
        dp_dep = max(0.0, adj_temp - eff_dew)
        sublim_coeff = 0.04 if adj_temp <= 1.5 else 0.12
        evap_factor = float(np.exp(-sublim_coeff * dp_dep))
        calc_p = float(raw_precip * evap_factor)
        adj_precip = 0.1 if (0.03 <= calc_p < 0.1) else round(calc_p, 1)

    return adj_temp, adj_precip, adj_gust


# --- MLOps VERİ GÜNLÜĞÜ (SQLITE) & OTOMATİK ÖĞRENME TETİKLEYİCİSİ ---
def init_logger_db():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect("data/metacast_logs.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS validation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            mode TEXT,
            model_gust REAL,
            obs_gust REAL,
            delta_wind REAL,
            model_temp REAL,
            obs_temp REAL,
            delta_temp REAL,
            reliability_score REAL,
            active_hazards TEXT
        )
    """)
    existing_cols = [c[1] for c in cursor.execute("PRAGMA table_info(validation_logs)").fetchall()]
    for new_col in ("mc_prob", "mc_temp", "mc_gust", "ecmwf_temp", "gfs_temp", "icon_temp", "ecmwf_gust", "gfs_gust", "icon_gust"):
        if new_col not in existing_cols:
            cursor.execute(f"ALTER TABLE validation_logs ADD COLUMN {new_col} REAL")
    conn.commit()
    conn.close()

def log_validation_entry(
    mode, m_gust, o_gust, d_wind, m_temp, o_temp, d_temp, rel_score, hazards_str,
    mc_prob=None, ecmwf_temp=None, gfs_temp=None, icon_temp=None,
    ecmwf_gust=None, gfs_gust=None, icon_gust=None,
):
    try:
        conn = sqlite3.connect("data/metacast_logs.db")
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO validation_logs 
            (timestamp, mode, model_gust, obs_gust, delta_wind, model_temp, obs_temp, delta_temp, reliability_score, active_hazards,
             mc_prob, mc_temp, mc_gust, ecmwf_temp, gfs_temp, icon_temp, ecmwf_gust, gfs_gust, icon_gust)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                mode,
                round(m_gust, 1),
                round(o_gust, 1) if o_gust is not None else None,
                round(d_wind, 1) if d_wind is not None else None,
                round(m_temp, 1),
                round(o_temp, 1) if o_temp is not None else None,
                round(d_temp, 1) if d_temp is not None else None,
                round(rel_score, 1),
                hazards_str,
                round(mc_prob, 1) if mc_prob is not None else None,
                round(m_temp, 1),
                round(m_gust, 1),
                round(ecmwf_temp, 1) if ecmwf_temp is not None else None,
                round(gfs_temp, 1) if gfs_temp is not None else None,
                round(icon_temp, 1) if icon_temp is not None else None,
                round(ecmwf_gust, 1) if ecmwf_gust is not None else None,
                round(gfs_gust, 1) if gfs_gust is not None else None,
                round(icon_gust, 1) if icon_gust is not None else None,
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def get_all_logs():
    try:
        conn = sqlite3.connect("data/metacast_logs.db")
        df_logs = pd.read_sql_query("SELECT * FROM validation_logs ORDER BY id DESC LIMIT 100", conn)
        conn.close()
        return df_logs
    except Exception:
        return pd.DataFrame()


init_logger_db()


def validate_telemetry(temp, speed_kmh, gust_kmh, altim_hpa):
    warnings = []
    is_valid = True

    valid_temp = temp
    if temp is not None:
        if not (-35.0 <= temp <= 50.0):
            warnings.append(f"Fizik Dışı Sıcaklık ({temp}°C)")
            valid_temp = None
            is_valid = False

    valid_speed = speed_kmh
    valid_gust = gust_kmh
    if not (0.0 <= speed_kmh <= 200.0) or not (0.0 <= gust_kmh <= 220.0):
        warnings.append(f"Anormal Hamle ({gust_kmh} km/s)")
        valid_speed = None
        valid_gust = None
        is_valid = False

    valid_altim = altim_hpa
    if altim_hpa is not None:
        if not (930.0 <= altim_hpa <= 1060.0):
            warnings.append(f"Anormal Basınç ({altim_hpa} hPa)")
            valid_altim = None
            is_valid = False

    return is_valid, valid_temp, valid_speed, valid_gust, valid_altim, warnings


def parse_metar_clouds(raw_metar: str) -> str:
    raw_upper = raw_metar.upper()
    if any(k in raw_upper for k in ["CAVOK", "SKC", "CLR", "NSC"]):
        return "Açık / Bulutsuz"

    matches = re.findall(r"\b(FEW|SCT|BKN|OVC|VV)(\d{3})(CB|TCU)?\b", raw_upper)
    if not matches:
        return "Bulut Kaydı Yok"

    desc_map = {"FEW": "Az Bulutlu", "SCT": "Parçalı Bulutlu", "BKN": "Çok Bulutlu", "OVC": "Kapalı", "VV": "Dikey Görüş Kısıtlı"}

    parts = []
    for coverage, alt_hundreds, modifier in matches:
        alt_m = round(int(alt_hundreds) * 100 * 0.3048)
        c_text = desc_map.get(coverage, coverage)
        mod_text = " [⚡ CB]" if modifier == "CB" else ""
        parts.append(f"{c_text} ~{alt_m}m{mod_text}")

    return " | ".join(parts)


@st.cache_data(ttl=300)
def fetch_live_metar():
    url = "https://aviationweather.gov/api/data/metar?ids=LTAT&format=json"
    try:
        resp = requests.get(url, timeout=6)
        if resp.status_code == 200 and resp.json():
            data = resp.json()[0]
            wspd_kt = data.get("wspd", 0) or 0
            wgst_kt = data.get("wgst", 0) or wspd_kt
            raw_wdir = data.get("wdir", 0) or 0
            raw_speed_kmh = wspd_kt * 1.852
            raw_gust_kmh = wgst_kt * 1.852
            raw_temp = data.get("temp", None)
            raw_dewp = data.get("dewp", None)
            raw_altim = data.get("altim", None)
            visib_sm = data.get("visib", None)
            if isinstance(visib_sm, (int, float)):
                visib_m = round(float(visib_sm) * 1609.34)
            elif isinstance(visib_sm, str):
                try:
                    visib_m = round(float(visib_sm.replace("+", "").strip()) * 1609.34)
                except ValueError:
                    visib_m = None
            else:
                visib_m = None

            raw_metar = data.get("rawOb", "METAR LTAT")
            obs_time = data.get("reportTime", "")

            is_valid, temp_c, speed_kmh, gust_kmh, altim_hpa, telemetry_warnings = validate_telemetry(raw_temp, raw_speed_kmh, raw_gust_kmh, raw_altim)

            rh_pct = None
            if temp_c is not None and raw_dewp is not None:
                try:
                    rh_pct = int(round(100 * (np.exp((17.625 * float(raw_dewp)) / (243.04 + float(raw_dewp))) / np.exp((17.625 * float(temp_c)) / (243.04 + float(temp_c))))))
                    rh_pct = max(5, min(100, rh_pct))
                except Exception:
                    rh_pct = None

            raw_upper = raw_metar.upper()
            is_hail = bool(re.search(r"(?:^|\s)(?:\+|-|VC)?(?:SH|TS)?(?:GR|GS)(?:\s|$)", raw_upper))
            is_ts = bool(re.search(r"(?:^|\s)(?:\+|-|VC)?TS(?:RA|SN|GR|GS)?(?:\s|$)", raw_upper))
            is_fog = bool(re.search(r"(?:^|\s)(?:FZ|MI|BC|PR|DR|BL)?(?:FG|BR)(?:\s|$)", raw_upper)) or (visib_m is not None and visib_m <= 1500)
            is_snow = bool(re.search(r"(?:^|\s)(?:\+|-|VC)?(?:SH|FZ|BL|DR)?(?:SN|RASN|SNRA)(?:\s|$)", raw_upper))
            is_rain = bool(re.search(r"(?:^|\s)(?:\+|-|VC)?(?:TS|SH|FZ)?(?:RA|DZ)(?:\s|$)", raw_upper))

            cloud_desc = parse_metar_clouds(raw_metar)
            return {
                "status": "online" if is_valid else "degraded",
                "speed_kmh": round(speed_kmh, 1) if speed_kmh is not None else None,
                "gust_kmh": round(gust_kmh, 1) if gust_kmh is not None else None,
                "wdir_deg": raw_wdir,
                "temp_c": temp_c,
                "dewp_c": raw_dewp,
                "rh_pct": rh_pct,
                "altim_hpa": altim_hpa,
                "visib_m": visib_m,
                "is_hail": is_hail,
                "is_ts": is_ts,
                "is_fog": is_fog,
                "is_snow": is_snow,
                "is_rain": is_rain,
                "cloud_desc": cloud_desc,
                "warnings": telemetry_warnings,
                "raw": raw_metar,
                "time": obs_time,
            }
    except Exception:
        pass

    return {
        "status": "offline", "speed_kmh": None, "gust_kmh": None, "wdir_deg": None, "temp_c": None,
        "dewp_c": None, "rh_pct": None, "altim_hpa": None, "visib_m": None,
        "is_hail": False, "is_ts": False, "is_fog": False, "is_snow": False, "is_rain": False,
        "cloud_desc": "İstasyon Bağlantısı Yok", "warnings": ["NOAA İstasyon verisi çevrimdışı."],
        "raw": "LTAT İstasyonu Çevrimdışı (Fail-Safe Modu)", "time": datetime.now(TR_TZ).strftime("%H:%M"),
    }


@st.cache_data(ttl=600)
def fetch_live_forecast(lat=LAT_MERKEZ, lon=LON_MERKEZ, location_tag="merkez"):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": [
            "wind_gusts_10m",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_speed_850hPa",
            "surface_pressure",
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "wet_bulb_temperature_2m",
            "soil_temperature_0cm",
            "freezing_level_height",
            "temperature_850hPa",
            "temperature_500hPa",
            "precipitation",
            "cloud_cover",
            "visibility",
            "shortwave_radiation",
            "cape",
            "convective_inhibition",
            "lifted_index",
            "boundary_layer_height",
            "weather_code",
        ],
        "models": ["ecmwf_ifs", "gfs_seamless", "icon_seamless"],
        "past_days": 3,
        "forecast_days": 7,
        "timezone": "Europe/Istanbul",
    }

    os.makedirs("data", exist_ok=True)
    cache_path = f"data/last_forecast_{location_tag}.json"

    try:
        response = requests.get(url, params=params, timeout=8)
        if response.status_code == 200:
            raw_data = response.json().get("hourly", {})
            if raw_data:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(raw_data, f)
                df = pd.DataFrame(raw_data)
                df["time"] = pd.to_datetime(df["time"])
                return df, datetime.now(TR_TZ).strftime("%H:%M:%S")
    except Exception:
        pass

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
            df = pd.DataFrame(cached_data)
            df["time"] = pd.to_datetime(df["time"])
            return df, "Yedek Önbellek (Offline)"
        except Exception:
            pass

    return pd.DataFrame(), "Veri Alınamadı (Ağ/Önbellek Yok)"

@st.cache_data(ttl=900)
def fetch_basin_stations_hourly():
    """5 havza noktasının gerçek saatlik sıcaklık ve rüzgâr hamlesi verilerini tek istekte çeker."""
    pts = [
        ("erhac", 38.4312, 38.0898),
        ("tulga", 38.3310, 38.2580),
        ("battalgazi", 38.4215, 38.3650),
        ("yesilyurt", 38.2950, 38.2450),
        ("dogansehir", 38.0120, 37.8810),
    ]
    lats = ",".join(f"{p[1]:.4f}" for p in pts)
    lons = ",".join(f"{p[2]:.4f}" for p in pts)
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        f"&hourly=temperature_2m,wind_gusts_10m&timezone=Europe%2FIstanbul&forecast_days=7"
    )
    out = {}
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            items = data if isinstance(data, list) else [data]
            for idx_p, (key_p, _, _) in enumerate(pts):
                if idx_p < len(items):
                    h = items[idx_p].get("hourly", {})
                    out[key_p] = {
                        "time": pd.to_datetime(h.get("time", [])),
                        "temp": [float(x) if x is not None else np.nan for x in h.get("temperature_2m", [])],
                        "gust": [float(x) if x is not None else np.nan for x in h.get("wind_gusts_10m", [])],
                    }
    except Exception:
        pass
    return out


@st.cache_data(ttl=900)
def fetch_ltat_24h_metar_history():
    """Erhaç (LTAT) istasyonunun son 96 saatlik gerçek METAR ölçümlerini saatlik sözlük olarak döndürür."""
    url = "https://aviationweather.gov/api/data/metar?ids=LTAT&format=json&hours=96"
    hist = {}
    try:
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            items = r.json()
            if isinstance(items, list):
                for item in items:
                    obs_time = item.get("obsTime") or item.get("reportTime")
                    if obs_time is None:
                        continue
                    if isinstance(obs_time, (int, float)):
                        dt_tr = pd.to_datetime(obs_time, unit="s", utc=True).tz_convert(TR_TZ)
                    else:
                        dt_tr = pd.to_datetime(obs_time, utc=True).tz_convert(TR_TZ)
                    h_key = dt_tr.strftime("%Y-%m-%d %H:00")
                    wspd_kt = item.get("wspd")
                    wgst_kt = item.get("wgst")
                    gust_kmh = None
                    if wgst_kt is not None:
                        gust_kmh = round(float(wgst_kt) * 1.852, 1)
                    elif wspd_kt is not None:
                        gust_kmh = round(float(wspd_kt) * 1.852, 1)
                    temp_c = float(item["temp"]) if item.get("temp") is not None else None
                    altim_hpa = float(item["altim"]) if item.get("altim") is not None else None
                    wx_str = str(item.get("wxString") or "").upper()
                    has_wx = any(k in wx_str for k in ("RA", "SN", "DZ", "GR", "GS", "PL", "TS"))
                    hist[h_key] = {
                        "gust": gust_kmh,
                        "temp": temp_c,
                        "pres": altim_hpa,
                        "precip": None if has_wx else 0.0,
                    }
    except Exception:
        pass
    return hist


@st.cache_data(ttl=1200)
def get_malatya_full_7day_forecast(lat=LAT_MERKEZ, lon=LON_MERKEZ, location_tag="merkez"):
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&"
        f"hourly=temperature_2m,dew_point_2m,precipitation_probability,precipitation,cloud_cover,weather_code,cape,wind_speed_10m,wind_gusts_10m,wind_direction_10m&"
        f"daily=sunrise,sunset,temperature_2m_max,temperature_2m_min,precipitation_probability_max&"
        f"timezone=Europe%2FIstanbul&forecast_days=7"
    )
    os.makedirs("data", exist_ok=True)
    cache_path = f"data/last_7day_forecast_{location_tag}.json"

    try:
        r = requests.get(url, timeout=12)
        if r.status_code == 200:
            data = r.json()
            daily_data = data.get("daily", {})
            hourly_data = data.get("hourly", {})
            if hourly_data.get("time"):
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"daily": daily_data, "hourly": hourly_data}, f)
                return daily_data, hourly_data
    except Exception:
        pass

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            return cached.get("daily", {}), cached.get("hourly", {})
        except Exception:
            pass

    return {}, {}
# ==============================================================================
# 🎛️ SADELEŞTİRİLMİŞ SOL MENÜ (SIDEBAR)
# ==============================================================================
st.sidebar.markdown("### ⚡ MetaCast Panel")
st.sidebar.caption("Malatya Havzası Karar-Destek Motoru")

if st.sidebar.button("🔄 Verileri Yenile", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("**Mod Seçimi**")

nav_choice = st.sidebar.radio(
    "Çalışma Modu:",
    [
        "🟢 Canlı Operasyonel",
        "🧭 AI Rota & Yolculuk Asistanı",
        "🥊 Model Arenası",
        "📂 Geçmiş Test Vakaları",
        "📈 Akademik Rapor",
        "🧪 What-If Laboratuvarı",
    ],
    label_visibility="collapsed",
)

if nav_choice == "🟢 Canlı Operasyonel":
    mode = "Canlı Operasyonel"
elif nav_choice == "🧭 AI Rota & Yolculuk Asistanı":
    mode = "AI Rota Asistanı"
elif nav_choice == "🥊 Model Arenası":
    mode = "Model Kıyaslama Arenası"
elif nav_choice == "📂 Geçmiş Test Vakaları":
    scenario_pick = st.sidebar.selectbox(
        "Senaryo Seçin:",
        [
            "🌸 Zirai Don: Gece Açık Hava & Radyasyonel Soğuma",
            "Fırtına: Yanlış Alarm (De-Warning) Testi",
            "Dolu / Süper Hücre Riski Testi",
            "Kar / Donma Fazı Testi",
        ],
    )
    mode = scenario_pick
elif nav_choice == "📈 Akademik Rapor":
    mode = "Akademik Doğrulama Modu"
else:
    mode = "What-If Laboratuvarı"

try:
    with open("models/metacast_weights.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    weights = np.array(payload["weights"])
    bias = payload["bias"]
    mean = np.array(payload["mean"])
    std = np.array(payload["std"])
    last_calib_str = payload.get("last_calibrated_timestamp", "İlk Kurulum")
    total_calib_logs = payload.get("total_logs_trained", 0)
    optimal_thr_pct = float(payload.get("optimal_threshold", 0.35)) * 100.0
        # NOT: Model eğitimi artık GitHub Actions tarafından (günde bir kez, src/train.py ile)
    # yapılıyor ve sonuç git'e commit ediliyor. Streamlit uygulaması kendi içinde ASLA
    # eğitim tetiklemez — bu hem kullanıcıyı dakikalarca bekletir hem de GitHub Actions'ın
    # eğittiği modelle çakışma riski taşır. Burada sadece mevcut dosyayı okuruz.
    pass
except Exception as e:
    st.error(f"Model ağırlıkları yüklenemedi: {e}")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.caption(f"🧠 **Model Kalibrasyonu:** {last_calib_str}")
if total_calib_logs:
    st.sidebar.caption(f"📊 **Eğitim Günlüğü:** {total_calib_logs} kayıt")

# GENEL TELEMETRİ YÜKLEMESİ
metar = fetch_live_metar()
obs_gust = (
    float(metar["gust_kmh"])
    if metar.get("gust_kmh") is not None
    else (float(metar["speed_kmh"]) if metar.get("speed_kmh") is not None else None)
)
obs_temp = float(metar["temp_c"]) if metar.get("temp_c") is not None else None
obs_pres = float(metar["altim_hpa"]) if metar.get("altim_hpa") else None

if metar["status"] == "offline":
    st.warning("⚠️ **FAIL-SAFE AKTİF:** Erhaç yer istasyonu çevrimdışı. Modeller konsensüsü devrede.")
elif metar["status"] == "degraded" and metar["warnings"]:
    st.error(f"⚠️ **SANITY CHECK UYARISI:** {' | '.join(metar['warnings'])}")

# ==============================================================================
# 🥊 MODEL KIYASLAMA ARENASI (ÇİFT REFERANS NOKTALI)
# ==============================================================================
if mode == "Model Kıyaslama Arenası":
    st.subheader("🥊 Model Kıyaslama Arenası: Kim Daha İyi Tutturdu?")

    arena_loc = st.radio(
        "📍 Doğrulama Referans Noktası:",
        [
            "🛫 Erhaç Havalimanı (LTAT - Doğrudan İstasyon Ölçümü)",
            "🏢 Malatya Merkez (Fiziksel Mikroklima Transferli)",
        ],
        horizontal=True,
    )
    is_merkez_arena = "Malatya Merkez" in arena_loc

    with st.spinner("Modeller ve yer telemetrisi karşılaştırılıyor..."):
        if is_merkez_arena:
            df_raw, last_update = fetch_live_forecast(LAT_MERKEZ, LON_MERKEZ, "merkez")
        else:
            df_raw, last_update = fetch_live_forecast(LAT_ERHAC, LON_ERHAC, "erhac")

    if df_raw is None or df_raw.empty or "time" not in df_raw.columns:
        st.error("Karşılaştırma için tahmin verisi alınamadı ve yerel önbellek bulunamadı.")
        st.stop()

    now_real_dt = datetime.now(TR_TZ).replace(tzinfo=None)
    now_hour_floor = now_real_dt.replace(minute=0, second=0, microsecond=0)
    cur_h = now_real_dt.hour
    now_idx = next((i for i, t in enumerate(df_raw["time"]) if t == now_hour_floor), min(72 + cur_h, len(df_raw) - 1))
    obs_pres_station = qnh_to_station_hpa(obs_pres, 950.0 if is_merkez_arena else 862.0)

    wdir_now = float(get_clean_series(df_raw, "wind_direction_10m_ecmwf_ifs", 0.0).iloc[now_idx])
    c_now = float(get_clean_series(df_raw, "cloud_cover_ecmwf_ifs", 20.0).iloc[now_idx])

    if is_merkez_arena:
        obs_t_ref, obs_g_ref, _ = transfer_erhac_to_merkez(
            erhac_temp=obs_temp,
            erhac_gust=obs_gust,
            erhac_precip=0.0,
            wind_dir=wdir_now,
            cloud_cover=c_now,
            hour=now_real_dt.hour,
        )
        obs_g_ref = obs_g_ref if obs_g_ref is not None else obs_gust
        ref_label = "🏢 Merkez (Transfer)"
        protocol_note = "Erhaç (LTAT) yer ölçümü; rakım farkı, şehir sürtünmesi ve Beydağları sönümleme katsayılarıyla Malatya Merkez'e uyarlanarak hakem kabul edilir."
    else:
        obs_g_ref = obs_gust
        obs_t_ref = obs_temp
        ref_label = "🛫 Erhaç (LTAT)"
        protocol_note = "Erhaç Havalimanı (LTAT) yer istasyonunun ham fiziksel telemetrisi doğrudan hakem kabul edilir ve Erhaç koordinatı tahminleriyle yarıştırılır."

    st.markdown(
        f"""
        <div class="benchmark-box">
            <h5 style="margin: 0 0 6px 0; color: #ffb74d;">🎯 Bilimsel Doğrulama Protokolü</h5>
            <div style="font-size: 0.88rem; line-height: 1.5; color: #eceff1;">
- <strong>Seçili Hakem:</strong> <code>{ref_label}</code> — {protocol_note}<br>
- <strong>Kural:</strong> İleri tarihli saatlerde henüz yer ölçümü yapılamayacağından yalnızca model tahminleri sunulur; maç skoru geçmiş ve anlık saatler üzerinden hesaplanır.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_param = st.radio(
        "Kıyaslanacak Meteorolojik Durum:",
        [
            "🏆 Bileşik Genel Başarı (Normalize)",
            "💨 Rüzgâr Hamlesi (km/s)",
            "🌡️ Hava Sıcaklığı (°C)",
            "🌧️ Yağış Miktarı (mm)",
            "⏱️ Yüzey Basıncı (hPa)",
        ],
        horizontal=True,
    )

    ec_g_now = float(get_clean_series(df_raw, "wind_gusts_10m_ecmwf_ifs", 0.0).iloc[now_idx])
    gfs_g_now = float(get_clean_series(df_raw, "wind_gusts_10m_gfs_seamless", 0.0, fallback_series=get_clean_series(df_raw, "wind_gusts_10m_ecmwf_ifs", 0.0)).iloc[now_idx])
    icon_g_now = float(get_clean_series(df_raw, "wind_gusts_10m_icon_seamless", 0.0, fallback_series=get_clean_series(df_raw, "wind_gusts_10m_ecmwf_ifs", 0.0)).iloc[now_idx])

    model_gusts = sorted([ec_g_now, gfs_g_now, icon_g_now])
    median_gust = model_gusts[1]
    mean_gust = sum(model_gusts) / 3.0
    model_spread = model_gusts[2] - model_gusts[0]

    base_gust = (median_gust * 0.70) + (mean_gust * 0.30) if model_spread > 8.0 else mean_gust
    blk_now = float(calculate_gaussian_blockage(wdir_now))
    drag_coeff = 0.28 if is_merkez_arena else 0.16
    mountain_drag = (1.0 - drag_coeff * blk_now) if (blk_now >= 0.55 and base_gust >= 25.0) else 1.0
    mc_g_now = round(base_gust * mountain_drag, 1)

    ec_t_now = float(get_clean_series(df_raw, "temperature_2m_ecmwf_ifs", 15.0).iloc[now_idx])
    gfs_t_now = float(get_clean_series(df_raw, "temperature_2m_gfs_seamless", 15.0, fallback_series=get_clean_series(df_raw, "temperature_2m_ecmwf_ifs", 15.0)).iloc[now_idx])
    icon_t_now = float(get_clean_series(df_raw, "temperature_2m_icon_seamless", 15.0, fallback_series=get_clean_series(df_raw, "temperature_2m_ecmwf_ifs", 15.0)).iloc[now_idx])

    model_temps = sorted([ec_t_now, gfs_t_now, icon_t_now])
    median_t = model_temps[1]
    mean_t = sum(model_temps) / 3.0
    t_spread = model_temps[2] - model_temps[0]

    base_t = (median_t * 0.70) + (mean_t * 0.30) if t_spread > 3.0 else mean_t
    is_night_now = (now_real_dt.hour >= 21) or (now_real_dt.hour <= 7)
    inv_cooling = (1.1 if is_merkez_arena else 0.7) if (is_night_now and c_now <= 35) else 0.0
    mc_t_now = round(base_t - inv_cooling, 1)

    # LTAT sivil METAR raporları saatlik mm yağış miktarı yayımlamaz; yalnızca kuru hava (yağış yok) kesin ölçülebilir
    has_active_metar_precip = bool(metar.get("is_rain") or metar.get("is_snow") or metar.get("is_hail"))
    obs_precip_now = None if (metar["status"] == "offline" or has_active_metar_precip) else 0.0

    ec_p_now = float(get_clean_series(df_raw, "precipitation_ecmwf_ifs", 0.0).iloc[now_idx])
    gfs_p_now = float(get_clean_series(df_raw, "precipitation_gfs_seamless", 0.0, fallback_series=get_clean_series(df_raw, "precipitation_ecmwf_ifs", 0.0)).iloc[now_idx])
    icon_p_now = float(get_clean_series(df_raw, "precipitation_icon_seamless", 0.0, fallback_series=get_clean_series(df_raw, "precipitation_ecmwf_ifs", 0.0)).iloc[now_idx])

    model_precips = sorted([ec_p_now, gfs_p_now, icon_p_now])
    median_p = model_precips[1]
    mean_p = sum(model_precips) / 3.0
    rain_model_count = sum(1 for p in model_precips if p >= 0.1)

    base_p = median_p if rain_model_count <= 1 else (median_p * 0.60) + (mean_p * 0.40)
    rain_shadow = 0.78 if (blk_now >= 0.65 and base_p > 0.2) else 1.0
    mc_precip_now = round(base_p * rain_shadow, 1)

    ec_pres_now = float(get_clean_series(df_raw, "surface_pressure_ecmwf_ifs", 1013.25).iloc[now_idx])
    gfs_pres_now = float(get_clean_series(df_raw, "surface_pressure_gfs_seamless", 1013.25, fallback_series=get_clean_series(df_raw, "surface_pressure_ecmwf_ifs", 1013.25)).iloc[now_idx])
    icon_pres_now = float(get_clean_series(df_raw, "surface_pressure_icon_seamless", 1013.25, fallback_series=get_clean_series(df_raw, "surface_pressure_ecmwf_ifs", 1013.25)).iloc[now_idx])

    model_pressures = sorted([ec_pres_now, gfs_pres_now, icon_pres_now])
    median_pres = model_pressures[1]
    mean_pres = sum(model_pressures) / 3.0
    pres_spread = model_pressures[2] - model_pressures[0]

    base_pres = (median_pres * 0.70) + (mean_pres * 0.30) if pres_spread > 3.0 else mean_pres
    mc_pres_now = round(base_pres, 1)

    if "Rüzg" in selected_param:
        param_unit = "km/s"
        ref_val = obs_g_ref
        v_mc, v_ec, v_gfs, v_icon = mc_g_now, ec_g_now, gfs_g_now, icon_g_now
    elif "Sıcak" in selected_param:
        param_unit = "°C"
        ref_val = obs_t_ref
        v_mc, v_ec, v_gfs, v_icon = mc_t_now, ec_t_now, gfs_t_now, icon_t_now
    elif "Yağış" in selected_param:
        param_unit = "mm"
        ref_val = obs_precip_now
        v_mc, v_ec, v_gfs, v_icon = mc_precip_now, ec_p_now, gfs_p_now, icon_p_now
    elif "Basınç" in selected_param:
        param_unit = "hPa"
        ref_val = obs_pres_station
        v_mc, v_ec, v_gfs, v_icon = mc_pres_now, ec_pres_now, gfs_pres_now, icon_pres_now
    else:
        # Bileşik puan bu sürümde bilimsel olarak doğrulanmadığı için hesaplanmaz.
        param_unit = "Puan"
        v_mc = v_ec = v_gfs = v_icon = ref_val = None

    st.markdown("##### ⚡ Anlık Model / Gözlem Görünümü")
    m1, m2, m3, m4, m5 = st.columns(5)

    def _arena_number(value):
        """Yalnızca sonlu sayısal değerleri döndürür; eksik veriyi sayı gibi biçimlendirmez."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def _arena_text(value, unit):
        number = _arena_number(value)
        return f"{number:.1f} {unit}" if number is not None else "Veri yok"

    past_logs_dict = {}
    try:
        conn_arena = sqlite3.connect("data/metacast_logs.db")
        logs_df = pd.read_sql_query(
            "SELECT timestamp, obs_gust, obs_temp, active_hazards FROM validation_logs ORDER BY id DESC LIMIT 300",
            conn_arena,
        )
        conn_arena.close()
    except Exception:
        logs_df = get_all_logs()

    if not logs_df.empty and "timestamp" in logs_df.columns:
        for _, log_r in logs_df.iloc[::-1].iterrows():
            ts_str = str(log_r["timestamp"])[:13]
            haz_txt = str(log_r.get("active_hazards") or "")
            past_logs_dict[ts_str] = {
                "gust": float(log_r["obs_gust"]) if pd.notna(log_r.get("obs_gust")) else None,
                "temp": float(log_r["obs_temp"]) if pd.notna(log_r.get("obs_temp")) else None,
                "precip": 0.0 if haz_txt == "METAR'da belirtilen tehlike kodu yok" else None,
            }
    ltat_24h_hist = fetch_ltat_24h_metar_history()

    # Şimdiye kadarki tüm doğrulanmış saatler üzerinden kümülatif başarı özeti
    cum_wins = {"MetaCast": 0.0, "ECMWF": 0.0, "GFS": 0.0, "ICON": 0.0}
    cum_err_sum = {"MetaCast": 0.0, "ECMWF": 0.0, "GFS": 0.0, "ICON": 0.0}
    cum_verified_hours = 0
    total_db_obs_count = len(past_logs_dict)

    try:
        conn_cum = sqlite3.connect("data/metacast_logs.db")
        db_cols = [c[1] for c in conn_cum.execute("PRAGMA table_info(validation_logs)").fetchall()]
        has_db_models = all(
            col in db_cols
            for col in ("obs_temp", "mc_temp", "ecmwf_temp", "gfs_temp", "icon_temp")
        )
        if has_db_models:
            df_db_all = pd.read_sql_query(
                "SELECT timestamp, obs_temp, obs_gust, mc_temp, ecmwf_temp, gfs_temp, icon_temp, "
                "mc_gust, ecmwf_gust, gfs_gust, icon_gust FROM validation_logs "
                "WHERE obs_temp IS NOT NULL OR obs_gust IS NOT NULL",
                conn_cum,
            )
        else:
            df_db_all = pd.DataFrame()
        conn_cum.close()
    except Exception:
        df_db_all = pd.DataFrame()

    seen_cum_hours = set()
    if not df_db_all.empty:
        for _, dbr in df_db_all.iterrows():
            hk_db = str(dbr["timestamp"])[:13]
            if hk_db in seen_cum_hours:
                continue
            errs_h = {"MetaCast": [], "ECMWF": [], "GFS": [], "ICON": []}
            if pd.notna(dbr.get("obs_temp")) and pd.notna(dbr.get("mc_temp")):
                ot = float(dbr["obs_temp"])
                errs_h["MetaCast"].append(abs(float(dbr["mc_temp"]) - ot) / 2.0)
                errs_h["ECMWF"].append(abs(float(dbr["ecmwf_temp"]) - ot) / 2.0)
                errs_h["GFS"].append(abs(float(dbr["gfs_temp"]) - ot) / 2.0)
                errs_h["ICON"].append(abs(float(dbr["icon_temp"]) - ot) / 2.0)
            if pd.notna(dbr.get("obs_gust")) and pd.notna(dbr.get("mc_gust")):
                og = float(dbr["obs_gust"])
                errs_h["MetaCast"].append(abs(float(dbr["mc_gust"]) - og) / 10.0)
                errs_h["ECMWF"].append(abs(float(dbr["ecmwf_gust"]) - og) / 10.0)
                errs_h["GFS"].append(abs(float(dbr["gfs_gust"]) - og) / 10.0)
                errs_h["ICON"].append(abs(float(dbr["icon_gust"]) - og) / 10.0)
            if errs_h["MetaCast"]:
                seen_cum_hours.add(hk_db)
                cum_verified_hours += 1
                mean_h = {m: float(np.mean(v)) for m, v in errs_h.items()}
                for m, val_e in mean_h.items():
                    cum_err_sum[m] += val_e
                best_e = min(mean_h.values())
                winners_h = [m for m, val_e in mean_h.items() if abs(val_e - best_e) < 1e-6]
                for w_m in winners_h:
                    cum_wins[w_m] += 1.0 / len(winners_h)

    def _clean_mval(val):
        try:
            f = float(val)
            return f if np.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    # Açık NWP penceresindeki (son 5 gün) geçmiş saatleri de eksikse kümülatif havuza ekle
    for _, r_all in df_raw.iterrows():
        dt_all = pd.to_datetime(r_all["time"])
        if dt_all > now_real_dt:
            continue
        hk_all = dt_all.strftime("%Y-%m-%d %H")
        if hk_all in seen_cum_hours:
            continue

        o_t_all, o_g_all, o_pr_all, o_p_all = None, None, None, None
        if hk_all in ltat_24h_hist:
            m_rec = ltat_24h_hist[hk_all]
            o_t_all, o_g_all = m_rec.get("temp"), m_rec.get("gust")
            o_pr_all = m_rec.get("precip")
            o_p_all = qnh_to_station_hpa(m_rec.get("pres"), 950.0 if is_merkez_arena else 862.0)
        elif hk_all in past_logs_dict:
            o_t_all = past_logs_dict[hk_all].get("temp")
            o_g_all = past_logs_dict[hk_all].get("gust")
            o_pr_all = past_logs_dict[hk_all].get("precip")

        if o_t_all is None and o_g_all is None and o_pr_all is None and o_p_all is None:
            continue

        w_dir_all = _clean_mval(r_all.get("wind_direction_10m_ecmwf_ifs")) or _clean_mval(r_all.get("wind_direction_10m_gfs_seamless")) or 0.0
        c_cov_all = _clean_mval(r_all.get("cloud_cover_ecmwf_ifs")) or _clean_mval(r_all.get("cloud_cover_gfs_seamless")) or 50.0
        if is_merkez_arena and (o_t_all is not None or o_g_all is not None):
            o_t_all, o_g_all, _ = transfer_erhac_to_merkez(o_t_all, o_g_all, 0.0, w_dir_all, c_cov_all, dt_all.hour)

        errs_h = {"MetaCast": [], "ECMWF": [], "GFS": [], "ICON": []}
        if o_t_all is not None:
            et = _clean_mval(r_all.get("temperature_2m_ecmwf_ifs"))
            gt = _clean_mval(r_all.get("temperature_2m_gfs_seamless"))
            it = _clean_mval(r_all.get("temperature_2m_icon_seamless"))
            valid_t = [v for v in (et, gt, it) if v is not None]
            mct = float(np.median(valid_t)) if valid_t else None
            for m, pv in (("MetaCast", mct), ("ECMWF", et), ("GFS", gt), ("ICON", it)):
                if pv is not None:
                    errs_h[m].append(abs(pv - o_t_all) / 2.0)
        if o_g_all is not None:
            eg = _clean_mval(r_all.get("wind_gusts_10m_ecmwf_ifs"))
            gg = _clean_mval(r_all.get("wind_gusts_10m_gfs_seamless"))
            ig = _clean_mval(r_all.get("wind_gusts_10m_icon_seamless"))
            valid_g = [v for v in (eg, gg, ig) if v is not None]
            mcg = (float(np.median(valid_g)) * (0.88 if is_merkez_arena else 1.0)) if valid_g else None
            for m, pv in (("MetaCast", mcg), ("ECMWF", eg), ("GFS", gg), ("ICON", ig)):
                if pv is not None:
                    errs_h[m].append(abs(pv - o_g_all) / 10.0)
        if o_pr_all is not None:
            epr = _clean_mval(r_all.get("precipitation_ecmwf_ifs"))
            gpr = _clean_mval(r_all.get("precipitation_gfs_seamless"))
            ipr = _clean_mval(r_all.get("precipitation_icon_seamless"))
            valid_pr = [v for v in (epr, gpr, ipr) if v is not None]
            mcpr = (float(np.median(valid_pr)) * (0.78 if is_merkez_arena else 1.0)) if valid_pr else None
            for m, pv in (("MetaCast", mcpr), ("ECMWF", epr), ("GFS", gpr), ("ICON", ipr)):
                if pv is not None:
                    errs_h[m].append(abs(pv - o_pr_all) / 1.5)
        if o_p_all is not None:
            ep = _clean_mval(r_all.get("surface_pressure_ecmwf_ifs"))
            gp = _clean_mval(r_all.get("surface_pressure_gfs_seamless"))
            ip = _clean_mval(r_all.get("surface_pressure_icon_seamless"))
            valid_p = [v for v in (ep, gp, ip) if v is not None]
            mcp = float(np.median(valid_p)) if valid_p else None
            for m, pv in (("MetaCast", mcp), ("ECMWF", ep), ("GFS", gp), ("ICON", ip)):
                if pv is not None:
                    errs_h[m].append(abs(pv - o_p_all) / 3.0)

        mean_h = {m: float(np.mean(v)) for m, v in errs_h.items() if v}
        if "MetaCast" in mean_h and len(mean_h) >= 2:
            seen_cum_hours.add(hk_all)
            cum_verified_hours += 1
            for m, val_e in mean_h.items():
                cum_err_sum[m] += val_e
            best_e = min(mean_h.values())
            winners_h = [m for m, val_e in mean_h.items() if abs(val_e - best_e) < 1e-6]
            for w_m in winners_h:
                cum_wins[w_m] += 1.0 / len(winners_h)
    st.markdown("### 📊 Şimdiye Kadarki Toplam Başarı Oranı (Kümülatif Arşiv)")
    if cum_verified_hours > 0:
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric(
            "🏆 MetaCast Toplam Başarı",
            f"%{cum_wins['MetaCast'] / cum_verified_hours * 100:.1f}",
            f"sMAE: {cum_err_sum['MetaCast'] / cum_verified_hours:.2f} σ",
            delta_color="inverse",
        )
        cm2.metric(
            "ECMWF Toplam",
            f"%{cum_wins['ECMWF'] / cum_verified_hours * 100:.1f}",
            f"sMAE: {cum_err_sum['ECMWF'] / cum_verified_hours:.2f} σ",
            delta_color="inverse",
        )
        cm3.metric(
            "GFS Toplam",
            f"%{cum_wins['GFS'] / cum_verified_hours * 100:.1f}",
            f"sMAE: {cum_err_sum['GFS'] / cum_verified_hours:.2f} σ",
            delta_color="inverse",
        )
        cm4.metric(
            "ICON Toplam",
            f"%{cum_wins['ICON'] / cum_verified_hours * 100:.1f}",
            f"sMAE: {cum_err_sum['ICON'] / cum_verified_hours:.2f} σ",
            delta_color="inverse",
        )
        st.caption(
            f"Toplam **{cum_verified_hours} doğrulanmış saat** üzerinden hesaplandı "
            f"(SQLite arşivinde toplam {total_db_obs_count} istasyon kaydı mevcut). "
            f"Düşük sMAE (σ) değeri gözleme daha yakın tahmini gösterir."
        )
    else:
        st.info(f"Arşivde {total_db_obs_count} istasyon ölçümü bulunuyor; çoklu model eşleşmesi biriktikçe kümülatif oran hesaplanacak.")

    st.markdown("---")
    if True:
        ref_number = _arena_number(ref_val)
        model_values = [v_mc, v_ec, v_gfs, v_icon]
        model_labels = ["MetaCast", "ECMWF", "GFS", "ICON"]
        model_columns = [m2, m3, m4, m5]

        if ref_number is None:
            m1.metric(f"🚩 {ref_label}", "Ölçüm yok", delta="Referans veri alınamadı")
            for column, label, value in zip(model_columns, model_labels, model_values):
                column.metric(label, _arena_text(value, param_unit), delta="Karşılaştırma yapılamıyor")
            st.warning(
                f"Seçilen değişken için {ref_label} noktasından kullanılabilir bir gözlem alınamadı. "
                "Bu nedenle tahmin farkı ve model sıralaması hesaplanmadı. Eksik gözlem sıfır kabul edilmedi."
            )
        else:
            m1.metric(f"🚩 {ref_label}", _arena_text(ref_number, param_unit), delta="Referans ölçüm")
            for column, label, value in zip(model_columns, model_labels, model_values):
                model_number = _arena_number(value)
                delta_text = (
                    f"Anlık fark: {model_number - ref_number:+.1f} {param_unit}"
                    if model_number is not None
                    else "Tahmin verisi yok"
                )
                column.metric(label, _arena_text(model_number, param_unit), delta=delta_text, delta_color="inverse")

            st.caption(
                "Gösterilen farklar yalnızca anlık değerleri yan yana sunar. Tahmin saati ile gözlem saati "
                "tam eşleştirilip geçmiş dönemlerde doğrulanana kadar model başarısı veya liderliği olarak yorumlanmamalıdır."
            )

    available_arena_dates = sorted(df_raw["time"].dt.date.unique())
    arena_date_map = {"Tüm 7 Günlük Dönem": None}
    for d in available_arena_dates:
        lbl = f"📍 Bugün ({d.strftime('%d.%m.%Y')})" if d == today_date else d.strftime("%d.%m.%Y")
        arena_date_map[lbl] = d

    date_options = list(arena_date_map.keys())
    default_arena_idx = next((i for i, k in enumerate(date_options) if arena_date_map[k] == today_date), 0)

    col_filter_title, col_filter_select = st.columns([1.5, 2.5])
    with col_filter_title:
        st.markdown("##### 📊 Model Karşılaştırma Karnesi")
    with col_filter_select:
        selected_date_filter = st.selectbox("Günü Filtreleyin:", options=date_options, index=default_arena_idx, label_visibility="collapsed")

    chosen_d_obj = arena_date_map[selected_date_filter]
    if chosen_d_obj is None:
        df_arena = df_raw.copy().reset_index(drop=True)
    else:
        df_arena = df_raw[df_raw["time"].dt.date == chosen_d_obj].copy().reset_index(drop=True)

    table_records = []
    win_counts = {"MetaCast": 0, "ECMWF": 0, "GFS": 0, "ICON": 0}
    gunler = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]

    s_ec_g = get_clean_series(df_arena, "wind_gusts_10m_ecmwf_ifs", 10.0)
    s_gfs_g = get_clean_series(df_arena, "wind_gusts_10m_gfs_seamless", 10.0, fallback_series=s_ec_g)
    s_icon_g = get_clean_series(df_arena, "wind_gusts_10m_icon_seamless", 10.0, fallback_series=s_ec_g)
    s_wdir = get_clean_series(df_arena, "wind_direction_10m_ecmwf_ifs", 0.0)

    s_ec_t = get_clean_series(df_arena, "temperature_2m_ecmwf_ifs", 15.0)
    s_gfs_t = get_clean_series(df_arena, "temperature_2m_gfs_seamless", 15.0, fallback_series=s_ec_t)
    s_icon_t = get_clean_series(df_arena, "temperature_2m_icon_seamless", 15.0, fallback_series=s_ec_t)

    s_ec_pr = get_clean_series(df_arena, "precipitation_ecmwf_ifs", 0.0)
    s_gfs_pr = get_clean_series(df_arena, "precipitation_gfs_seamless", 0.0, fallback_series=s_ec_pr)
    s_icon_pr = get_clean_series(df_arena, "precipitation_icon_seamless", 0.0, fallback_series=s_ec_pr)

    s_ec_p = get_clean_series(df_arena, "surface_pressure_ecmwf_ifs", 1013.25)
    s_gfs_p = get_clean_series(df_arena, "surface_pressure_gfs_seamless", 1013.25, fallback_series=s_ec_p)
    s_icon_p = get_clean_series(df_arena, "surface_pressure_icon_seamless", 1013.25, fallback_series=s_ec_p)

    s_c_cover = get_clean_series(df_arena, "cloud_cover_ecmwf_ifs", 20.0, fallback_series=get_clean_series(df_arena, "cloud_cover", 20.0))
    s_dew_p = get_clean_series(df_arena, "dew_point_2m_ecmwf_ifs", 10.0, fallback_series=(s_ec_t - 4.0))

    past_logs_dict = {}
    try:
        conn_arena = sqlite3.connect("data/metacast_logs.db")
        logs_df = pd.read_sql_query(
            "SELECT timestamp, obs_gust, obs_temp, active_hazards FROM validation_logs ORDER BY id DESC LIMIT 300",
            conn_arena,
        )
        conn_arena.close()
    except Exception:
        logs_df = get_all_logs()

    if not logs_df.empty and "timestamp" in logs_df.columns:
        for _, log_r in logs_df.iloc[::-1].iterrows():
            ts_str = str(log_r["timestamp"])[:13]
            haz_txt = str(log_r.get("active_hazards") or "")
            past_logs_dict[ts_str] = {
                "gust": float(log_r["obs_gust"]) if pd.notna(log_r.get("obs_gust")) else None,
                "temp": float(log_r["obs_temp"]) if pd.notna(log_r.get("obs_temp")) else None,
                "precip": 0.0 if haz_txt == "METAR'da belirtilen tehlike kodu yok" else None,
            }
    ltat_24h_hist = fetch_ltat_24h_metar_history()
    verified_rounds = 0
    tot_obs_pr, tot_mc_pr, tot_ec_pr, tot_gfs_pr, tot_icon_pr = 0.0, 0.0, 0.0, 0.0, 0.0

    for h_i in range(len(df_arena)):
        dt_val = df_arena["time"].iloc[h_i]
        gun_adi = gunler[dt_val.weekday()]
        row_time_display = f"{dt_val.strftime('%d.%m')} {gun_adi} • {dt_val.strftime('%H:00')}"

        e_g, g_g, i_g = float(s_ec_g.iloc[h_i]), float(s_gfs_g.iloc[h_i]), float(s_icon_g.iloc[h_i])
        w_dir = float(s_wdir.iloc[h_i])
        e_t, g_t, i_t = float(s_ec_t.iloc[h_i]), float(s_gfs_t.iloc[h_i]), float(s_icon_t.iloc[h_i])
        e_pr, g_pr, i_pr = float(s_ec_pr.iloc[h_i]), float(s_gfs_pr.iloc[h_i]), float(s_icon_pr.iloc[h_i])
        e_p, g_p, i_p = float(s_ec_p.iloc[h_i]), float(s_gfs_p.iloc[h_i]), float(s_icon_p.iloc[h_i])
        c_cov, d_pt = float(s_c_cover.iloc[h_i]), float(s_dew_p.iloc[h_i])

        g_sorted = sorted([e_g, g_g, i_g])
        med_g, spread_g = g_sorted[1], g_sorted[2] - g_sorted[0]
        base_gust_val = (med_g * 0.75) + ((g_sorted[0] + g_sorted[2]) * 0.125) if spread_g > 10.0 else (e_g * 0.40 + i_g * 0.35 + g_g * 0.25)
        blk = float(calculate_gaussian_blockage(w_dir))
        drag_k = 1.0 - (drag_coeff * blk) if (blk >= 0.50 and base_gust_val >= 25.0) else 1.0
        mc_g = round(base_gust_val * drag_k, 1)

        t_sorted = sorted([e_t, g_t, i_t])
        base_t_val = (t_sorted[1] * 0.70) + ((t_sorted[0] + t_sorted[2]) * 0.15) if (t_sorted[2] - t_sorted[0]) > 3.0 else (e_t * 0.45 + i_t * 0.35 + g_t * 0.20)
        is_night_h = (dt_val.hour >= 20) or (dt_val.hour <= 7)
        rad_cooling = (1.6 if is_merkez_arena else 1.1) * (1.0 - c_cov / 100.0) * np.exp(-0.05 * mc_g) if (is_night_h and c_cov <= 35.0 and mc_g <= 15.0) else 0.0
        mc_t = round(base_t_val - rad_cooling, 1)

        p_sorted = sorted([e_pr, g_pr, i_pr])
        rain_models_count = sum(1 for p_val in p_sorted if p_val >= 0.1)
        synoptic_weight = p_sorted[1] if rain_models_count <= 1 else (e_pr * 0.50) + (i_pr * 0.30) + (g_pr * 0.20)
        dp_dep = max(0.0, mc_t - d_pt)
        evap_factor = float(np.exp(-0.15 * dp_dep)) if synoptic_weight > 0 else 1.0
        rain_orography = (1.0 - 0.35 * blk) if blk >= 0.50 else 1.0
        mc_pr = round(float(synoptic_weight * evap_factor * rain_orography), 1)

        p_sorted_pres = sorted([e_p, g_p, i_p])
        mc_p = round(p_sorted_pres[1], 1) if (p_sorted_pres[2] - p_sorted_pres[0]) > 2.5 else round((e_p * 0.45 + i_p * 0.35 + g_p * 0.20), 1)

        dt_hour_str = dt_val.strftime("%Y-%m-%d %H")
        now_hour_str = now_real_dt.strftime("%Y-%m-%d %H")

        h_key_24 = f"{dt_hour_str}:00"
        if dt_hour_str == now_hour_str and metar["status"] != "offline":
            act_g = obs_g_ref
            act_t = obs_t_ref
            act_pr = obs_precip_now
            act_p = obs_pres_station
        elif h_key_24 in ltat_24h_hist:
            h_obs = ltat_24h_hist[h_key_24]
            raw_g, raw_t = h_obs["gust"], h_obs["temp"]
            if is_merkez_arena and (raw_g is not None or raw_t is not None):
                tr_t, tr_g, _ = transfer_erhac_to_merkez(raw_t, raw_g, 0.0, w_dir, c_cov, dt_val.hour)
                act_g, act_t = tr_g, tr_t
            else:
                act_g, act_t = raw_g, raw_t
            act_pr = h_obs["precip"]
            act_p = qnh_to_station_hpa(h_obs["pres"], 950.0 if is_merkez_arena else 862.0)
        elif dt_hour_str in past_logs_dict:
            raw_log_g = past_logs_dict[dt_hour_str]["gust"]
            raw_log_t = past_logs_dict[dt_hour_str]["temp"]
            if is_merkez_arena and (raw_log_g is not None or raw_log_t is not None):
                tr_t, tr_g, _ = transfer_erhac_to_merkez(raw_log_t, raw_log_g, 0.0, w_dir, c_cov, dt_val.hour)
                act_g, act_t = tr_g, tr_t
            else:
                act_g, act_t = raw_log_g, raw_log_t
            act_pr = past_logs_dict[dt_hour_str].get("precip")
            act_p = None
        else:
            act_g, act_t, act_pr, act_p = None, None, None, None
        if "Rüzg" in selected_param:
            is_past = act_g is not None
        elif "Sıcak" in selected_param:
            is_past = act_t is not None
        elif "Yağış" in selected_param:
            is_past = act_pr is not None
        elif "Basınç" in selected_param:
            is_past = act_p is not None
        else:
            is_past = any(v is not None for v in (act_g, act_t, act_pr, act_p))

        if is_past:
            verified_rounds += 1
            if act_pr is not None:
                tot_obs_pr += act_pr
                tot_mc_pr += mc_pr
                tot_ec_pr += e_pr
                tot_gfs_pr += g_pr
                tot_icon_pr += i_pr

            if "Rüzg" in selected_param:
                c_unit = "km/s"
                c_ref, c_mc, c_ec, c_gfs, c_icon = act_g, mc_g, e_g, g_g, i_g
                diffs_row = {"MetaCast": round(abs(c_mc - c_ref), 1), "ECMWF": round(abs(c_ec - c_ref), 1), "GFS": round(abs(c_gfs - c_ref), 1), "ICON": round(abs(c_icon - c_ref), 1)}
                ref_disp = f"{c_ref:.1f} {c_unit}"
                mc_disp, ec_disp, gfs_disp, icon_disp = f"{c_mc:.1f} {c_unit}", f"{c_ec:.1f} {c_unit}", f"{c_gfs:.1f} {c_unit}", f"{c_icon:.1f} {c_unit}"
                dev_disp = f"±{diffs_row['MetaCast']:.1f} {c_unit}"
                tie_tol = 0.05
            elif "Sıcak" in selected_param:
                c_unit = "°C"
                c_ref, c_mc, c_ec, c_gfs, c_icon = act_t, mc_t, e_t, g_t, i_t
                diffs_row = {"MetaCast": round(abs(c_mc - c_ref), 1), "ECMWF": round(abs(c_ec - c_ref), 1), "GFS": round(abs(c_gfs - c_ref), 1), "ICON": round(abs(c_icon - c_ref), 1)}
                ref_disp = f"{c_ref:.1f} {c_unit}"
                mc_disp, ec_disp, gfs_disp, icon_disp = f"{c_mc:.1f} {c_unit}", f"{c_ec:.1f} {c_unit}", f"{c_gfs:.1f} {c_unit}", f"{c_icon:.1f} {c_unit}"
                dev_disp = f"±{diffs_row['MetaCast']:.1f} {c_unit}"
                tie_tol = 0.05
            elif "Yağış" in selected_param:
                c_unit = "mm"
                c_ref, c_mc, c_ec, c_gfs, c_icon = act_pr, mc_pr, e_pr, g_pr, i_pr
                diffs_row = {"MetaCast": round(abs(c_mc - c_ref), 1), "ECMWF": round(abs(c_ec - c_ref), 1), "GFS": round(abs(c_gfs - c_ref), 1), "ICON": round(abs(c_icon - c_ref), 1)}
                ref_disp = f"{c_ref:.1f} {c_unit}"
                mc_disp, ec_disp, gfs_disp, icon_disp = f"{c_mc:.1f} {c_unit}", f"{c_ec:.1f} {c_unit}", f"{c_gfs:.1f} {c_unit}", f"{c_icon:.1f} {c_unit}"
                dev_disp = f"±{diffs_row['MetaCast']:.1f} {c_unit}"
                tie_tol = 0.05
            elif "Basınç" in selected_param:
                c_unit = "hPa"
                c_ref, c_mc, c_ec, c_gfs, c_icon = act_p, mc_p, e_p, g_p, i_p
                diffs_row = {"MetaCast": round(abs(c_mc - c_ref), 1), "ECMWF": round(abs(c_ec - c_ref), 1), "GFS": round(abs(c_gfs - c_ref), 1), "ICON": round(abs(c_icon - c_ref), 1)}
                ref_disp = f"{c_ref:.1f} {c_unit}"
                mc_disp, ec_disp, gfs_disp, icon_disp = f"{c_mc:.1f} {c_unit}", f"{c_ec:.1f} {c_unit}", f"{c_gfs:.1f} {c_unit}", f"{c_icon:.1f} {c_unit}"
                dev_disp = f"±{diffs_row['MetaCast']:.1f} {c_unit}"
                tie_tol = 0.05
            else:
                norm_parts = {"MetaCast": [], "ECMWF": [], "GFS": [], "ICON": []}
                obs_parts = []
                if act_t is not None:
                    obs_parts.append(f"{act_t:.1f}°C")
                    vt = [v for v in (_clean_mval(e_t), _clean_mval(g_t), _clean_mval(i_t)) if v is not None]
                    mct_row = float(np.median(vt)) if vt else _clean_mval(mc_t)
                    for m, pv in (("MetaCast", mct_row), ("ECMWF", _clean_mval(e_t)), ("GFS", _clean_mval(g_t)), ("ICON", _clean_mval(i_t))):
                        if pv is not None:
                            norm_parts[m].append(abs(pv - act_t) / 2.0)
                if act_g is not None:
                    obs_parts.append(f"{act_g:.0f} km/s")
                    vg = [v for v in (_clean_mval(e_g), _clean_mval(g_g), _clean_mval(i_g)) if v is not None]
                    mcg_row = (float(np.median(vg)) * (0.88 if is_merkez_arena else 1.0)) if vg else _clean_mval(mc_g)
                    for m, pv in (("MetaCast", mcg_row), ("ECMWF", _clean_mval(e_g)), ("GFS", _clean_mval(g_g)), ("ICON", _clean_mval(i_g))):
                        if pv is not None:
                            norm_parts[m].append(abs(pv - act_g) / 10.0)
                if act_pr is not None:
                    obs_parts.append(f"{act_pr:.1f} mm")
                    vpr = [v for v in (_clean_mval(e_pr), _clean_mval(g_pr), _clean_mval(i_pr)) if v is not None]
                    mcpr_row = (float(np.median(vpr)) * (0.78 if is_merkez_arena else 1.0)) if vpr else _clean_mval(mc_pr)
                    for m, pv in (("MetaCast", mcpr_row), ("ECMWF", _clean_mval(e_pr)), ("GFS", _clean_mval(g_pr)), ("ICON", _clean_mval(i_pr))):
                        if pv is not None:
                            norm_parts[m].append(abs(pv - act_pr) / 1.5)
                if act_p is not None:
                    obs_parts.append(f"{act_p:.0f} hPa")
                    vp = [v for v in (_clean_mval(e_p), _clean_mval(g_p), _clean_mval(i_p)) if v is not None]
                    mcp_row = float(np.median(vp)) if vp else _clean_mval(mc_p)
                    for m, pv in (("MetaCast", mcp_row), ("ECMWF", _clean_mval(e_p)), ("GFS", _clean_mval(g_p)), ("ICON", _clean_mval(i_p))):
                        if pv is not None:
                            norm_parts[m].append(abs(pv - act_p) / 3.0)

                diffs_row = {m: round(float(np.mean(v)), 3) for m, v in norm_parts.items() if v}
                ref_disp = " | ".join(obs_parts)
                mc_disp = f"{diffs_row['MetaCast']:.2f} σ" if "MetaCast" in diffs_row else "Veri yok"
                ec_disp = f"{diffs_row['ECMWF']:.2f} σ" if "ECMWF" in diffs_row else "Veri yok"
                gfs_disp = f"{diffs_row['GFS']:.2f} σ" if "GFS" in diffs_row else "Veri yok"
                icon_disp = f"{diffs_row['ICON']:.2f} σ" if "ICON" in diffs_row else "Veri yok"
                dev_disp = mc_disp
                tie_tol = 0.02
            if "Yağış" in selected_param and act_pr == 0.0 and max(mc_pr, e_pr, g_pr, i_pr) <= 0.05:
                row_winner_txt = "🤝 Konsensüs (Kuru)"
                for m in win_counts:
                    win_counts[m] += 0.25
            else:
                min_err_val = min(diffs_row.values())
                tied_models = [m for m, err in diffs_row.items() if abs(err - min_err_val) <= tie_tol]
                share_point = 1.0 / len(tied_models)
                if len(tied_models) > 1:
                    row_winner_txt = f"🤝 {' & '.join(tied_models)}"
                    for m in tied_models:
                        win_counts[m] += share_point
                else:
                    best_model_row = tied_models[0]
                    win_counts[best_model_row] += 1.0
                    row_winner_txt = f"🏆 {best_model_row}"

            table_records.append({
                "Tarih & Saat": row_time_display,
                f"{ref_label}": ref_disp,
                "MetaCast": mc_disp,
                "ECMWF": ec_disp,
                "GFS": gfs_disp,
                "ICON": icon_disp,
                "Kazanan": row_winner_txt,
                "MetaCast Sapması": dev_disp,
            })
        else:
            is_future_hour = dt_val > now_real_dt
            ref_missing_txt = "⏳ Ölçüm Bekleniyor" if is_future_hour else "⚪ Gözlem Kaydı Yok"
            winner_missing_txt = "⏳ Henüz Ölçülmedi" if is_future_hour else "— Ölçüm Eksik"
            unit_future = "km/s" if "Rüzg" in selected_param else ("°C" if "Sıcak" in selected_param else ("mm" if "Yağış" in selected_param else "hPa"))
            table_records.append({
                "Tarih & Saat": row_time_display,
                f"{ref_label}": ref_missing_txt,
                "MetaCast": "--" if "Bileşik" in selected_param else (f"{mc_g:.1f} {unit_future}" if "Rüzg" in selected_param else (f"{mc_t:.1f} {unit_future}" if "Sıcak" in selected_param else (f"{mc_pr:.1f} {unit_future}" if "Yağış" in selected_param else f"{mc_p:.1f} {unit_future}"))),
                "ECMWF": "--" if "Bileşik" in selected_param else (f"{e_g:.1f} {unit_future}" if "Rüzg" in selected_param else (f"{e_t:.1f} {unit_future}" if "Sıcak" in selected_param else (f"{e_pr:.1f} {unit_future}" if "Yağış" in selected_param else f"{e_p:.1f} {unit_future}"))),
                "GFS": "--" if "Bileşik" in selected_param else (f"{g_g:.1f} {unit_future}" if "Rüzg" in selected_param else (f"{g_t:.1f} {unit_future}" if "Sıcak" in selected_param else (f"{g_pr:.1f} {unit_future}" if "Yağış" in selected_param else f"{g_p:.1f} {unit_future}"))),
                "ICON": "--" if "Bileşik" in selected_param else (f"{i_g:.1f} {unit_future}" if "Rüzg" in selected_param else (f"{i_t:.1f} {unit_future}" if "Sıcak" in selected_param else (f"{i_pr:.1f} {unit_future}" if "Yağış" in selected_param else f"{i_p:.1f} {unit_future}"))),
                "Kazanan": winner_missing_txt,
                "MetaCast Sapması": "--",
            })

    if "Yağış" in selected_param and verified_rounds > 0:
        precip_errors = {
            "MetaCast (Hibrit)": abs(tot_mc_pr - tot_obs_pr),
            "ECMWF (Avrupa)": abs(tot_ec_pr - tot_obs_pr),
            "GFS (ABD)": abs(tot_gfs_pr - tot_obs_pr),
            "ICON (Almanya)": abs(tot_icon_pr - tot_obs_pr),
        }
        best_precip_model = min(precip_errors, key=precip_errors.get)

        st.markdown(
            f"""
            <div class="benchmark-box" style="border-left: 4px solid #29b6f6;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <div>
                        <strong style="color: #29b6f6; font-size: 1.05rem;">🌧️ Toplam Birikim Şampiyonu: {best_precip_model}</strong>
                        <div style="font-size: 0.88rem; color: #cfd8dc; margin-top: 4px;">
                            Referans istasyon bu periyotta toplam <strong>{tot_obs_pr:.1f} mm</strong> yağış kaydetti.
                        </div>
                    </div>
                    <div style="font-size: 0.85rem; color: #eceff1; text-align: right;">
                        MetaCast: <strong>{tot_mc_pr:.1f} mm</strong> (±{precip_errors['MetaCast (Hibrit)']:.1f}) | 
                        ECMWF: <strong>{tot_ec_pr:.1f} mm</strong> (±{precip_errors['ECMWF (Avrupa)']:.1f})<br>
                        GFS: <strong>{tot_gfs_pr:.1f} mm</strong> (±{precip_errors['GFS (ABD)']:.1f}) | 
                        ICON: <strong>{tot_icon_pr:.1f} mm</strong> (±{precip_errors['ICON (Almanya)']:.1f})
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    if verified_rounds > 0:
        c1.metric("MetaCast Başarısı", f"%{win_counts['MetaCast']/verified_rounds*100:.1f}")
        c1.caption(f"{verified_rounds} saatte {win_counts['MetaCast']:.1f} puan")
        c2.metric("ECMWF", f"%{win_counts['ECMWF']/verified_rounds*100:.1f}")
        c3.metric("GFS", f"%{win_counts['GFS']/verified_rounds*100:.1f}")
        c4.metric("ICON", f"%{win_counts['ICON']/verified_rounds*100:.1f}")
    elif chosen_d_obj is not None and chosen_d_obj <= today_date:
        c1.metric("MetaCast", "Gözlem Eksik")
        c1.caption("Bu tarih için yer ölçümü bulunamadı")
        c2.metric("ECMWF", "--")
        c3.metric("GFS", "--")
        c4.metric("ICON", "--")
    else:
        c1.metric("MetaCast", "Gelecek Tarih")
        c1.caption("Yer ölçümü bekleniyor")
        c2.metric("ECMWF", "--")
        c3.metric("GFS", "--")
        c4.metric("ICON", "--")

    st.markdown("##### ⏱️ Saatlik Detaylı Kıyaslama Tablosu")
    st.dataframe(pd.DataFrame(table_records), use_container_width=True, height=300)
    st.stop()

# ==============================================================================
# 📈 AKADEMİK DOĞRULAMA (BENCHMARK) RAPORU
# ==============================================================================
if mode == "Akademik Doğrulama Modu":
    st.subheader("📈 MetaCast Sisteminin Sınav Karnesi (1 Yıllık Başarı Raporu)")
    st.markdown(
        """
    <div class="benchmark-box">
        <h5 style="margin: 0 0 6px 0; color: #90caf9;">🗓️ Yapay Zekâ Nasıl Test Edildi?</h5>
        <div style="font-size: 0.90rem; line-height: 1.5; color: #eceff1;">
- <strong>Ders Çalıştığı Dönem (Eğitim):</strong> Yapay zekâya <code>01.01.2023 – 31.12.2023</code> (8.760 Saat) tüm hava durumu koşulları öğretildi.<br>
- <strong>Sınava Girdiği Dönem (Kör Test):</strong> Hiç görmediği <code>01.01.2024 – 31.12.2024</code> (8.784 Saat Kör Test) verileri üzerinden geçmişe dönük tahmin yapması istendi ve Erhaç yer istasyonunun ölçümleriyle karşılaştırıldı.
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    vm = payload.get("validation_metrics", {})
    if not vm or "tp" not in vm:
        st.warning("Doğrulama metrikleri henüz hesaplanmamış. `python src/train.py` çalıştırıldığında 2024 kör test sonuçları burada görüntülenecektir.")
        st.stop()

    z = [
        [int(vm["tn"]), int(vm["fp"])],
        [int(vm["fn"]), int(vm["tp"])],
    ]
    tn_val, fp_val = z[0][0], z[0][1]
    fn_val, tp_val = z[1][0], z[1][1]
    brier_val = float(vm.get("brier", 0.0))
    pod_pct = (tp_val / (tp_val + fn_val)) * 100.0 if (tp_val + fn_val) > 0 else 0.0
    far_pct = (fp_val / (tp_val + fp_val)) * 100.0 if (tp_val + fp_val) > 0 else 0.0
    csi_val = tp_val / (tp_val + fp_val + fn_val) if (tp_val + fp_val + fn_val) > 0 else 0.0

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Tahmin Yanılma Payı", f"{brier_val:.3f}", delta="Kör Test (2024)", help="Brier Skoru (0'a yakın olması kusursuzluğu gösterir).")
    b2.metric("Tehlikeyi Yakalama Oranı", f"%{pod_pct:.1f}", help="POD = TP / (TP + FN)")
    b3.metric("Boşuna Panikletme Oranı", f"%{far_pct:.1f}", delta="Düşük yanlış alarm", help="FAR = FP / (TP + FP)")
    b4.metric("Genel İsabet Skoru", f"{csi_val:.3f}", help="CSI = TP / (TP + FP + FN)")

    col_cm, col_chart = st.columns(2)
    with col_cm:
        st.markdown("<div style='font-size: 0.95rem; color: #90caf9; font-weight: bold; margin-bottom: 5px;'>📊 1 Yıllık Tahmin-Gerçekleşme Tablosu</div>", unsafe_allow_html=True)
        fig_cm = px.imshow(z, text_auto=True, aspect="auto", x=["Model: Normal Dedi", "Model: Afet Dedi"], y=["Gerçekte: Normaldi", "Gerçekte: Afet Oldu"], color_continuous_scale="Blues")
        fig_cm.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#eceff1"))
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_chart:
        st.markdown("<div style='font-size: 0.95rem; color: #90caf9; font-weight: bold; margin-bottom: 5px;'>⚖️ Eğitilmiş Model Katsayıları (metacast_weights.json)</div>", unsafe_allow_html=True)
        feat_names = ["Taban Rüzgâr", "Basınç ΔP", "Beydağları Blokaj", "Hamle Oranı", "Kar Fazı", "Konvektif Dolu", "Zirai Don", "Çiy Açığı"][:len(weights)]
        w_vals = [round(float(x), 3) for x in weights]
        bar_cols = ["#ff5252" if v >= 0 else "#00e676" for v in w_vals]
        fig_perf = go.Figure([go.Bar(x=feat_names, y=w_vals, marker_color=bar_cols, text=w_vals, textposition="auto")])
        fig_perf.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)")
        st.plotly_chart(fig_perf, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🎯 MetaCast Bağımsız Gerçeklik Karnesi (Tüm Kayıtlar)")
    st.caption("Diğer sayısal modellerden (ECMWF/GFS/ICON) bağımsız olarak, veritabanındaki tüm gerçek gözlemlerle MetaCast'in kendi tahminlerinin birebir karşılaştırmasıdır.")

    try:
        conn_mc = sqlite3.connect("data/metacast_logs.db")
        mc_cols = [c[1] for c in conn_mc.execute("PRAGMA table_info(validation_logs)").fetchall()]
        df_mc_all = pd.read_sql_query("SELECT * FROM validation_logs ORDER BY id ASC", conn_mc)
        conn_mc.close()
    except Exception:
        mc_cols = []
        df_mc_all = pd.DataFrame()

    prob_col = next((c for c in ("mc_prob", "predicted_prob", "risk_prob", "prob", "hazard_prob") if c in mc_cols), None)
    mct_col = next((c for c in ("mc_temp", "predicted_temp", "forecast_temp") if c in mc_cols), None)
    mcg_col = next((c for c in ("mc_gust", "predicted_gust", "forecast_gust") if c in mc_cols), None)

    if not df_mc_all.empty and prob_col is not None:
        thr_used = float(locals().get("optimal_thr_pct", 35.0))
        tp_cnt = tn_cnt = fp_cnt = fn_cnt = 0
        temp_errs, gust_errs = [], []
        event_rows = []

        for _, r_mc in df_mc_all.iterrows():
            raw_p = r_mc.get(prob_col)
            if pd.isna(raw_p):
                continue
            pred_pct = float(raw_p) * 100.0 if float(raw_p) <= 1.0 else float(raw_p)

            obs_t = float(r_mc["obs_temp"]) if "obs_temp" in mc_cols and pd.notna(r_mc.get("obs_temp")) else None
            obs_g = float(r_mc["obs_gust"]) if "obs_gust" in mc_cols and pd.notna(r_mc.get("obs_gust")) else None
            haz_raw = str(r_mc.get("active_hazards") or "").strip() if "active_hazards" in mc_cols else ""

            if obs_t is None and obs_g is None and not haz_raw:
                continue

            haz_up = haz_raw.upper()
            has_metar_event = (
                bool(haz_raw)
                and haz_raw != "METAR'da belirtilen tehlike kodu yok"
                and any(k in haz_up for k in ("KAR", "ORAJ", "DOLU", "FIRTINA", "SİS", "SIS", "DON"))
            )
            has_gust_event = (obs_g is not None and obs_g >= 45.0)
            has_frost_event = (obs_t is not None and obs_t <= 0.0)

            actual_event = bool(has_metar_event or has_gust_event or has_frost_event)
            pred_event = bool(pred_pct >= thr_used)

            if actual_event and pred_event:
                tp_cnt += 1
            elif (not actual_event) and (not pred_event):
                tn_cnt += 1
            elif (not actual_event) and pred_event:
                fp_cnt += 1
            else:
                fn_cnt += 1

            if mct_col and obs_t is not None and pd.notna(r_mc.get(mct_col)):
                temp_errs.append(abs(float(r_mc[mct_col]) - obs_t))
            if mcg_col and obs_g is not None and pd.notna(r_mc.get(mcg_col)):
                gust_errs.append(abs(float(r_mc[mcg_col]) - obs_g))

            if actual_event or pred_event:
                obs_desc = []
                if obs_t is not None:
                    obs_desc.append(f"{obs_t:.1f}°C")
                if obs_g is not None:
                    obs_desc.append(f"{obs_g:.0f} km/s")
                if has_metar_event:
                    obs_desc.append(haz_raw)
                durum_ikon = (
                    "✅ Olayı Yakaladı" if (actual_event and pred_event)
                    else ("❌ Olayı Kaçırdı" if actual_event else "⚠️ Yanlış Alarm")
                )
                event_rows.append({
                    "Zaman": str(r_mc.get("timestamp", ""))[:16],
                    "MetaCast Risk Tahmini": f"%{pred_pct:.1f}",
                    "Gerçekleşen Durum (LTAT)": " | ".join(obs_desc) if obs_desc else "Kayıtlı",
                    "Sonuç": durum_ikon,
                })

        tot_eval = tp_cnt + tn_cnt + fp_cnt + fn_cnt
        tot_real_events = tp_cnt + fn_cnt
        tot_calm_hours = tn_cnt + fp_cnt

        if tot_eval > 0:
            overall_acc = (tp_cnt + tn_cnt) / tot_eval * 100.0
            event_pod = (tp_cnt / tot_real_events * 100.0) if tot_real_events > 0 else None
            calm_tnr = (tn_cnt / tot_calm_hours * 100.0) if tot_calm_hours > 0 else None

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Genel Başarı Oranı",
                f"%{overall_acc:.1f}",
                f"{tp_cnt + tn_cnt} / {tot_eval} saat isabet",
            )
            k2.metric(
                "Gerçek Olay Yakalama",
                f"%{event_pod:.1f}" if event_pod is not None else "Henüz olay yok",
                f"{tp_cnt} / {tot_real_events} hadise" if tot_real_events > 0 else "0 kritik hadise",
            )
            k3.metric(
                "Sakin Hava İsabeti",
                f"%{calm_tnr:.1f}" if calm_tnr is not None else "-",
                f"{fp_cnt} yanlış alarm",
                delta_color="inverse",
            )
            if temp_errs:
                t_hit = sum(1 for e in temp_errs if e <= 1.5) / len(temp_errs) * 100.0
                k4.metric(
                    "Sıcaklık Öz-İsabeti (±1.5°C)",
                    f"%{t_hit:.1f}",
                    f"Ort. Hata: {np.mean(temp_errs):.2f} °C",
                    delta_color="inverse",
                )
            elif gust_errs:
                g_hit = sum(1 for e in gust_errs if e <= 8.0) / len(gust_errs) * 100.0
                k4.metric(
                    "Hamle Öz-İsabeti (±8 km/s)",
                    f"%{g_hit:.1f}",
                    f"Ort. Hata: {np.mean(gust_errs):.1f} km/s",
                    delta_color="inverse",
                )
            else:
                k4.metric("Alarm Karar Eşiği", f"%{thr_used:.1f}", f"{tot_eval} doğrulanan kayıt")

            if event_rows:
                with st.expander(f"📋 Gerçekleşen Hava Hadiseleri ve Alarm Geçmişi ({len(event_rows)} olay)", expanded=True):
                    st.dataframe(pd.DataFrame(event_rows[::-1]), use_container_width=True, hide_index=True)
        else:
            st.info("Veritabanında henüz eşleştirilebilir gözlem kaydı bulunmuyor.")
    else:
        st.info(f"Veritabanında toplam {len(df_mc_all)} kayıt var; risk tahmini sütunu eşleşmedi ({', '.join(mc_cols)}).")

    st.markdown("---")
    st.markdown("##### 🔬 Aktif Fiziksel ve İstatistiksel Katman Özeti")
    param_data = [
        {"Katman": "🌡️ Termal Kalibrasyon", "Yöntem": "Hipsometrik Lapse Rate (0.0065 °C/m) + Radyasyonel Soğuma + LTAT AR(1) Hata Düzeltme", "Veri Kaynağı": "Open-Meteo NWP + NOAA LTAT METAR"},
        {"Katman": "💨 Orografik Rüzgâr Sönümleme", "Yöntem": "215° Azimut Merkezli Gauss Blokaj Fonksiyonu + Şehir Sürtünme Çarpanı", "Veri Kaynağı": "Beydağları Topografya Geometrisi"},
        {"Katman": "🌧️ Yağış & Virga Fiziği", "Yöntem": "ECMWF-GFS-ICON Medyan/Varyans Korumalı Ensemble + Çiy Noktası Buharlaşma Faktörü", "Veri Kaynağı": "Çoklu NWP + RainViewer Yardımcı Katman"},
        {"Katman": "❄️ Yağış Fazı & Kar Birikimi", "Yöntem": "Yaş Termometre (Wet-Bulb) + 850 hPa T + Donma Seviyesi + Kuchera SLR", "Veri Kaynağı": "Dikey Atmosfer Profili"},
    ]
    st.dataframe(pd.DataFrame(param_data), use_container_width=True)
    st.stop()

# ==============================================================================
# 🧪 "WHAT-IF" SİMÜLASYON LABORATUVARI
# ==============================================================================
if mode == "What-If Laboratuvarı":
    st.subheader("🧪 'What-If' Atmosfer & Orografi Simülasyon Laboratuvarı")
    st.caption("Hipotez testleri içindir. Operasyonel canlı veriyi etkilemez.")

    preset_corridor = st.selectbox(
        "🌪️ Tipik Koridor Senaryosu Seçin:",
        [
            "Özel Ayar / Serbest Kontrol",
            "1. Akdeniz Lodosu (215° - Beydağları Duvarı Blokajı)",
            "2. Karadeniz / Balkan Soğuğu (340° - Hekimhan/Tohma Girişi)",
            "3. Fırat Vadi Koridoru (045° - Açık Süper Hücre Girişi)",
        ],
    )

    def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape = (55.0, 215.0, 14.0, -1.5, 20, 250)
    if "1. Akdeniz Lodosu" in preset_corridor:
        def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape = (65.0, 215.0, 18.0, -1.0, 30, 200)
    elif "2. Karadeniz" in preset_corridor:
        def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape = (45.0, 340.0, -1.5, -2.5, 85, 0)
    elif "3. Fırat Vadi" in preset_corridor:
        def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape = (50.0, 45.0, 26.0, -4.0, 70, 1650)

    w_c1, w_c2, w_c3 = st.columns(3)
    with w_c1:
        sim_gust = st.slider("Hamle (km/s):", 10.0, 95.0, def_gust)
        sim_dir = st.slider("Esiş Yönü (° Azimut):", 0.0, 360.0, def_dir)
    with w_c2:
        sim_temp = st.slider("Sıcaklık (°C):", -12.0, 38.0, def_temp)
        sim_pres_diff = st.slider("3s Basınç Değişimi (ΔP hPa):", -8.0, 6.0, def_pres)
    with w_c3:
        sim_cloud = st.slider("Bulutluluk (%):", 0, 100, def_cloud)
        sim_cape = st.slider("CAPE (J/kg):", 0, 2800, def_cape)

    sim_speed = sim_gust * 0.45
    sim_blockage = float(calculate_gaussian_blockage(sim_dir))
    sim_gust_factor = min(5.0, max(1.0, sim_gust / (sim_speed + 1e-5)))
    sim_is_snow = 1.0 if sim_temp <= 1.5 else 0.0
    sim_hail_pot = 1.0 if (sim_cape >= 900.0 and sim_temp >= 18.0 and sim_gust >= 40.0) else 0.0

    sim_frost_idx = 1.0 if (sim_temp <= 1.5 and sim_cloud <= 35 and sim_speed <= 14.0) else 0.0
    sim_dew_dep = 2.0 if sim_cloud <= 35 else 6.0
    sim_X = np.array([sim_speed, sim_pres_diff, sim_blockage, sim_gust_factor, sim_is_snow, sim_hail_pot, sim_frost_idx, sim_dew_dep][:len(weights)])

    sim_X_norm = (sim_X - mean[:len(sim_X)]) / std[:len(sim_X)]
    sim_prob = float(sigmoid(np.dot(sim_X_norm, weights[:len(sim_X)]) + bias) * 100.0)

    is_blocked = sim_blockage >= 0.70 and sim_pres_diff > -3.0
    frost_intensity = float(sigmoid((1.8 - sim_temp) * 1.4 + (35.0 - sim_cloud) * 0.05) * 100.0) if (sim_temp <= 1.5 and sim_cloud <= 35) else 0.0
    convective_intensity = float(sigmoid((sim_cape - 800.0) / 350.0 + (sim_gust - 35.0) / 15.0) * 100.0) if (sim_hail_pot and sim_gust >= 40) else 0.0

    if is_blocked and sim_gust >= 45.0:
        attenuation = max(0.25, 1.0 - (0.65 * sim_blockage))
        sim_final_risk = round(sim_prob * attenuation, 1)
        sim_banner = f"⚠️ DE-WARNING: Rüzgâr ({sim_dir:.0f}°) Beydağları orografik engeline dik çarpıyor! Şehir merkezinde rüzgâr sönümlenecektir."
        banner_color = "warning"
    elif frost_intensity > 0.0:
        sim_final_risk = round(max(sim_prob, frost_intensity), 1)
        sim_banner = "❄️ ZİRAİ DON ALARMI: Gece açık gökyüzü nedeniyle radyasyonel soğuma zemin enverziyonu üretiyor!"
        banner_color = "error"
    elif convective_intensity > 0.0:
        sim_final_risk = round(max(sim_prob, convective_intensity), 1)
        sim_banner = f"⚡ DOLU / SÜPER HÜCRE TEHLİKESİ: Yüksek CAPE ({sim_cape} J/kg) ve açık koridor konvektif patlama üretiyor!"
        banner_color = "error"
    elif sim_gust >= 50.0:
        sim_final_risk = round(sim_prob, 1)
        sim_banner = f"🚨 DOĞRULANMIŞ FIRTINA: Hava koridoru açık ({sim_dir:.0f}°), {sim_gust:.1f} km/s şiddetli hamle!"
        banner_color = "error"
    else:
        sim_final_risk = round(sim_prob, 1)
        sim_banner = "🟢 DENGELİ KOŞULLAR: Afet riski tespit edilmedi."
        banner_color = "success"

    if banner_color == "error":
        st.error(sim_banner)
    elif banner_color == "warning":
        st.warning(sim_banner)
    else:
        st.success(sim_banner)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Simüle Hamle", f"{sim_gust:.1f} km/s")
    r2.metric("Dağ Blokajı", f"%{sim_blockage * 100:.0f}")
    r3.metric("Hesaplanan Risk", f"%{sim_final_risk:.1f}")
    r4.metric("Sıcaklık", f"{sim_temp:.1f}°C")
    st.stop()

# ==============================================================================
# 🧭 AI ROTA ASİSTANI VEYA BÖLGESEL OPERASYONEL ANALİZ
# ==============================================================================
if mode == "AI Rota Asistanı":
    st.markdown("## 🧭 Yapay Zekâ Güzergâh & Yol Meteoroloji Asistanı")
    st.caption("Başlangıç ve varış noktasını haritadan seçin veya okul/köy adı yazın; sistem yol boyunca dakika-dakika rakım, TPI ve hava risklerini hesaplar.")

    if "route_start" not in st.session_state:
        st.session_state.route_start = (38.3552, 38.3095, "Malatya Merkez")
    if "route_end" not in st.session_state:
        st.session_state.route_end = (38.1967, 38.8719, "Pütürge")
    if "map_click_target" not in st.session_state:
        st.session_state.map_click_target = "Varış Noktası"
    if "route_gps_active" not in st.session_state:
        st.session_state.route_gps_active = False

    rc1, rc2, rc3 = st.columns([1.4, 1.4, 1.0])
    with rc1:
        start_query = st.text_input("🚩 Başlangıç Noktası (veya GPS):", value=st.session_state.route_start[2])
        b_s1, b_s2 = st.columns(2)
        with b_s1:
            if st.button("📍 Başlangıcı Bul", use_container_width=True):
                st.session_state.route_gps_active = False
                res = geocode_place_turkey(start_query)
                if res:
                    st.session_state.route_start = (res["lat"], res["lon"], res["display_name"])
                    st.rerun()
                else:
                    st.warning("Konum bulunamadı, ilçe/köy adını kontrol edin.")
        with b_s2:
            if st.button("🛰️ GPS Konumum", use_container_width=True):
                st.session_state.route_gps_active = True

        if st.session_state.route_gps_active:
            loc = get_geolocation(component_key="route_gps_loc")
            if loc and "coords" in loc:
                glat = float(loc["coords"]["latitude"])
                glon = float(loc["coords"]["longitude"])
                gtopo = analyze_micro_topography(glat, glon)
                st.session_state.route_start = (glat, glon, gtopo["place_title"])
                st.session_state.route_gps_active = False
                st.rerun()
            elif loc and "error" in loc:
                st.session_state.route_gps_active = False
                st.warning("Konum izni alınamadı; başlangıç noktasını metin kutusundan veya haritadan seçebilirsiniz.")

    with rc2:
        end_query = st.text_input("🏁 Varış Noktası:", value=st.session_state.route_end[2])
        if st.button("🔍 Varış Noktasını Bul", use_container_width=True):
            res_end = geocode_place_turkey(end_query)
            if res_end:
                st.session_state.route_end = (res_end["lat"], res_end["lon"], res_end["display_name"])
                st.rerun()
            else:
                st.warning("Varış yeri bulunamadı, haritadan tıklayarak da seçebilirsiniz.")

    with rc3:
        depart_offset = st.selectbox(
            "🕒 Yola Çıkış Zamanı:",
            options=[0, 1, 2, 3, 6, 12],
            format_func=lambda h: "Şimdi Yola Çık" if h == 0 else f"{h} Saat Sonra ({(datetime.now(TR_TZ) + timedelta(hours=h)).strftime('%H:%M')})",
        )
        st.session_state.map_click_target = st.radio("🖱️ Haritaya Tıklayınca:", ["Varış Noktası", "Başlangıç Noktası"], horizontal=True)

    _d = datetime.now(TR_TZ) + timedelta(hours=depart_offset)
    depart_dt = _d.replace(minute=(_d.minute // 15) * 15, second=0, microsecond=0)
    with st.spinner("Yapay zekâ güzergâh topografyasını ve saatlik hava katmanlarını hesaplıyor..."):
        route_res = analyze_route_weather_4d(
            st.session_state.route_start[0],
            st.session_state.route_start[1],
            st.session_state.route_end[0],
            st.session_state.route_end[1],
            depart_dt,
        )

    center_lat = (st.session_state.route_start[0] + st.session_state.route_end[0]) / 2
    center_lon = (st.session_state.route_start[1] + st.session_state.route_end[1]) / 2
    m = folium.Map(location=[center_lat, center_lon], zoom_start=9, tiles=None)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        attr="Google",
        name="🛰️ Google Uydu + Yollar (Hibrit)",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
        attr="Google",
        name="🗺️ Google Yol Haritası",
        overlay=False,
        control=True,
    ).add_to(m)

    verified_mgm_map, _ = load_mgm_stations_and_observations()
    if verified_mgm_map:
        mgm_layer = folium.FeatureGroup(name="📡 MGM İstasyonları (Doğrulanmış)", show=True)
        for st_label, st_meta in verified_mgm_map.items():
            st_elev_txt = f"{st_meta['elev']} m" if st_meta.get("elev") is not None else "Saha rakımı doğrulanmadı"
            obs = st_meta.get("live_obs")
            if obs and obs.get("temp") is not None:
                hum_txt = f" | Nem: %{obs['humidity']:.0f}" if obs.get("humidity") is not None else ""
                wind_txt = f" | Rüzgâr (ham): {obs['wind_kmh']:.1f}" if obs.get("wind_kmh") is not None else ""
                obs_html = f"<br><b>Canlı MGM ({obs['rasat_time']}):</b> {obs['temp']:.1f}°C{hum_txt}{wind_txt}"
            else:
                obs_html = "<br><i>Canlı XML gözlemi bekleniyor</i>"
            folium.CircleMarker(
                location=[st_meta["lat"], st_meta["lon"]],
                radius=6,
                color="#38bdf8",
                fill=True,
                fill_color="#0284c7",
                fill_opacity=0.9,
                tooltip=f"{st_meta['station_name']} ({st_meta['district']})",
                popup=f"<b>{st_meta['station_name']}</b> ({st_meta['district']})<br>Rakım: {st_elev_txt}{obs_html}",
            ).add_to(mgm_layer)
        mgm_layer.add_to(m)

    folium.LayerControl(position="topright").add_to(m)
    folium.PolyLine(route_res["route_coords"], color="#38bdf8", weight=5, opacity=0.75, tooltip="Karayolu Güzergâhı").add_to(m)

    folium.Marker(
        [st.session_state.route_start[0], st.session_state.route_start[1]],
        popup=f"Başlangıç: {st.session_state.route_start[2]}",
        icon=folium.Icon(color="green", icon="play"),
    ).add_to(m)
    folium.Marker(
        [st.session_state.route_end[0], st.session_state.route_end[1]],
        popup=f"Varış: {st.session_state.route_end[2]}",
        icon=folium.Icon(color="red", icon="flag"),
    ).add_to(m)

    for seg in route_res["segments"]:
        pin_color = "#ef4444" if seg["risk_level"] == 2 else ("#f59e0b" if seg["risk_level"] == 1 else "#22c55e")
        elev_txt = f"{seg['elev']} m" if seg.get("elev") is not None else "Veri yok"
        folium.CircleMarker(
            location=[seg["lat"], seg["lon"]],
            radius=8,
            color=pin_color,
            fill=True,
            fill_color=pin_color,
            fill_opacity=0.9,
            popup=f"<b>{seg['eta_time']} ({seg['km']} km) • {seg['place']}</b><br>Rakım: {elev_txt} ({seg['terrain']})<br>Sıcaklık: {seg['temp']}°C | Hamle: {seg['gust']} km/s<br>Durum: {', '.join(seg['risks'])}",
        ).add_to(m)

    map_out = st_folium(m, height=400, use_container_width=True)
    if map_out and map_out.get("last_clicked"):
        clat = float(map_out["last_clicked"]["lat"])
        clon = float(map_out["last_clicked"]["lng"])
        ctopo = analyze_micro_topography(clat, clon)
        if st.session_state.map_click_target == "Varış Noktası":
            st.session_state.route_end = (clat, clon, ctopo["place_title"])
        else:
            st.session_state.route_start = (clat, clon, ctopo["place_title"])
        st.rerun()

    
    segs = route_res["segments"]

    valid_elev_segs = [
        s for s in segs
        if s.get("elev") is not None
    ]

    max_elev_seg = (
        max(valid_elev_segs, key=lambda x: x["elev"])
        if valid_elev_segs
        else None
    )

    min_temp_seg = min(segs, key=lambda x: x["temp"])

    high_risk_segs = [
        s for s in segs
        if s["risk_level"] == 2
    ]

    med_risk_segs = [
        s for s in segs
        if s["risk_level"] == 1
    ]


    later_high_cnt = 0
    if len(high_risk_segs) > 0:
        later_res = analyze_route_weather_4d(
            st.session_state.route_start[0],
            st.session_state.route_start[1],
            st.session_state.route_end[0],
            st.session_state.route_end[1],
            depart_dt + timedelta(hours=2),
        )
        later_high_cnt = len([s for s in later_res["segments"] if s["risk_level"] == 2])

    if high_risk_segs:
        worst = high_risk_segs[0]
        worst_elev_txt = f"{worst['elev']} m" if worst.get("elev") is not None else "rakım verisi yok"
        risk_summary_text = (
            f"⚠️ **Kritik Yol Uyarısı:** Yolculuğun yaklaşık **{worst['km']}. kilometresinde ({worst['place']}, {worst_elev_txt})** "
            f"saat **{worst['eta_time']}** civarında sıcaklık **{worst['temp']}°C** seviyesine inerken **{', '.join(worst['risks'])}** bekleniyor. "
            f"Kış lastiği/zincir ve geçit bölgesinde düşük hız şarttır."
        )
        box_border = "#ef4444"
    elif med_risk_segs:
        warn = med_risk_segs[0]
        warn_elev_txt = f"{warn['elev']} m" if warn.get("elev") is not None else "rakım verisi yok"
        risk_summary_text = (
            f"🟡 **Dikkatli Sürüş Uyarısı:** **{warn['place']} ({warn_elev_txt})** geçişinde saat **{warn['eta_time']}** civarında "
            f"**{', '.join(warn['risks'])}** görülecek; takip mesafesini artırın."
        )
        box_border = "#f59e0b"
    else:
        risk_summary_text = "✅ **Güzergâh Açık:** Yol boyunca kritik buzlanma, yoğun kar veya fırtına beklenmiyor."
        box_border = "#22c55e"

    timing_advice = ""
    if len(high_risk_segs) > 0 and later_high_cnt < len(high_risk_segs):
        timing_advice = f"<br>💡 <strong>AI Zamanlama Önerisi:</strong> Yola çıkışı <strong>2 saat ertelerseniz ({(depart_dt + timedelta(hours=2)).strftime('%H:%M')})</strong> güzergâhtaki yüksek riskli nokta sayısı {len(high_risk_segs)} yerine {later_high_cnt} noktaya düşüyor."

    st.markdown(
        f"""
        <div style="background: rgba(15, 23, 42, 0.85); border-left: 5px solid {box_border}; border-radius: 12px; padding: 16px 20px; margin: 14px 0; color: #f8fafc; line-height: 1.65;">
            <div style="font-size: 1.05rem; font-weight: 700; margin-bottom: 6px;">🤖 Yapay Zekâ Yolculuk & Mikro-İklim Brifingi</div>
            <strong>{st.session_state.route_start[2]}</strong> noktasından saat <strong>{depart_dt.strftime('%H:%M')}</strong> itibarıyla 
            <strong>{st.session_state.route_end[2]}</strong> hedefine yolculuğunuz yaklaşık <strong>{route_res['total_dur_min']} dakika ({route_res['total_dist_km']} km)</strong> sürecektir. 
            Güzergâhın en yüksek noktası <strong>{f"{max_elev_seg['place']} ({max_elev_seg['elev']} m)" if max_elev_seg else "Rakım verisi alınamadı"}</strong> olup, yol boyunca en düşük sıcaklık 
            <strong>{min_temp_seg['temp']}°C</strong> ({min_temp_seg['place']}, saat {min_temp_seg['eta_time']}) olarak hesaplanmıştır.<br><br>
            {risk_summary_text}
            {timing_advice}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### 🛣️ Yol Boyunca Dakika-Dakika Hava ve Arazi Profili")
    seg_cols = st.columns(4)
    for idx, s in enumerate(segs):
        with seg_cols[idx % 4]:
            c_border = "#ef4444" if s["risk_level"] == 2 else ("#f59e0b" if s["risk_level"] == 1 else "#38bdf8")
            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid {c_border}; border-radius: 10px; padding: 10px 12px; margin-bottom: 10px; font-size: 0.82rem;">
                    <div style="color: #94a3b8; font-weight: 600;">🕒 {s['eta_time']} (+{s['eta_min']} dk) • {s['km']} km</div>
                    <div style="font-size: 0.92rem; font-weight: 700; color: #f8fafc; margin: 2px 0;">📍 {s['place']} ({f"{s['elev']} m" if s['elev'] is not None else "Rakım yok"})</div>
                    <div style="color: #cbd5e1;">🌡️ <strong>{s['temp']}°C</strong> • 💨 {int(s['gust'])} km/s • 💧 {s['precip']} mm</div>
                    <div style="margin-top: 4px; color: #e2e8f0;">{' • '.join(s['risks'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

else:
    verified_mgm_stations, all_live_mgm_rows = load_mgm_stations_and_observations()
    combined_locations = {**MALATYA_DISTRICTS, **verified_mgm_stations}
    location_keys = list(combined_locations.keys())

    if "selected_district" not in st.session_state or st.session_state.selected_district not in combined_locations:
        st.session_state.selected_district = "Malatya Merkez (Battalgazi / Yeşilyurt)"
    if "gps_mode" not in st.session_state:
        st.session_state.gps_mode = False
    if "gps_coords" not in st.session_state:
        st.session_state.gps_coords = None
    
    search_col1, search_col_gps, search_col2 = st.columns([2.1, 0.9, 1.5])
    with search_col1:
        picked_district = st.selectbox(
            "🔍 İlçe veya Doğrulanmış MGM İstasyonu Seçin:",
            options=location_keys,
            index=location_keys.index(st.session_state.selected_district),
            placeholder="İlçe veya istasyon adı yazın...",
        )
        if picked_district != st.session_state.selected_district:
            st.session_state.selected_district = picked_district
            st.session_state.gps_mode = False
            st.rerun()
    
    with search_col_gps:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        if st.button("📍 Konumumu Kullan", use_container_width=True, help="Bulunduğunuz köy/vadi/tepe noktasına göre mikro-topoğrafik tahmin hesaplar"):
            st.session_state.gps_mode = True
            st.session_state.gps_coords = None

    if st.session_state.gps_mode and st.session_state.gps_coords is None:
        loc_data = get_geolocation(component_key="main_gps_loc")
        if loc_data and "coords" in loc_data:
            st.session_state.gps_coords = (
                float(loc_data["coords"]["latitude"]),
                float(loc_data["coords"]["longitude"]),
            )
            st.rerun()
        elif loc_data and "error" in loc_data:
            st.session_state.gps_mode = False
            st.warning("Tarayıcı konum izni reddedildi; ilçe listesinden seçim yapabilirsiniz.")
    
    matched_mgm_obs = None
    if st.session_state.gps_mode and st.session_state.gps_coords is not None:
        dist_lat, dist_lon = st.session_state.gps_coords
        topo = analyze_micro_topography(dist_lat, dist_lon)
        dist_elev = topo["elev"]
        dist_tag = f"gps_{topo['terrain_type']}"
        dist_profile = f"{topo['place_title']} • {topo['terrain_label']}" if topo["place_title"] != "GPS Konumu" else topo["terrain_label"]
        active_location_name = topo["place_title"]
    else:
        dist_info = combined_locations[st.session_state.selected_district]
        dist_lat, dist_lon, dist_elev, dist_tag, dist_profile = (
            dist_info["lat"],
            dist_info["lon"],
            dist_info["elev"],
            dist_info["tag"],
            dist_info["profile"],
        )
        topo = analyze_micro_topography(dist_lat, dist_lon)
        active_location_name = st.session_state.selected_district
        matched_mgm_obs = dist_info.get("live_obs")
        if matched_mgm_obs is None and all_live_mgm_rows:
            target_dist = dist_info.get("district") or st.session_state.selected_district.split("(")[0].replace("Malatya Merkez", "Battalgazi").strip()
            norm_target = target_dist.replace("İ", "i").replace("I", "ı").lower().strip()
            for r_obs in all_live_mgm_rows:
                norm_obs_dist = str(r_obs["district"] or "").replace("İ", "i").replace("I", "ı").lower().strip()
                if norm_obs_dist == norm_target and r_obs.get("temp") is not None:
                    matched_mgm_obs = r_obs
                    break

            if topo.get("transparency_note"):
                st.info(topo["transparency_note"])

    # --- Konum bazlı gerçek risk modelini yükle ---
    # Her konum artık KENDİ gerçek eğitilmiş modelini kullanır (Erhaç'ın modeli
    # değil). Seçilen konum doğrudan aktif değilse (ör. "Merkez", "Yeşilyurt"),
    # coğrafi olarak en yakın GERÇEK istasyonun modeli kullanılır ve bu
    # kullanıcıya şeffafça bildirilir.
    try:
        from src.locations import ACTIVE_LOCATIONS, DISPLAY_ONLY_LOCATIONS, resolve_to_active_location
    except ImportError:
        from locations import ACTIVE_LOCATIONS, DISPLAY_ONLY_LOCATIONS, resolve_to_active_location

    try:
        feed_id_for_lookup = str(dist_info.get("feed_staind") or "").strip()
    except NameError:
        feed_id_for_lookup = ""

    resolved_loc = None
    resolved_distance_km = None

    if feed_id_for_lookup:
        for _loc in ACTIVE_LOCATIONS.values():
            if _loc.mgm_feed_staind and str(_loc.mgm_feed_staind).strip() == feed_id_for_lookup:
                resolved_loc = _loc
                break

    if resolved_loc is None and dist_tag in ACTIVE_LOCATIONS:
        resolved_loc = ACTIVE_LOCATIONS[dist_tag]

    if resolved_loc is None and dist_tag in DISPLAY_ONLY_LOCATIONS:
        resolved_loc = resolve_to_active_location(dist_tag)
        resolved_distance_km = DISPLAY_ONLY_LOCATIONS[dist_tag].nearest_active_proxy_distance_km

    if resolved_loc is None:
        best_dist = None
        for _loc in ACTIVE_LOCATIONS.values():
            _dlat = (dist_lat - _loc.lat) * 111.0
            _dlon = (dist_lon - _loc.lon) * 111.0 * math.cos(math.radians(dist_lat))
            _d_km = math.sqrt(_dlat ** 2 + _dlon ** 2)
            if best_dist is None or _d_km < best_dist:
                best_dist, resolved_loc = _d_km, _loc
        resolved_distance_km = round(best_dist, 1) if best_dist is not None else None

    try:
        with open(f"models/weights_{resolved_loc.key}.json", "r", encoding="utf-8") as f_loc:
            loc_payload = json.load(f_loc)
        weights = np.array(loc_payload["weights"])
        bias = loc_payload["bias"]
        mean = np.array(loc_payload["mean"])
        std = np.array(loc_payload["std"])
        optimal_thr_pct = float(loc_payload.get("optimal_threshold", 0.35)) * 100.0
        last_calib_str = loc_payload.get("last_calibrated_timestamp", "İlk Kurulum")
        total_calib_logs = loc_payload.get("total_logs_trained", 0)
        if resolved_distance_km is not None:
            st.caption(
                f"🧠 Risk modeli kaynağı: **{resolved_loc.display_name}** "
                f"(en yakın gerçek istasyon, ~{resolved_distance_km:.1f} km)"
            )
        else:
            st.caption(f"🧠 Risk modeli kaynağı: **{resolved_loc.display_name}**")
    except Exception as loc_model_err:
        st.caption(f"⚠️ Bu konum için özel model yüklenemedi, genel (Erhaç) model kullanılıyor: {loc_model_err}")

    mgm_badge_html = ""
    if matched_mgm_obs and matched_mgm_obs.get("temp") is not None:
        hum_part = f" • Nem %{matched_mgm_obs['humidity']:.0f}" if matched_mgm_obs.get("humidity") is not None else ""
        mgm_badge_html = f"<br><span style='color: #38bdf8;'>📡 MGM ({matched_mgm_obs['station_name']}): <strong>{matched_mgm_obs['temp']:.1f}°C</strong>{hum_part}</span>"

    with search_col2:
        st.markdown(
            f"""
            <div style="background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 10px; padding: 8px 12px; margin-top: 22px; font-size: 0.80rem; color: #e2e8f0;">
                ⛰️ <strong>Rakım:</strong> {f"{dist_elev} m" if dist_elev is not None else "Saha rakımı doğrulanmadı"} • 🧭 {dist_lat:.3f}°K, {dist_lon:.3f}°D<br>
                <span style="color: #90caf9;">{dist_profile}</span>{mgm_badge_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if all_live_mgm_rows:
        with st.expander(f"📡 Malatya Canlı MGM İstasyon Ağı ({len(all_live_mgm_rows)} İstasyon • SQLite Arşivi)", expanded=False):
            mgm_table_rows = []
            for item in all_live_mgm_rows:
                mgm_table_rows.append({
                    "İlçe": item["district"] or "-",
                    "İstasyon": item["station_name"] or item["station_key"],
                    "Sıcaklık (°C)": f"{item['temp']:.1f}" if item.get("temp") is not None else "Veri yok",
                    "Nem (%)": f"{item['humidity']:.0f}" if item.get("humidity") is not None else "Veri yok",
                    "Rüzgâr (ham)": f"{item['wind_kmh']:.1f}" if item.get("wind_kmh") is not None else "Veri yok",
                    "Rasat Zamanı": item["rasat_time"] or "-",
                    "Konum Durumu": "Doğrulanmış" if item["coordinate_status"] != "unverified" else "Saha koordinatı bekleniyor",
                })
            st.dataframe(pd.DataFrame(mgm_table_rows), use_container_width=True, hide_index=True)

    with st.spinner(f"{active_location_name} mikro-topoğrafik verileri yükleniyor..."):
        df_raw, last_update = fetch_live_forecast(dist_lat, dist_lon, dist_tag)
    daily_data, hourly_data = get_malatya_full_7day_forecast(dist_lat, dist_lon, dist_tag)

    if df_raw is None or df_raw.empty or "time" not in df_raw.columns:
        st.error("Meteorolojik tahmin verisi alınamadı ve yerel önbellek bulunamadı.")
        st.stop()

    df_raw = df_raw.copy()
    for t_col in [c for c in df_raw.columns if c.startswith(("temperature_2m", "dew_point_2m"))]:
        df_raw[t_col] = df_raw[t_col] + topo["temp_offset"]
    for w_col in [c for c in df_raw.columns if c.startswith(("wind_speed_10m", "wind_gusts_10m"))]:
        df_raw[w_col] = df_raw[w_col] * topo["wind_mult"]
    
    available_dates = sorted(df_raw["time"].dt.date.unique())
    if "current_date" not in st.session_state or st.session_state.current_date not in available_dates:
        st.session_state.current_date = today_date if today_date in available_dates else available_dates[0]
    
    # 7 Günlük API Serilerini Yerel Malatya Fiziği ile Güncelle
    sunrise_list = daily_data.get("sunrise", [])
    sunset_list = daily_data.get("sunset", [])
    daily_popmax_list = daily_data.get("precipitation_probability_max", [])
    
    raw_7d_temps = hourly_data.get("temperature_2m", [])
    raw_7d_dews = hourly_data.get("dew_point_2m", [])
    raw_7d_precips = hourly_data.get("precipitation", [])
    raw_7d_pops = hourly_data.get("precipitation_probability", [])
    raw_7d_clouds = hourly_data.get("cloud_cover", [])
    raw_7d_codes = hourly_data.get("weather_code", [])
    raw_7d_capes = hourly_data.get("cape", [])
    raw_7d_gusts = hourly_data.get("wind_gusts_10m", [])
    raw_7d_wdirs = hourly_data.get("wind_direction_10m", [])
    
    api_hourly_temps, api_hourly_precips, api_hourly_pops = [], [], []
    api_hourly_clouds, api_hourly_codes, api_hourly_capes = [], [], []
    
    for idx_7d in range(len(raw_7d_temps)):
        h_of_day = idx_7d % 24
        rt = (raw_7d_temps[idx_7d] if raw_7d_temps[idx_7d] is not None else 15.0) + topo["temp_offset"]
        rd = (raw_7d_dews[idx_7d] if (idx_7d < len(raw_7d_dews) and raw_7d_dews[idx_7d] is not None) else (rt - 5.0)) + topo["temp_offset"]
        rp = raw_7d_precips[idx_7d] if (idx_7d < len(raw_7d_precips) and raw_7d_precips[idx_7d] is not None) else 0.0
        rg = (raw_7d_gusts[idx_7d] if (idx_7d < len(raw_7d_gusts) and raw_7d_gusts[idx_7d] is not None) else 12.0) * topo["wind_mult"]
        rw = raw_7d_wdirs[idx_7d] if (idx_7d < len(raw_7d_wdirs) and raw_7d_wdirs[idx_7d] is not None) else 0.0
        rc = raw_7d_clouds[idx_7d] if (idx_7d < len(raw_7d_clouds) and raw_7d_clouds[idx_7d] is not None) else 20.0
        rcode = raw_7d_codes[idx_7d] if (idx_7d < len(raw_7d_codes) and raw_7d_codes[idx_7d] is not None) else 0
        rcape = raw_7d_capes[idx_7d] if (idx_7d < len(raw_7d_capes) and raw_7d_capes[idx_7d] is not None) else 0.0
        rpop = raw_7d_pops[idx_7d] if (idx_7d < len(raw_7d_pops) and raw_7d_pops[idx_7d] is not None) else 0

        adj_t, adj_p, _ = apply_merkez_local_physics(rt, rp, rg, rw, rc, rd, h_of_day)
        api_hourly_temps.append(adj_t)
        api_hourly_precips.append(adj_p)
        api_hourly_pops.append(int(rpop) if adj_p > 0.0 else min(int(rpop), 15))
        api_hourly_clouds.append(rc)
        api_hourly_codes.append(int(rcode))
        api_hourly_capes.append(rcape)

    rv_helper = analyze_live_radar_echo_malatya(float(dist_lat), float(dist_lon)) if mode == "Canlı Operasyonel" else {"status": "unknown"}
    _now_h_blend = datetime.now(TR_TZ).hour
    _is_near_ltat = dist_tag in ("merkez", "battalgazi", "yesilyurt", "erhac", "akcadag", "yazihan")
    _live_station_precip = (
        mode == "Canlı Operasyonel"
        and _is_near_ltat
        and metar.get("status") == "online"
        and (metar.get("is_snow") or metar.get("is_rain") or metar.get("is_hail"))
    )

    if _live_station_precip and _now_h_blend < len(api_hourly_temps):
        if api_hourly_precips[_now_h_blend] < 0.1:
            api_hourly_precips[_now_h_blend] = 0.1
        api_hourly_pops[_now_h_blend] = max(api_hourly_pops[_now_h_blend], 85)
        if metar.get("is_snow"):
            api_hourly_codes[_now_h_blend] = 71
        elif metar.get("is_rain"):
            api_hourly_codes[_now_h_blend] = 61

    for _step_r, _w_r in ((0, 1.0), (1, 0.5)):
        _idx_r = _now_h_blend + _step_r
        if _idx_r < len(api_hourly_pops):
            if rv_helper.get("status") == "echo_detected" and float(rv_helper.get("max_dbz", 0.0)) >= 15.0:
                boost = int(round((20 if float(rv_helper.get("max_dbz", 0.0)) < 35.0 else 30) * _w_r))
                api_hourly_pops[_idx_r] = min(95, api_hourly_pops[_idx_r] + boost)
                if _step_r == 0 and api_hourly_precips[_idx_r] < 0.1:
                    api_hourly_precips[_idx_r] = 0.1
                    if api_hourly_temps[_idx_r] <= 1.2:
                        api_hourly_codes[_idx_r] = 71
            elif rv_helper.get("status") == "no_echo" and not _live_station_precip and api_hourly_pops[_idx_r] > 20:
                api_hourly_pops[_idx_r] = int(round(api_hourly_pops[_idx_r] * (1.0 - 0.20 * _w_r)))
    
    # Üst Başlık ve Gün Seçici
    hdr_col1, hdr_col2 = st.columns([3.2, 1.0])
    with hdr_col1:
        st.markdown(
            f"""
            <div style="padding-top: 2px;">
                <h2 style="margin: 0; font-size: 1.55rem; color: #f8fafc;">⚡ MetaCast • {active_location_name}</h2>
                <div style="font-size: 0.84rem; color: #94a3b8; margin-top: 2px;">
                    {active_location_name} ({f"{dist_elev} m" if dist_elev is not None else "Rakım yok"} • {dist_profile}) Fizik Kısıtlı Karar-Destek Sistemi • <span style="color:#38bdf8;">Güncelleme: {last_update}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hdr_col2:
        date_labels = {d: ("📍 Bugün (" + d.strftime("%d %b") + ")" if d == today_date else d.strftime("%d %B %Y")) for d in available_dates}
        picked_date = st.selectbox(
            "İncelenen Gün:",
            options=available_dates,
            index=available_dates.index(st.session_state.current_date),
            format_func=lambda d: date_labels[d],
            label_visibility="collapsed",
        )
        if picked_date != st.session_state.current_date:
            st.session_state.current_date = picked_date
            st.rerun()
    
    df = df_raw[df_raw["time"].dt.date == st.session_state.current_date].reset_index(drop=True)
    if df.empty:
        df = df_raw[df_raw["time"].dt.date == available_dates[0]].reset_index(drop=True)
    
    date_display = df["time"].iloc[0].strftime("%d %B %Y")
    
    # Senaryo Simülasyonu Varsa Tüm Fiziksel Katmanlarla Uygula
    if mode != "Canlı Operasyonel":
        if "Zirai Don" in mode:
            sim_t_arr = np.linspace(4.0, -3.4, len(df))
            df["temperature_2m_ecmwf_ifs"] = sim_t_arr
            df["dew_point_2m_ecmwf_ifs"] = sim_t_arr - 2.2
            df["wet_bulb_temperature_2m_ecmwf_ifs"] = sim_t_arr - 1.1
            df["soil_temperature_0cm_ecmwf_ifs"] = sim_t_arr - 0.6
            df["cloud_cover_ecmwf_ifs"] = 8.0
            df["wind_gusts_10m_ecmwf_ifs"] = 7.0
            df["wind_gusts_10m_gfs_seamless"] = 8.0
            df["wind_gusts_10m_icon_seamless"] = 7.5
            df["wind_speed_10m_ecmwf_ifs"] = 3.5
            df["precipitation_ecmwf_ifs"] = 0.0
        elif "Yanlış Alarm" in mode:
            df["wind_gusts_10m_ecmwf_ifs"] = 62.0
            df["wind_gusts_10m_gfs_seamless"] = 58.0
            df["wind_gusts_10m_icon_seamless"] = 60.0
            df["wind_speed_10m_ecmwf_ifs"] = 26.0
            df["wind_direction_10m_ecmwf_ifs"] = 215.0
            df["surface_pressure_ecmwf_ifs"] = 1015.0
            df["precipitation_ecmwf_ifs"] = 0.0
        elif "Dolu" in mode:
            df["cape"] = 1850.0
            df["convective_inhibition_ecmwf_ifs"] = 25.0
            df["lifted_index_ecmwf_ifs"] = -5.2
            df["temperature_500hPa_ecmwf_ifs"] = -24.5
            df["temperature_2m_ecmwf_ifs"] = 26.5
            df["dew_point_2m_ecmwf_ifs"] = 18.5
            df["precipitation_ecmwf_ifs"] = 4.2
            df["cloud_cover_ecmwf_ifs"] = 85.0
            df["wind_gusts_10m_ecmwf_ifs"] = 52.0
            df["wind_gusts_10m_gfs_seamless"] = 48.0
            df["wind_gusts_10m_icon_seamless"] = 50.0
            df["wind_speed_10m_ecmwf_ifs"] = 22.0
        elif "Kar" in mode:
            df["temperature_2m_ecmwf_ifs"] = -1.6
            df["dew_point_2m_ecmwf_ifs"] = -2.4
            df["wet_bulb_temperature_2m_ecmwf_ifs"] = -2.0
            df["temperature_850hPa_ecmwf_ifs"] = -7.5
            df["freezing_level_height_ecmwf_ifs"] = max(400.0, float(dist_elev if dist_elev is not None else 950.0) - 250.0)
            df["soil_temperature_0cm_ecmwf_ifs"] = -0.8
            df["precipitation_ecmwf_ifs"] = 2.8
            df["cloud_cover_ecmwf_ifs"] = 95.0
            df["wind_gusts_10m_ecmwf_ifs"] = 24.0
            df["wind_gusts_10m_gfs_seamless"] = 22.0
            df["wind_gusts_10m_icon_seamless"] = 23.0
    
    ecmwf = get_clean_series(df, "wind_gusts_10m_ecmwf_ifs", 10.0)
    gfs = get_clean_series(df, "wind_gusts_10m_gfs_seamless", 10.0, fallback_series=ecmwf)
    icon_gusts = get_clean_series(df, "wind_gusts_10m_icon_seamless", 10.0, fallback_series=ecmwf)
    
    gust_mean = (ecmwf + gfs + icon_gusts) / 3.0
    gust_std = np.std([ecmwf.values, gfs.values, icon_gusts.values], axis=0)
    
    peak_idx = int(np.argmax(gust_mean.values))
    peak_time = df["time"].iloc[peak_idx].strftime("%H:00")
    peak_gust = float(gust_mean.iloc[peak_idx])
    wind_dir_series = get_clean_series(df, "wind_direction_10m_ecmwf_ifs", 0.0)
    live_wind_deg = float(wind_dir_series.iloc[peak_idx])
    
    pressure_series = get_clean_series(df, "surface_pressure_ecmwf_ifs", 1013.25)
    pressure_diff = pressure_series.diff(periods=3).fillna(0)
    mountain_blockage = calculate_gaussian_blockage(wind_dir_series)
    
    w_speed_series = get_clean_series(df, "wind_speed_10m_ecmwf_ifs", 5.0)
    gust_factor = (gust_mean / (w_speed_series + 1e-5)).clip(1.0, 5.0)
    
    t_ec = get_clean_series(df, "temperature_2m_ecmwf_ifs", 15.0)
    t_gfs = get_clean_series(df, "temperature_2m_gfs_seamless", 15.0, fallback_series=t_ec)
    t_icon = get_clean_series(df, "temperature_2m_icon_seamless", 15.0, fallback_series=t_ec)
    t_stack = np.vstack([t_ec.values, t_gfs.values, t_icon.values])
    t_med = np.median(t_stack, axis=0)
    t_mean = np.mean(t_stack, axis=0)
    t_spr = np.ptp(t_stack, axis=0)
    raw_temp_s = pd.Series(np.where(t_spr > 3.0, 0.70 * t_med + 0.30 * t_mean, t_mean), index=df.index)

    p_ec = get_clean_series(df, "precipitation_ecmwf_ifs", 0.0)
    p_gfs = get_clean_series(df, "precipitation_gfs_seamless", 0.0, fallback_series=p_ec)
    p_icon = get_clean_series(df, "precipitation_icon_seamless", 0.0, fallback_series=p_ec)
    p_stack = np.vstack([p_ec.values, p_gfs.values, p_icon.values])
    p_med = np.median(p_stack, axis=0)
    p_mean = np.mean(p_stack, axis=0)
    rain_cnt = np.sum(p_stack >= 0.1, axis=0)
    raw_precip_s = pd.Series(np.where(rain_cnt <= 1, p_med, 0.60 * p_med + 0.40 * p_mean), index=df.index)
    cloud_cover = get_clean_series(df, "cloud_cover_ecmwf_ifs", 20.0, fallback_series=get_clean_series(df, "cloud_cover", 20.0))
    cape_series = get_clean_series(df, "cape", 0.0)
    dew_point_series = get_clean_series(df, "dew_point_2m_ecmwf_ifs", 10.0, fallback_series=(raw_temp_s - 4.0))
    
    # Seçili gün için yerel fizik düzeltmeli sıcaklık ve yağış serileri
    adj_temps_day, adj_precips_day = [], []
    for idx_row in range(len(df)):
        h_r = int(df["time"].iloc[idx_row].hour)
        at, ap, _ = apply_merkez_local_physics(
            raw_temp_s.iloc[idx_row],
            raw_precip_s.iloc[idx_row],
            gust_mean.iloc[idx_row],
            wind_dir_series.iloc[idx_row],
            cloud_cover.iloc[idx_row],
            dew_point_series.iloc[idx_row],
            h_r,
        )
        adj_temps_day.append(at)
        adj_precips_day.append(ap)
    
    temp = pd.Series(adj_temps_day, index=df.index, dtype=float)
    precip = pd.Series(adj_precips_day, index=df.index, dtype=float)
    if st.session_state.current_date == today_date and _now_h_blend < len(precip) and _now_h_blend < len(api_hourly_precips):
        if api_hourly_precips[_now_h_blend] > float(precip.iloc[_now_h_blend]):
            precip.iloc[_now_h_blend] = float(api_hourly_precips[_now_h_blend])
    if mode != "Canlı Operasyonel":
        _sim_dates_7d = [(datetime.now(TR_TZ) + timedelta(days=i)).date() for i in range(7)]
        if st.session_state.current_date in _sim_dates_7d:
            _sim_offset = _sim_dates_7d.index(st.session_state.current_date) * 24
            for _h_i in range(min(24, len(df))):
                if _sim_offset + _h_i < len(api_hourly_temps):
                    api_hourly_temps[_sim_offset + _h_i] = float(temp.iloc[_h_i])
                    api_hourly_precips[_sim_offset + _h_i] = float(precip.iloc[_h_i])
                    api_hourly_pops[_sim_offset + _h_i] = 90 if float(precip.iloc[_h_i]) > 0.1 else 10
                    api_hourly_clouds[_sim_offset + _h_i] = float(cloud_cover.iloc[_h_i])
                    api_hourly_capes[_sim_offset + _h_i] = float(cape_series.iloc[_h_i])
    
    night_mask = (df["time"].dt.hour >= 21) | (df["time"].dt.hour <= 7)
    night_temps = temp[night_mask]
    night_clouds = cloud_cover[night_mask]
    
    if not night_temps.empty:
        night_min_temp = float(night_temps.min())
        night_min_idx = night_temps.idxmin()
        night_min_time = df["time"].loc[night_min_idx].strftime("%H:00")
        night_avg_cloud = float(night_clouds.mean())
    else:
        night_min_temp = float(temp.min())
        night_min_time = df["time"].iloc[int(temp.argmin())].strftime("%H:00")
        night_avg_cloud = float(cloud_cover.mean())
    
    wet_bulb_s = get_clean_series(df, "wet_bulb_temperature_2m_ecmwf_ifs", 10.0, fallback_series=(temp - 1.5))
    t850_s = get_clean_series(df, "temperature_850hPa_ecmwf_ifs", 5.0, fallback_series=(temp - 4.0))
    t500_s = get_clean_series(df, "temperature_500hPa_ecmwf_ifs", -18.0, fallback_series=(temp - 22.0))
    frz_level_s = get_clean_series(df, "freezing_level_height_ecmwf_ifs", 2000.0, fallback_series=pd.Series(2000.0, index=df.index))
    soil_t_s = get_clean_series(df, "soil_temperature_0cm_ecmwf_ifs", 10.0, fallback_series=temp)
    visib_s = get_clean_series(df, "visibility_ecmwf_ifs", 10000.0, fallback_series=pd.Series(10000.0, index=df.index))
    cin_s = get_clean_series(df, "convective_inhibition_ecmwf_ifs", 50.0, fallback_series=pd.Series(50.0, index=df.index))
    li_s = get_clean_series(df, "lifted_index_ecmwf_ifs", 2.0, fallback_series=pd.Series(2.0, index=df.index))
    w850_s = get_clean_series(df, "wind_speed_850hPa_ecmwf_ifs", 20.0, fallback_series=gust_mean)
    blh_s = get_clean_series(df, "boundary_layer_height_ecmwf_ifs", 500.0, fallback_series=pd.Series(500.0, index=df.index))

    # 1. Zirai Don & Radyasyon Ayazı: Gece açık gökyüzü + zemin/çiy noktası donma eşiği + sığ sınır tabaka (enverziyon)
    night_soil_min = float(soil_t_s[night_mask].min()) if not night_temps.empty else float(soil_t_s.min())
    night_dew_min = float(dew_point_series[night_mask].min()) if not night_temps.empty else float(dew_point_series.min())
    is_radiation_frost_danger = (
        (night_min_temp <= 1.5 or night_soil_min <= 0.0)
        and night_avg_cloud <= 35.0
        and night_dew_min <= 0.5
    )

    # 2. Saatlik Hadise Sınıflandırması (Kar, Dolu/Oraj, Sis, Kuvvetli Yağmur)
    precip_types = []
    precip_colors = []
    for t_val, wb_val, dew_val, t850_val, t500_val, frz_val, soil_val, vis_val, p_val, g_val, c_val, cin_val, li_val in zip(
        temp.values,
        wet_bulb_s.values,
        dew_point_series.values,
        t850_s.values,
        t500_s.values,
        frz_level_s.values,
        soil_t_s.values,
        visib_s.values,
        precip.values,
        gust_mean.values,
        cape_series.values,
        cin_s.values,
        li_s.values,
    ):
        # Konvektif Dolu / Süper Hücre: Yüksek CAPE + düşük CIN + negatif Lifted Index + uygun donma yüksekliği
        is_convective_hail = (
            (c_val >= 800.0 and cin_val <= 100.0 and li_val <= -2.0 and p_val >= 0.5)
            or (t500_val <= -22.0 and c_val >= 600.0 and g_val >= 40.0)
        )

        if p_val <= 0.05:
            if vis_val <= 1000.0 or ((t_val - dew_val) <= 1.2 and g_val <= 10.0):
                precip_types.append("🌫️ Yoğun Sis / Pus" if t_val > 0 else "🌫️ Kırağı / Donan Sis")
                precip_colors.append("#94a3b8")
            else:
                precip_types.append("Yağış Yok")
                precip_colors.append("rgba(0,0,0,0)")
        elif is_convective_hail:
            precip_types.append("⚡ Dolu / Süper Hücre")
            precip_colors.append("#e91e63")
        elif (wb_val <= 0.5) or (dist_elev is not None and t850_val <= -5.0 and frz_val <= (dist_elev + 250)):
            if soil_val <= 0.5:
                precip_types.append("❄️ Kar (Örtü Yapıcı)")
            else:
                precip_types.append("🌨️ Kar / Zemin Islak")
            precip_colors.append("#90caf9")
        elif wb_val <= 1.8 and t850_val <= -3.0:
            precip_types.append("🌨️ Karla Karışık Yağmur")
            precip_colors.append("#64b5f6")
        else:
            precip_types.append("💧 Sıvı Yağmur")
            precip_colors.append("#0288d1")

    df["precip_type"] = pd.Series(precip_types, index=df.index)
    is_snow_phase = df["precip_type"].str.contains("Kar", na=False).astype(int)
    hail_potential = (df["precip_type"] == "⚡ Dolu / Süper Hücre").astype(int)

    # 3. Üst Seviye Rüzgâr Aktarımı (850 hPa Jet + Derin Karışım Tabakası -> Yer Hamlesi Riski)
    momentum_transfer_risk = ((w850_s >= 55.0) & (blh_s >= 1200.0)).astype(int)
    
    _cc_col = next((c for c in df.columns if "cloud_cover" in c), None)
    _cc_vals = df[_cc_col].astype(float).fillna(50.0).values if _cc_col else np.full(len(df), 50.0)
    frost_index = ((temp.values <= 1.5) & (_cc_vals <= 35.0) & (w_speed_series.values <= 14.0)).astype(float)
    dew_depression = np.clip(temp.values - dew_point_series.values, 0.0, 25.0)
    X_input = np.column_stack([
        w_speed_series.values,
        pressure_diff.values,
        mountain_blockage.values,
        gust_factor.values,
        is_snow_phase.values,
        hail_potential.values,
        frost_index,
        dew_depression,
    ])[:, :len(weights)]
    
    X_norm = (X_input - mean) / std
    probabilities = sigmoid(np.dot(X_norm, weights) + bias) * 100.0
    
    if "Yanlış Alarm" in mode:
        risk_score = float(probabilities.max() * max(0.25, 1.0 - 0.65 * float(mountain_blockage.max())))
    elif is_radiation_frost_danger:
        frost_dynamic = float(sigmoid((1.8 - min(night_min_temp, night_soil_min)) * 1.4 + (35.0 - night_avg_cloud) * 0.05) * 100.0)
        risk_score = max(float(probabilities.max()), frost_dynamic)
    else:
        risk_score = float(probabilities.max())
    
    # ==============================================================================
    # 🎯 BİRLEŞİK ÜST KOMUTA PANELİ (CANLI TELEMETRİ + GÜNLÜK ÖZET)
    # ==============================================================================
    now_hour = datetime.now(TR_TZ).hour
    cur_idx = now_hour if now_hour < len(df) else int(np.argmin(np.abs(df["time"].dt.hour - now_hour)))
    
    try:
        safe_metar_wdir = float(metar.get("wdir_deg", 0.0))
    except (ValueError, TypeError):
        safe_metar_wdir = float(wind_dir_series.iloc[cur_idx]) if not wind_dir_series.empty else 0.0
    
    merkez_t_est, merkez_g_est, _ = transfer_erhac_to_merkez(
        erhac_temp=obs_temp,
        erhac_gust=obs_gust,
        erhac_precip=0.0,
        wind_dir=safe_metar_wdir,
        cloud_cover=float(cloud_cover.iloc[cur_idx]) if not cloud_cover.empty else 20.0,
        hour=now_hour,
    )
    
    mod_gust_now = float(gust_mean.iloc[cur_idx])
    mod_temp_now = float(temp.iloc[cur_idx])
    mod_pres_now = float(pressure_series.iloc[cur_idx])
    
    # Henüz zaman eşleştirmeli ve bağımsız doğrulama kurulmadığı için
    # burada yüzde cinsinden bir model güvenilirliği üretilmez.
    # Anlık istasyon ölçümü ile ekrandaki model değeri tek başına bilimsel
    # başarı yüzdesi değildir.
    rel_badge = (
        "⚪ İstasyon çevrimdışı"
        if metar.get("status") == "offline"
        else "⚪ Bilimsel doğrulama bekleniyor"
    )

    indep_hazards = []
    if obs_gust is not None and obs_gust >= 50.0:
        indep_hazards.append(f"Kuvvetli Fırtına ({obs_gust:.1f} km/s)")
    elif obs_gust is not None and obs_gust >= 35.0:
        indep_hazards.append(f"Sert Yer Hamlesi ({obs_gust:.1f} km/s)")
    if obs_temp is not None and obs_temp <= 0.0:
        indep_hazards.append(f"Aktif Zirai Don ({obs_temp:.1f}°C)")
    if metar["is_hail"]:
        indep_hazards.append("Dolu Yağışı (GR/GS)")
    if not indep_hazards:
        indep_hazards.append("Kritik meteorolojik anomali yok.")

    # Bu ekrandaki anlık karşılaştırma, hedef saatle eşleştirilmiş
    # doğrulama kaydı olarak veritabanına yazılmaz. Doğrulama kayıtları,
    # zaman damgalı gözlem eşleştirmesi tamamlandıktan sonra ayrı modülde tutulacak.

    feels_like_now = calculate_feels_like(merkez_t_est, merkez_g_est or obs_gust, metar.get("rh_pct") or 50.0)
    rh_display = f"%{metar['rh_pct']}" if metar.get("rh_pct") is not None else "--"
    vis_str = f"{metar['visib_m']} m" if metar["visib_m"] and metar["visib_m"] < 9999 else ">10 km"
    compass_dirs = ["Kuzey", "Kuzeydoğu", "Doğu", "Güneydoğu", "Güney", "Güneybatı (Lodos)", "Batı", "Kuzeybatı"]
    wind_dir_name = compass_dirs[int((live_wind_deg + 22.5) % 360 // 45)]
    
    cmd_c1, cmd_c2, cmd_c3, cmd_c4, cmd_c5 = st.columns([1.25, 1.35, 1.15, 1.15, 1.1])
    
    with cmd_c1:
        is_merkez_selected = (dist_tag == "merkez")
        card1_temp = merkez_t_est if (is_merkez_selected and merkez_t_est is not None) else round(mod_temp_now, 1)
        card1_gust = merkez_g_est if (is_merkez_selected and merkez_g_est is not None) else round(mod_gust_now, 1)
        card1_feels = calculate_feels_like(card1_temp, card1_gust, metar.get("rh_pct") or 50.0)
        st.metric(
            label=f"📍 {active_location_name.split(' (')[0]} (Anlık)",
            value=f"{card1_temp}°C" if card1_temp is not None else "--",
            delta=f"Hamle: {card1_gust} km/s",
            delta_color="off",
        )
        st.caption(f"Rakım: **{f'{dist_elev} m' if dist_elev is not None else 'Veri yok'}** | Hissedilen: **{card1_feels}°C**")
    
    with cmd_c2:
        if dist_tag == "merkez":
            st.metric(
                label="📡 Erhaç (LTAT) İstasyonu",
                value=f"{obs_gust} km/s" if obs_gust is not None else "Veri Yok",
                delta=f"{int(obs_pres)} hPa • Nem {rh_display}" if obs_pres else f"Nem {rh_display}",
                delta_color="off",
                help=f"Ham METAR: {metar['raw']}",
            )
            st.caption(f"Görüş: **{vis_str}** | {rel_badge}")
        else:
            dist_pres_now = round(mod_pres_now, 1)
            dist_rh_now = int(round(float(get_clean_series(df, "relative_humidity_2m", 60.0).iloc[cur_idx]))) if "relative_humidity_2m" in df.columns else 60
            st.metric(
                label=f"🧭 {active_location_name.split(' (')[0]} Atmosfer",
                value=f"{dist_pres_now} hPa",
                delta=f"Bağıl Nem: %{dist_rh_now}",
                delta_color="off",
            )
            st.caption(f"Koridor: **{dist_profile.split('&')[0].strip()}**")

    with cmd_c3:
        st.metric(
            label="💨 Günlük Pik Hamle",
            value=f"{peak_gust:.1f} km/s",
            delta=f"Saat {peak_time} • {wind_dir_name.split(' (')[0]}",
            delta_color="off",
        )
        blk_pct_now = int(round(float(mountain_blockage.iloc[peak_idx]) * 100))
        st.caption(f"Yön: **{int(live_wind_deg)}°** | Dağ Blokajı: **%{blk_pct_now}**")

    with cmd_c4:
        day_max_t = float(temp.max())
        day_min_t = float(temp.min())
        st.metric(
            label="🌡️ Günlük Sıcaklık Bandı",
            value=f"{day_max_t:.1f}° / {day_min_t:.1f}°",
            delta=f"Gece En Düşük: {night_min_temp:.1f}°C",
            delta_color="off",
        )
        st.caption(f"Ayaz Saati: **{night_min_time}** | Bulut: **%{int(night_avg_cloud)}**")

    with cmd_c5:
        risk_lbl = "🔴 Kritik" if risk_score >= 65 else ("🟡 Dikkat" if risk_score >= 35 else "🟢 Dengeli")
        st.metric(
            label="🛡️ Afet / Don Riski",
            value=f"%{risk_score:.0f}",
            delta=risk_lbl,
            delta_color="off",
        )
        st.caption("❄️ Zirai Don Aktif" if is_radiation_frost_danger else "Koridor & Faz Normal")

    with st.expander("🗳️ Şu an bulunduğunuz yerde ne yaşanıyor? (Tahminimizi iyileştirmemize yardımcı olun)", expanded=False):
        st.caption(
            "Bu, tamamen gönüllü bir geri bildirimdir. Verdiğiniz yanıt, modelin "
            "gelecekteki tahminlerini gerçek gözlemlerle karşılaştırıp öğrenmesi için kullanılır."
        )

        feedback_options = [
            "☀️ Açık / Kuru",
            "💧 Yağmur",
            "❄️ Kar",
            "🌨️ Karla Karışık Yağmur",
            "⚡ Fırtına / Gök Gürültülü",
            "🧊 Dolu",
            "🌫️ Sis",
            "💨 Kuvvetli Rüzgâr",
        ]
        fb_col1, fb_col2 = st.columns([3, 1])
        with fb_col1:
            selected_feedback = st.selectbox(
                "Seçiminiz:",
                options=feedback_options,
                key="user_feedback_select",
                label_visibility="collapsed",
            )
        with fb_col2:
            feedback_submitted = st.button("Gönder", use_container_width=True, key="user_feedback_submit")

        if feedback_submitted:
            new_entry = {
                "submitted_at": datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                "location_key": dist_tag,
                "location_display_name": active_location_name,
                "lat": float(dist_lat),
                "lon": float(dist_lon),
                "reported_event": selected_feedback,
                "model_predicted_event": df["precip_type"].iloc[cur_idx] if "precip_type" in df.columns and len(df) > cur_idx else None,
                "model_predicted_risk_pct": float(risk_score) if isinstance(risk_score, (int, float)) else None,
            }
            new_line = json.dumps(new_entry, ensure_ascii=False)
            file_path = "data/user_feedback.jsonl"

            try:
                import base64 as _b64

                try:
                    github_token = st.secrets.get("GITHUB_TOKEN", None)
                except Exception:
                    github_token = None

                if github_token:
                    repo = "ozirmakahmet/metacast-malatya"
                    api_url = f"https://api.github.com/repos/{repo}/contents/{file_path}"
                    headers = {
                        "Authorization": f"Bearer {github_token}",
                        "Accept": "application/vnd.github+json",
                    }

                    get_resp = requests.get(api_url, headers=headers, timeout=10)
                    if get_resp.status_code == 200:
                        file_info = get_resp.json()
                        current_content = _b64.b64decode(file_info["content"]).decode("utf-8")
                        updated_content = current_content.rstrip("\n") + "\n" + new_line + "\n"
                        sha = file_info["sha"]
                    elif get_resp.status_code == 404:
                        updated_content = new_line + "\n"
                        sha = None
                    else:
                        raise RuntimeError(f"GitHub dosya okuma hatası: {get_resp.status_code}")

                    put_payload = {
                        "message": f"Kullanıcı geri bildirimi: {selected_feedback} ({active_location_name})",
                        "content": _b64.b64encode(updated_content.encode("utf-8")).decode("utf-8"),
                    }
                    if sha:
                        put_payload["sha"] = sha

                    put_resp = requests.put(api_url, headers=headers, json=put_payload, timeout=10)
                    if put_resp.status_code not in (200, 201):
                        raise RuntimeError(f"GitHub yazma yanıtı: {put_resp.status_code}")

                    os.makedirs("data", exist_ok=True)
                    with open(file_path, "a", encoding="utf-8") as f_local:
                        f_local.write(new_line + "\n")
                    st.success("Teşekkürler! Geri bildiriminiz kalıcı olarak GitHub arşivine kaydedildi.")
                else:
                    os.makedirs("data", exist_ok=True)
                    with open(file_path, "a", encoding="utf-8") as f_local:
                        f_local.write(new_line + "\n")
                    st.info("Geri bildiriminiz yerel `data/user_feedback.jsonl` dosyasına kaydedildi (GitHub kalıcılığı için Streamlit Secrets içinde `GITHUB_TOKEN` tanımlı olmalıdır).")
            except Exception as fb_error:
                st.warning(f"Geri bildirim kaydedilemedi: {fb_error}")
    base_temp_day = temp.copy()
    base_precip_day = precip.copy()

    def apply_watchdog_adjustments(
        df_day: pd.DataFrame,
        t_base: pd.Series,
        p_base: pd.Series,
        api_t_7d: list,
        api_p_7d: list,
        diag_data: dict,
        mem_data: dict,
        ptopo_data: dict,
        selected_dt,
        now_tr: datetime,
    ):
        temp_out = t_base.copy()
        precip_out = p_base.copy()
        api_t_out = list(api_t_7d)
        api_p_out = list(api_p_7d)
        notes = []

        if (
            selected_dt != now_tr.date()
            or df_day.empty
            or not diag_data
            or diag_data.get("status") != "diagnosed"
        ):
            return temp_out, precip_out, api_t_out, api_p_out, notes

        hour_matches = df_day.index[df_day["time"].dt.hour == now_tr.hour].tolist()
        cur_h_idx = int(hour_matches[0]) if hour_matches else int(np.argmin(np.abs(df_day["time"].dt.hour - now_tr.hour)))

        day_offset = max(0, (selected_dt - now_tr.date()).days) * 24
        closed_lbl = diag_data.get("obs_time", f"{(now_tr - timedelta(hours=1)).hour:02d}:00")
        cur_lbl = f"{now_tr.hour:02d}:00"
        next_lbl = f"{(now_tr + timedelta(hours=1)).hour:02d}:00"

        mech_val = diag_data.get("mechanism", "none")
        p_fac = float(diag_data.get("precip_factor", 1.0))
        l_bias = float(diag_data.get("bias_t", 0.0))
        sim_cnt = int(mem_data.get("similar_count", 0))
        h_bias_t = float(mem_data.get("hist_avg_err_t", 0.0))
        h_p_ratio = float(mem_data.get("hist_avg_precip_ratio", 1.0))

        blended_t = (0.7 * l_bias + 0.3 * h_bias_t) if sim_cnt > 0 else l_bias
        blended_p = (0.7 * p_fac + 0.3 * h_p_ratio) if sim_cnt > 0 else p_fac

        if mech_val == "orographic_shadow":
            geo_mult = blended_p if (ptopo_data.get("elev") or 950) < 1350 else max(0.85, blended_p)
            for step_i in range(4):
                t_i = cur_h_idx + step_i
                if t_i < len(precip_out):
                    new_p = round(float(p_base.iloc[t_i]) * geo_mult, 2)
                    precip_out.iloc[t_i] = new_p
                    a_i = day_offset + t_i
                    if a_i < len(api_p_out):
                        api_p_out[a_i] = new_p
            notes.append(
                f"📡 **İleri Saat Uyarısı ({cur_lbl} – {next_lbl}+):** {closed_lbl} dilimindeki Beydağı orografik gölgesi nedeniyle sonraki saatlerin yağış beklentisi **%{int(geo_mult*100)}** oranına çekildi."
            )
        elif mech_val == "virga_dry_layer":
            for step_i in range(3):
                t_i = cur_h_idx + step_i
                if t_i < len(precip_out):
                    new_p = round(float(p_base.iloc[t_i]) * blended_p, 2)
                    precip_out.iloc[t_i] = new_p
                    a_i = day_offset + t_i
                    if a_i < len(api_p_out):
                        api_p_out[a_i] = new_p
            notes.append(
                f"📡 **İleri Saat Uyarısı ({cur_lbl} – {next_lbl}+):** {closed_lbl} dilimindeki kuru alt katman buharlaşması (virga) nedeniyle sonraki saatlerin yağışı **%{int(blended_p*100)}** düzeyine çekildi."
            )

        if abs(blended_t) >= 1.0:
            for step_i in range(4):
                t_i = cur_h_idx + step_i
                if t_i < len(temp_out):
                    w_ar1 = math.exp(-step_i / 2.0)
                    new_t = round(float(t_base.iloc[t_i]) - (blended_t * w_ar1), 1)
                    temp_out.iloc[t_i] = new_t
                    a_i = day_offset + t_i
                    if a_i < len(api_t_out):
                        api_t_out[a_i] = new_t
            notes.append(
                f"📡 **İleri Saat Termal Uyarısı ({cur_lbl} →):** {closed_lbl} saatindeki **{blended_t:+.1f}°C** harmanlanmış sapma nedeniyle **{cur_lbl}** tahmini **{float(temp_out.iloc[cur_h_idx]):.1f}°C** olarak güncellendi."
            )

        if sim_cnt > 0:
            notes.append(
                f"🧠 **Hafıza Kalibrasyonu:** Benzer rüzgâr/nem/rakım koşullarına ait **{sim_cnt} geçmiş kayıt** (ort. termal sapma: **{h_bias_t:+.1f}°C**, yağış çarpanı: **%{int(h_p_ratio*100)}**) tahmine harmanlandı."
            )

        return temp_out, precip_out, api_t_out, api_p_out, notes

    @st.fragment(run_every=60)
    def render_realtime_watchdog():
        now_tr = datetime.now(TR_TZ)

        if st.session_state.current_date != today_date:
            st.markdown(
                """
                <div class="alert-strip" style="border-left: 4px solid #64748b;">
                    ℹ️ <strong>Canlı Doğrulama Devre Dışı:</strong> Saatlik gözlem karşılaştırması yalnızca <strong>bugünün</strong> verisi görüntülenirken çalışır. Başka bir günü incelediğiniz için bu panel pasif.
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        scan_stamp = now_tr.strftime("%H:%M:%S")
        closed_dt = now_tr - timedelta(hours=1)
        next_dt = now_tr + timedelta(hours=1)

        closed_h = closed_dt.hour
        current_h = now_tr.hour
        closed_hour_label = f"{closed_h:02d}:00"
        next_hour_label = f"{next_dt.hour:02d}:00"

        hour_matches_now = df.index[df["time"].dt.hour == current_h].tolist()
        cur_idx_now = int(hour_matches_now[0]) if hour_matches_now else int(np.argmin(np.abs(df["time"].dt.hour - current_h)))

        closed_idx = next(
            (
                i for i, t_val in enumerate(df["time"])
                if hasattr(t_val, "hour") and t_val.hour == closed_h and t_val.date() == closed_dt.date()
            ),
            max(0, cur_idx_now - 1),
        )
        prev_pred_t = float(base_temp_day.iloc[closed_idx]) if len(base_temp_day) > closed_idx else float(mod_temp_now)
        prev_pred_p = float(base_precip_day.iloc[closed_idx]) if len(base_precip_day) > closed_idx else 0.0
        prev_pred_w = float(gust_mean.iloc[closed_idx]) if len(gust_mean) > closed_idx else float(mod_gust_now)

        live_metar_now = fetch_live_metar()
        diag = diagnose_forecast_error_malatya(
            float(dist_lat),
            float(dist_lon),
            closed_hour_label,
            prev_pred_t,
            prev_pred_p,
            prev_pred_w,
            metar_live=live_metar_now,
        )
        ptopo_now = analyze_micro_topography(float(dist_lat), float(dist_lon))
        closed_hour_prefix = f"{closed_dt.strftime('%Y-%m-%d')} {closed_hour_label[:2]}"
        hour_lock_key = f"{closed_hour_prefix}_{dist_tag}_{ptopo_now['place_title']}"

        is_new_hour_event = st.session_state.get("last_logged_hour_key") != hour_lock_key
        if (
            is_new_hour_event
            and diag.get("status") != "unknown"
            and ptopo_now.get("elev") is not None
            and diag.get("obs_wdir") is not None
            and diag.get("obs_rh") is not None
        ):
            mem_stats = save_and_query_learning_memory(
                place_name=ptopo_now["place_title"],
                elev=float(ptopo_now["elev"]),
                terrain_type=ptopo_now["terrain_label"],
                wind_dir=float(diag.get("obs_wdir", 180.0)),
                humidity=float(diag.get("obs_rh", 70.0)),
                cloud_cover=float(diag.get("obs_cloud", 50.0)),
                dew_spread=float(diag.get("dew_spread", 3.0)),
                err_temp=float(diag.get("bias_t", 0.0)),
                err_precip=float(diag.get("err_p", 0.0)),
                precip_ratio=float(diag.get("precip_factor", 1.0)),
                mechanism=diag.get("mechanism", "none"),
                explanation=" | ".join(diag.get("reasons", [])),
                closed_hour_tag=closed_hour_prefix,
            )

            if st.session_state.current_date == today_date and closed_idx < len(probabilities):
                obs_gust_log = (
                    float(live_metar_now["gust_kmh"]) if live_metar_now.get("gust_kmh") is not None
                    else (float(live_metar_now["speed_kmh"]) if live_metar_now.get("speed_kmh") is not None else None)
                )
                obs_temp_log = float(live_metar_now["temp_c"]) if live_metar_now.get("temp_c") is not None else None

                log_validation_entry(
                    mode="Canlı Operasyonel",
                    m_gust=float(gust_mean.iloc[closed_idx]),
                    o_gust=obs_gust_log,
                    d_wind=(float(gust_mean.iloc[closed_idx]) - obs_gust_log) if obs_gust_log is not None else None,
                    m_temp=float(base_temp_day.iloc[closed_idx]),
                    o_temp=obs_temp_log,
                    d_temp=(float(base_temp_day.iloc[closed_idx]) - obs_temp_log) if obs_temp_log is not None else None,
                    rel_score=float(probabilities[closed_idx]),
                    hazards_str=" | ".join(diag.get("reasons", [])) or "METAR'da belirtilen tehlike kodu yok",
                    mc_prob=float(probabilities[closed_idx]),
                    ecmwf_temp=float(t_ec.iloc[closed_idx]) if closed_idx < len(t_ec) else None,
                    gfs_temp=float(t_gfs.iloc[closed_idx]) if closed_idx < len(t_gfs) else None,
                    icon_temp=float(t_icon.iloc[closed_idx]) if closed_idx < len(t_icon) else None,
                    ecmwf_gust=float(ecmwf.iloc[closed_idx]) if closed_idx < len(ecmwf) else None,
                    gfs_gust=float(gfs.iloc[closed_idx]) if closed_idx < len(gfs) else None,
                    icon_gust=float(icon_gusts.iloc[closed_idx]) if closed_idx < len(icon_gusts) else None,
                )

            st.session_state["last_logged_hour_key"] = hour_lock_key
            st.session_state["last_logged_mem_stats"] = mem_stats
            st.session_state["watchdog_latest_diag"] = diag
            st.session_state["watchdog_loc_tag"] = dist_tag
            st.rerun(scope="app")
        else:
            mem_stats = st.session_state.get(
                "last_logged_mem_stats",
                {"similar_count": 0, "hist_avg_err_t": 0.0, "hist_avg_precip_ratio": 1.0},
            )
            st.session_state["watchdog_latest_diag"] = diag
            st.session_state["watchdog_loc_tag"] = dist_tag

        _, _, _, _, recalc_notes = apply_watchdog_adjustments(
            df_day=df,
            t_base=base_temp_day,
            p_base=base_precip_day,
            api_t_7d=api_hourly_temps,
            api_p_7d=api_hourly_precips,
            diag_data=diag,
            mem_data=mem_stats,
            ptopo_data=ptopo_now,
            selected_dt=st.session_state.current_date,
            now_tr=now_tr,
        )

        recalc_html = ""
        if recalc_notes:
            items_html = "".join(f"<li style='margin-bottom:4px;'>{n}</li>" for n in recalc_notes)
            recalc_html = f"<div style='margin-top:8px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.25); color:#38bdf8;'><ul style='margin:0; padding-left:18px;'>{items_html}</ul></div>"

        diag_color = "#22c55e" if diag["status"] == "accurate" else ("#f59e0b" if diag["status"] == "diagnosed" else "#94a3b8")
        diag_title = (
            f"🕐 {closed_hour_label} Olay Raporu (Geçerlilik: {next_hour_label}'a Kadar | Güncelleme: {scan_stamp})"
        )
        reasons_html = "".join(f"<li style='margin-bottom:4px;'>{r}</li>" for r in diag["reasons"])
        st.markdown(
            f"""
            <div style="background: rgba(15, 23, 42, 0.85); border-left: 4px solid {diag_color}; border-radius: 10px; padding: 14px 18px; margin: 12px 0; color: #f8fafc; font-size: 0.9rem;">
                <div style="font-weight: 700; font-size: 0.98rem; margin-bottom: 6px;">{diag_title}</div>
                <div style="color: #cbd5e1; margin-bottom: 8px;">{diag['obs_snapshot']}</div>
                <ul style="margin: 0; padding-left: 18px; color: #e2e8f0;">{reasons_html}</ul>
                {recalc_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_realtime_watchdog()

    if (
        st.session_state.get("watchdog_loc_tag") == dist_tag
        and st.session_state.get("watchdog_latest_diag")
        and st.session_state.current_date == today_date
    ):
        temp, precip, api_hourly_temps, api_hourly_precips, _ = apply_watchdog_adjustments(
            df_day=df,
            t_base=base_temp_day,
            p_base=base_precip_day,
            api_t_7d=api_hourly_temps,
            api_p_7d=api_hourly_precips,
            diag_data=st.session_state["watchdog_latest_diag"],
            mem_data=st.session_state.get("last_logged_mem_stats", {}),
            ptopo_data=topo,
            selected_dt=st.session_state.current_date,
            now_tr=datetime.now(TR_TZ),
        )
        _t_col = next((c for c in df.columns if "temperature_2m" in c), None)
        if _t_col:
            df[_t_col] = temp.values

        precip_types, precip_colors = [], []
        for t_val, wb_val, dew_val, t850_val, t500_val, frz_val, soil_val, vis_val, p_val, g_val, c_val, cin_val, li_val in zip(
            temp.values, wet_bulb_s.values, dew_point_series.values, t850_s.values, t500_s.values,
            frz_level_s.values, soil_t_s.values, visib_s.values, precip.values, gust_mean.values,
            cape_series.values, cin_s.values, li_s.values,
        ):
            is_convective_hail = (
                (c_val >= 800.0 and cin_val <= 100.0 and li_val <= -2.0 and p_val >= 0.5)
                or (t500_val <= -22.0 and c_val >= 600.0 and g_val >= 40.0)
            )
            if p_val <= 0.05:
                if vis_val <= 1000.0 or ((t_val - dew_val) <= 1.2 and g_val <= 10.0):
                    precip_types.append("🌫️ Yoğun Sis / Pus" if t_val > 0 else "🌫️ Kırağı / Donan Sis")
                    precip_colors.append("#94a3b8")
                else:
                    precip_types.append("Yağış Yok")
                    precip_colors.append("rgba(0,0,0,0)")
            elif is_convective_hail:
                precip_types.append("⚡ Dolu / Süper Hücre")
                precip_colors.append("#e91e63")
            elif (wb_val <= 0.5) or (dist_elev is not None and t850_val <= -5.0 and frz_val <= (dist_elev + 250)):
                precip_types.append("❄️ Kar (Örtü Yapıcı)" if soil_val <= 0.5 else "🌨️ Kar / Zemin Islak")
                precip_colors.append("#90caf9")
            elif wb_val <= 1.8 and t850_val <= -3.0:
                precip_types.append("🌨️ Karla Karışık Yağmur")
                precip_colors.append("#64b5f6")
            else:
                precip_types.append("💧 Sıvı Yağmur")
                precip_colors.append("#0288d1")

        df["precip_type"] = pd.Series(precip_types, index=df.index)
        is_snow_phase = df["precip_type"].str.contains("Kar", na=False).astype(int)
        hail_potential = (df["precip_type"] == "⚡ Dolu / Süper Hücre").astype(int)
        _cc_col = next((c for c in df.columns if "cloud_cover" in c), None)
        _cc_vals = df[_cc_col].astype(float).fillna(50.0).values if _cc_col else np.full(len(df), 50.0)
        frost_index = ((temp.values <= 1.5) & (_cc_vals <= 35.0) & (w_speed_series.values <= 14.0)).astype(float)
        dew_depression = np.clip(temp.values - dew_point_series.values, 0.0, 25.0)
        X_input = np.column_stack([
            w_speed_series.values,
            pressure_diff.values,
            mountain_blockage.values,
            gust_factor.values,
            is_snow_phase.values,
            hail_potential.values,
            frost_index,
            dew_depression,
        ])[:, :len(weights)]
        X_norm = (X_input - mean) / std
        probabilities = sigmoid(np.dot(X_norm, weights) + bias) * 100.0
    

    def detect_malatya_winter_front(df_hourly: pd.DataFrame, now_dt: datetime, district_name: str = "Malatya"):
        try:
        
            if df_hourly is None or len(df_hourly) < 6:
                return None
            idx = int(np.argmin(np.abs(df_hourly["time"].dt.hour - now_dt.hour)))
            start_i = max(0, idx - 3)
            end_i = min(len(df_hourly) - 1, idx + 3)
            wdir_col = next((c for c in df_hourly.columns if "wind_direction" in c or "wind_dir" in c), None)
            temp_col = next((c for c in df_hourly.columns if "temperature" in c or "temp" in c), None)
            pres_col = next((c for c in df_hourly.columns if "pressure" in c), None)
            if not wdir_col or not temp_col:
                return None
            dir_before = float(df_hourly[wdir_col].iloc[start_i])
            dir_after = float(df_hourly[wdir_col].iloc[end_i])
            temp_before = float(df_hourly[temp_col].iloc[start_i])
            temp_after = float(df_hourly[temp_col].iloc[end_i])
            temp_drop = temp_after - temp_before
            pres_jump = (float(df_hourly[pres_col].iloc[end_i]) - float(df_hourly[pres_col].iloc[start_i])) if pres_col else 0.0
            is_southerly = 110.0 <= dir_before <= 250.0
            is_northerly = (dir_after >= 290.0) or (dir_after <= 70.0)
            if is_southerly and is_northerly and temp_drop <= -2.5:
                return (
                    "🚨 **KIŞ CEPHESİ GEÇİŞİ (Lodos → Poyraz/Karayel Kırılması):** "
                    f"Rüzgâr {int(dir_before)}° yönünden {int(dir_after)}° yönüne dönüyor; "
                    f"sıcaklıkta **{abs(temp_drop):.1f}°C** ani düşüş ve cephe yağışı/buzlanma riski var."
                )
            elif temp_drop <= -4.0 and temp_after <= 1.0:
                return (
                    "❄️ **ANİ AYAZ VE SERT SOĞUMA UYARISI:** "
                    f"Önümüzdeki saatlerde sıcaklık **{abs(temp_drop):.1f}°C** birden gerileyerek "
                    f"**{temp_after:.1f}°C** seviyesine iniyor; {district_name} ve çevre yüksek kesimlerinde buzlanma bekleniyor."
                )
            elif pres_jump >= 3.5 and is_northerly:
                return (
                    "🌬️ **KUZEYLİ YÜKSEK BASINÇ TAKVİYESİ:** "
                    f"Basınçta **+{pres_jump:.1f} hPa** artışla birlikte kuzeyli soğuk hava akışı güçleniyor."
                )
            return None
        except Exception:
            return None
    
    _front_alert = detect_malatya_winter_front(df, datetime.now(TR_TZ), active_location_name.split(" (")[0])
    if _front_alert:
        st.warning(_front_alert)
    
    # ==============================================================================
    # 🗂️ 3 ANA SEKME İLE SADELEŞTİRİLMİŞ MODÜLER YAPI
    # ==============================================================================
    tab_forecast, tab_radar_map, tab_ai_nwp = st.tabs([
        "🌤️ Genel Bakış & 7 Günlük Tahmin",
        "🛰️ Canlı Radar & Havza Haritası",
        "🧠 Yapay Zekâ (XAI) & NWP Modelleri",
    ])
    
    # ------------------------------------------------------------------------------
    # SEKME 1: 7 GÜNLÜK TIKLANABİLİR TAHMİN + 24 SAATLİK AKIŞ + SEKTÖREL REÇETELER
    # ------------------------------------------------------------------------------
    with tab_forecast:
        gunler_tr = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    
        def get_accurate_weather_display(wmo_code, cloud, precip_val, temp_val, cape_val, is_day):
            if wmo_code in [95, 96, 99] or cape_val >= 900:
                return "⛈️", "Gök Gürültülü Oraj"
            elif wmo_code in [71, 73, 75, 77, 85, 86] or (precip_val >= 0.05 and temp_val <= 1.2):
                return "❄️", "Kar Yağışlı"
            elif wmo_code in [65, 82]:
                return "🌧️", "Kuvvetli Sağanak"
            elif wmo_code in [51, 53, 55, 61, 63, 80, 81] or precip_val > 0.05:
                return ("🌦️", "Sağanak Yağış") if is_day else ("🌧️", "Yağmurlu")
            elif wmo_code in [45, 48]:
                return "🌫️", "Puslu / Sisli"
    
            if wmo_code == 3 or cloud >= 80:
                return "☁️", "Çok Bulutlu"
            elif wmo_code == 2 or (45 <= cloud < 80):
                return ("⛅", "Parçalı Bulutlu") if is_day else ("☁️🌙", "Parçalı Bulutlu")
            elif wmo_code == 1 or (15 <= cloud < 45):
                return ("🌤️", "Az Bulutlu") if is_day else ("🌤️🌙", "Az Bulutlu")
            else:
                return ("☀️", "Açık / Güneşli") if is_day else ("🌙", "Açık / Gece")
    
        now_time = datetime.now(TR_TZ)
        forecast_dates_7d = [(now_time + timedelta(days=i)).date() for i in range(7)]
    
        # 7 Günlük Tıklanabilir Gündüz / Gece Özet Kartları
        summary_cols = st.columns(7)
        for d_idx in range(7):
            dt_day = now_time + timedelta(days=d_idx)
            card_date = dt_day.date()
            day_label = "Bugün" if d_idx == 0 else gunler_tr[dt_day.weekday()]
            date_short = dt_day.strftime("%d.%m")
            is_selected_card = (st.session_state.current_date == card_date)
    
            s_h = d_idx * 24
            e_h = min(s_h + 24, len(api_hourly_temps))
            idx_day = min(s_h + 14, len(api_hourly_temps) - 1) if api_hourly_temps else -1
            idx_night = min(s_h + 22, len(api_hourly_temps) - 1) if api_hourly_temps else -1
    
            if idx_day >= 0 and e_h > s_h:
                day_icon, day_desc = get_accurate_weather_display(
                    int(api_hourly_codes[idx_day]), api_hourly_clouds[idx_day],
                    api_hourly_precips[idx_day], api_hourly_temps[idx_day],
                    api_hourly_capes[idx_day], is_day=True
                )
                night_icon, _ = get_accurate_weather_display(
                    int(api_hourly_codes[idx_night]), api_hourly_clouds[idx_night],
                    api_hourly_precips[idx_night], api_hourly_temps[idx_night],
                    api_hourly_capes[idx_night], is_day=False
                )
                t_max_disp = f"{int(round(max(api_hourly_temps[s_h:e_h])))}°"
                t_min_disp = f"{int(round(min(api_hourly_temps[s_h:e_h])))}°"
                pop_max_v = int(max(api_hourly_pops[s_h:e_h]))
                pop_badge = f"💧 %{pop_max_v}" if pop_max_v >= 15 else "☀️ Kuru"
                pop_badge_color = "#38bdf8" if pop_max_v >= 15 else "#94a3b8"
            else:
                df_fb_day = df_raw[df_raw["time"].dt.date == card_date]
                fb_t_col = next((c for c in ("temperature_2m_ecmwf_ifs", "temperature_2m") if c in df_fb_day.columns), None)
                fb_p_col = next((c for c in ("precipitation_ecmwf_ifs", "precipitation") if c in df_fb_day.columns), None)
                fb_c_col = next((c for c in ("cloud_cover_ecmwf_ifs", "cloud_cover") if c in df_fb_day.columns), None)
                if not df_fb_day.empty and fb_t_col is not None and df_fb_day[fb_t_col].notna().any():
                    fb_temps = df_fb_day[fb_t_col].dropna().astype(float)
                    fb_prec = df_fb_day[fb_p_col].fillna(0.0).astype(float) if fb_p_col else pd.Series(0.0, index=df_fb_day.index)
                    fb_cld = float(df_fb_day[fb_c_col].fillna(30.0).mean()) if fb_c_col else 30.0
                    day_icon, day_desc = get_accurate_weather_display(0, fb_cld, float(fb_prec.max()), float(fb_temps.max()), 0.0, is_day=True)
                    night_icon, _ = get_accurate_weather_display(0, fb_cld, float(fb_prec.max()), float(fb_temps.min()), 0.0, is_day=False)
                    t_max_disp = f"{int(round(float(fb_temps.max())))}°"
                    t_min_disp = f"{int(round(float(fb_temps.min())))}°"
                    has_fb_rain = float(fb_prec.sum()) >= 0.2
                    pop_badge = f"💧 {fb_prec.sum():.1f} mm" if has_fb_rain else "☀️ Kuru"
                    pop_badge_color = "#38bdf8" if has_fb_rain else "#94a3b8"
                else:
                    day_icon, day_desc, night_icon = "⚪", "Veri yok", "⚪"
                    t_max_disp, t_min_disp = "—", "—"
                    pop_badge = "Veri yok"
                    pop_badge_color = "#64748b"
    
            border_style = (
                "border: 1.8px solid #38bdf8; background: rgba(56, 189, 248, 0.12); box-shadow: 0 4px 14px rgba(56, 189, 248, 0.15);"
                if is_selected_card
                else ""
            )
    
            with summary_cols[d_idx]:
                st.markdown(
                    f"""
                    <div class="day-summary-card" style="{border_style} margin-bottom: 6px;">
                        <div style="font-size: 0.85rem; font-weight: 800; color: #ffffff;">{day_label}</div>
                        <div style="font-size: 0.72rem; color: #90caf9; margin-bottom: 6px;">{date_short}</div>
                        <div style="display: flex; justify-content: center; align-items: center; gap: 6px; margin: 4px 0;">
                            <span title="Gündüz" style="font-size: 1.45rem;">{day_icon}</span>
                            <span style="color: rgba(255,255,255,0.2); font-size: 0.9rem;">/</span>
                            <span title="Gece" style="font-size: 1.25rem;">{night_icon}</span>
                        </div>
                        <div style="font-size: 0.70rem; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-bottom: 5px;">{day_desc}</div>
                        <div style="font-size: 0.95rem; font-weight: 800;">
                            <span style="color: #ffb74d;">{t_max_disp}</span> <span style="color: #64748b;">/</span> <span style="color: #64b5f6;">{t_min_disp}</span>
                        </div>
                        <div style="font-size: 0.70rem; font-weight: 700; color: {pop_badge_color}; margin-top: 4px;">{pop_badge}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                btn_label = "✓ Seçili" if is_selected_card else "İncele"
                if st.button(
                    btn_label,
                    key=f"select_day_card_{d_idx}",
                    type="primary" if is_selected_card else "secondary",
                    use_container_width=True,
                ):
                    if card_date in available_dates:
                        st.session_state.current_date = card_date
                        st.rerun()
    
        # Seçili Günün Başlığı ve 24 Saatlik Detaylı Akışı
        selected_dt = st.session_state.current_date
        selected_day_name = "Bugün" if selected_dt == today_date else gunler_tr[selected_dt.weekday()]
        st.markdown(
            f"<div style='font-size: 1.02rem; font-weight: 700; color: #f8fafc; margin: 12px 0 6px 0;'>"
            f"🕒 {selected_day_name} ({selected_dt.strftime('%d %B %Y')}) — {active_location_name.split(' (')[0]} Saatlik Hava Akışı</div>",
            unsafe_allow_html=True,
        )
    
        if selected_dt in forecast_dates_7d and len(api_hourly_temps) > 0:
            d_idx = forecast_dates_7d.index(selected_dt)
            sr_dt, ss_dt = None, None
            try:
                if d_idx < len(sunrise_list):
                    sr_dt = datetime.fromisoformat(sunrise_list[d_idx])
                if d_idx < len(sunset_list):
                    ss_dt = datetime.fromisoformat(sunset_list[d_idx])
            except Exception:
                pass
    
            sr_time_str = sr_dt.strftime("%H:%M") if sr_dt else "06:44"
            ss_time_str = ss_dt.strftime("%H:%M") if ss_dt else "17:47"
            sr_hour = sr_dt.hour if sr_dt else 6
            ss_hour = ss_dt.hour if ss_dt else 17
    
            day_start_hour = d_idx * 24
            timeline_items = []
            chart_hours, chart_temps, chart_pops = [], [], []
    
            for h in range(24):
                abs_hour_idx = day_start_hour + h
    
                t_val = api_hourly_temps[abs_hour_idx] if abs_hour_idx < len(api_hourly_temps) else float(temp.iloc[min(h, len(temp)-1)])
                p_val = api_hourly_precips[abs_hour_idx] if abs_hour_idx < len(api_hourly_precips) else float(precip.iloc[min(h, len(precip)-1)])
                pop_val = int(api_hourly_pops[abs_hour_idx]) if abs_hour_idx < len(api_hourly_pops) else (65 if p_val > 0.1 else 5)
                c_val = api_hourly_clouds[abs_hour_idx] if abs_hour_idx < len(api_hourly_clouds) else float(cloud_cover.iloc[min(h, len(cloud_cover)-1)])
                code_val = int(api_hourly_codes[abs_hour_idx]) if abs_hour_idx < len(api_hourly_codes) else 0
                cape_val = api_hourly_capes[abs_hour_idx] if abs_hour_idx < len(api_hourly_capes) else float(cape_series.iloc[min(h, len(cape_series)-1)])
    
                chart_hours.append(f"{h:02d}:00")
                chart_temps.append(round(float(t_val), 1))
                chart_pops.append(pop_val)
    
                if sr_dt and ss_dt:
                    is_day = (sr_dt.hour <= h <= ss_dt.hour)
                else:
                    is_day = 6 <= h < 18
    
                icon_h, desc_h = get_accurate_weather_display(code_val, c_val, p_val, t_val, cape_val, is_day)
                is_current_hour_card = (d_idx == 0 and h == now_time.hour)
    
                timeline_items.append({
                    "time": f"{h:02d}:00",
                    "temp": f"{int(round(t_val))}°",
                    "icon": icon_h,
                    "desc": desc_h,
                    "pop": pop_val,
                    "precip": p_val,
                    "special": False,
                    "is_now": is_current_hour_card,
                })
    
                if h == sr_hour:
                    timeline_items.append({
                        "time": sr_time_str,
                        "title": "Gün Doğumu",
                        "icon": "🌅",
                        "desc": "Doğuş Anı",
                        "special": True,
                        "color": "#f59e0b",
                    })
    
                if h == ss_hour:
                    timeline_items.append({
                        "time": ss_time_str,
                        "title": "Gün Batımı",
                        "icon": "🌇",
                        "desc": "Batış Anı",
                        "special": True,
                        "color": "#f97316",
                    })
    
            day_slice_temps = api_hourly_temps[day_start_hour:day_start_hour + 24]
            day_slice_precips = api_hourly_precips[day_start_hour:day_start_hour + 24]
        else:
            timeline_items = []
            chart_hours, chart_temps, chart_pops = [], [], []
            for h in range(min(24, len(df))):
                t_val = float(temp.iloc[h])
                p_val = float(precip.iloc[h])
                c_val = float(cloud_cover.iloc[h])
                cape_val = float(cape_series.iloc[h])
                pop_val = 70 if p_val > 0.1 else 5
                is_day = 6 <= h < 18
                icon_h, desc_h = get_accurate_weather_display(0, c_val, p_val, t_val, cape_val, is_day)
    
                chart_hours.append(f"{h:02d}:00")
                chart_temps.append(round(t_val, 1))
                chart_pops.append(pop_val)
                timeline_items.append({
                    "time": f"{h:02d}:00",
                    "temp": f"{int(round(t_val))}°",
                    "icon": icon_h,
                    "desc": desc_h,
                    "pop": pop_val,
                    "precip": p_val,
                    "special": False,
                    "is_now": False,
                })
            day_slice_temps = chart_temps
            day_slice_precips = [float(x) for x in precip.values[:24]]
    
        cards_html = ""
        for item in timeline_items:
            if item.get("special"):
                cards_html += (
                    f'<div style="min-width: 105px; flex-shrink: 0; background: rgba(245, 158, 11, 0.08); '
                    f'border: 1.5px solid {item["color"]}; border-radius: 12px; padding: 12px 6px; text-align: center;">'
                    f'<div style="font-size: 0.88rem; font-weight: 800; color: {item["color"]};">{item["time"]}</div>'
                    f'<div style="font-size: 1.8rem; margin: 4px 0;">{item["icon"]}</div>'
                    f'<div style="font-size: 0.82rem; font-weight: 800; color: #ffffff; white-space: nowrap;">{item["title"]}</div>'
                    f'<div style="font-size: 0.70rem; font-weight: 700; color: {item["color"]};">{item["desc"]}</div>'
                    f"</div>"
                )
            else:
                pop_color = "#38bdf8" if item["pop"] >= 20 else "#64748b"
                precip_sub = f'<div style="font-size: 0.65rem; color: #38bdf8; font-weight: 700;">{item["precip"]:.1f} mm</div>' if item["precip"] > 0.05 else ""
                card_border = "2px solid #22c55e" if item.get("is_now") else "1px solid rgba(255, 255, 255, 0.08)"
                card_bg = "rgba(34, 197, 94, 0.12)" if item.get("is_now") else "rgba(255, 255, 255, 0.025)"
                time_label = f"📍 {item['time']}" if item.get("is_now") else item["time"]
                time_color = "#4ade80" if item.get("is_now") else "#90caf9"
    
                cards_html += (
                    f'<div style="min-width: 96px; flex-shrink: 0; background: {card_bg}; border: {card_border}; '
                    f'border-radius: 12px; padding: 10px 6px; text-align: center;">'
                    f'<div style="font-size: 0.86rem; font-weight: 800; color: {time_color};">{time_label}</div>'
                    f'<div style="font-size: 1.8rem; margin: 2px 0;">{item["icon"]}</div>'
                    f'<div style="font-size: 1.15rem; font-weight: 800; color: #ffffff;">{item["temp"]}</div>'
                    f'<div style="font-size: 0.70rem; color: #b0bec5; margin-bottom: 4px; white-space: nowrap;">{item["desc"]}</div>'
                    f'<div style="font-size: 0.72rem; font-weight: 800; color: {pop_color};">💧 %{item["pop"]}</div>'
                    f"{precip_sub}"
                    f"</div>"
                )
    
        st.markdown(
            f'<div class="hourly-scroll-container" style="display: flex; gap: 10px; overflow-x: auto; padding: 8px 4px 12px 4px;">{cards_html}</div>',
            unsafe_allow_html=True,
        )
    
        fig_mini = go.Figure()
        fig_mini.add_trace(
            go.Scatter(
                x=chart_hours,
                y=chart_temps,
                mode="lines+markers+text",
                text=[f"{int(round(t))}°" for t in chart_temps],
                textposition="top center",
                textfont=dict(size=10, color="#ffb74d"),
                name="Sıcaklık (°C)",
                line=dict(color="#ff9800", width=2.5, shape="spline"),
                marker=dict(size=5, color="#ffb74d"),
            )
        )
        fig_mini.add_trace(
            go.Bar(
                x=chart_hours,
                y=chart_pops,
                name="Yağış İhtimali (%)",
                marker_color="rgba(56, 189, 248, 0.22)",
                yaxis="y2",
            )
        )
        fig_mini.update_layout(
            height=160,
            margin=dict(l=10, r=10, t=20, b=10),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.015)",
            showlegend=False,
            xaxis=dict(showgrid=False, tickfont=dict(size=10, color="#94a3b8")),
            yaxis=dict(visible=False, range=[(min(chart_temps) - 3) if chart_temps else 0, (max(chart_temps) + 4) if chart_temps else 25]),
            yaxis2=dict(visible=False, overlaying="y", side="right", range=[0, 110]),
            hovermode="x unified",
        )
        st.plotly_chart(fig_mini, use_container_width=True, config={"displayModeBar": False}, key=f"mini_chart_{selected_dt}")
    
        if day_slice_temps and day_slice_precips:
            snow_24h_cm, _ = calculate_snow_accumulation_cm(
                day_slice_temps,
                day_slice_precips,
                hours=24,
                soil_temps=soil_t_s.values,
            )
            if snow_24h_cm > 0.0:
                snow_status = (
                    "İnce Beyaz Örtü (Buzlanma Tehlikesi)"
                    if snow_24h_cm < 3.0
                    else (
                        "Kuvvetli Kar Yağışı (Trafik ve Tipi Riski)"
                        if snow_24h_cm < 10.0
                        else "🚨 Yoğun Kar Fırtınası (Afet Protokolü)"
                    )
                )
                snow_color = "#38bdf8" if snow_24h_cm < 3.0 else ("#f59e0b" if snow_24h_cm < 10.0 else "#ef4444")
                st.markdown(
                    f"""
                    <div style="background: rgba(14, 165, 233, 0.08); border: 1.5px solid {snow_color}; border-radius: 12px; padding: 12px 18px; margin: 10px 0; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                        <div>
                            <div style="font-weight: 800; font-size: 1.02rem; color: #ffffff;">❄️ 24 Saatlik Tahmini Kar Birikimi: <span style="color: {snow_color}; font-size: 1.2rem;">{snow_24h_cm} cm</span></div>
                            <div style="font-size: 0.82rem; color: #94a3b8; margin-top: 2px;">{snow_status} • <em>Kuchera SLR Dinamik Kristalizasyon Modeli</em></div>
                        </div>
                        <span style="background: {snow_color}; color: #000; font-weight: 800; font-size: 0.74rem; padding: 3px 8px; border-radius: 4px;">KAR ÖRTÜSÜ</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    
        st.write("")
        st.markdown(f"##### 📋 {selected_day_name} Günü Sektörel Operasyonel Reçeteler")
    
        if is_radiation_frost_danger:
            kayisi_status, kayisi_border = "🚨 ACİL DON TEDBİRİ", "#f44336"
            kayisi_recete = f"• Sıcaklık {night_min_temp:.1f}°C'ye iniyor. Don savar pervaneleri devreye alın veya yağmurlama sistemiyle koruyucu buz zırhı oluşturun."
        elif hail_potential.sum() > 0 or (selected_dt == today_date and metar["is_hail"]):
            kayisi_status, kayisi_border = "⚡ DOLU UYARISI", "#e91e63"
            kayisi_recete = "• Koruma filelerini gerin; açıkta bulunan hasat ekipmanlarını kapalı depolara çekin."
        else:
            kayisi_status, kayisi_border = "🟢 RİSK YOK", "#4caf50"
            kayisi_recete = "• Sıcaklıklar don eşiğinin üzerinde. Standart bakım ve sulama sürdürülebilir."
    
        if peak_gust >= 50.0:
            santiye_status, santiye_border = "🚨 VİNÇ KİLİDİ", "#f44336"
            santiye_recete = f"• Hamle {peak_gust:.1f} km/s ile limitleri aşıyor. Kule vinç bomlarını fırdöndüye alın; iskele çalışmalarını durdurun."
        elif peak_gust >= 35.0:
            santiye_status, santiye_border = "🟡 DİKKAT", "#ff9800"
            santiye_recete = "• Hafif çatı ve kalıp malzemelerini sabitleyin; kule vinçlerde yük limitini düşürün."
        else:
            santiye_status, santiye_border = "🟢 GÜVENLİ", "#4caf50"
            santiye_recete = "• Rüzgâr güvenli sınırda. Kaldırma ve iskele faaliyetleri rutin devam edebilir."
    
        if is_snow_phase.sum() > 0 or (temp.min() <= 1.0 and precip.sum() > 0.5):
            loj_status, loj_border = "❄️ BUZLANMA & TUZLAMA", "#2196f3"
            loj_recete = f"• {active_location_name.split(' (')[0]} yüksek geçitleri ve bağlantı yollarında tuzlama ve gizli buzlanma tedbiri uygulanmalıdır."
        elif selected_dt == today_date and (metar["is_fog"] or (metar["visib_m"] and metar["visib_m"] <= 1200)):
            loj_status, loj_border = "🌫️ GÖRÜŞ KISITI", "#ff9800"
            loj_recete = f"• Erhaç görüşü {metar['visib_m']} m. Sis farları ve takip mesafesi protokolü uygulanmalıdır."
        else:
            loj_status, loj_border = "🟢 AÇIK GÜZERGAH", "#4caf50"
            loj_recete = "• Ana arterlerde engel bulunmuyor. Şehirlerarası lojistik ve uçuşlar normal akışında."
    
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown(f'<div class="directive-card" style="border-left: 4px solid {kayisi_border};"><strong style="color: #ffb74d;">🍑 Tarım (Kayısı)</strong><div style="font-weight:700; color:{kayisi_border}; font-size:0.85rem; margin:4px 0;">{kayisi_status}</div><div style="font-size:0.82rem; color:#cbd5e1;">{kayisi_recete}</div></div>', unsafe_allow_html=True)
        with d2:
            st.markdown(f'<div class="directive-card" style="border-left: 4px solid {santiye_border};"><strong style="color: #90caf9;">🏗️ Şantiye & Vinç</strong><div style="font-weight:700; color:{santiye_border}; font-size:0.85rem; margin:4px 0;">{santiye_status}</div><div style="font-size:0.82rem; color:#cbd5e1;">{santiye_recete}</div></div>', unsafe_allow_html=True)
        with d3:
            st.markdown(f'<div class="directive-card" style="border-left: 4px solid {loj_border};"><strong style="color: #a5d6a7;">🚛 Lojistik & Ulaşım</strong><div style="font-weight:700; color:{loj_border}; font-size:0.85rem; margin:4px 0;">{loj_status}</div><div style="font-size:0.82rem; color:#cbd5e1;">{loj_recete}</div></div>', unsafe_allow_html=True)
    
    # ------------------------------------------------------------------------------
    # SEKME 2: CANLI RADAR & TOPOGRAFİK HAVZA HARİTASI
    # ------------------------------------------------------------------------------
    with tab_radar_map:
        st.markdown("##### 🛰️ Canlı Meteoroloji Radarı & Dinamik Kütle Yörüngesi")
        windy_radar_html = f"""
        <iframe
            width="100%"
            height="480"
            src="https://embed.windy.com/embed2.html?lat={dist_lat}&lon={dist_lon}&detailLat={dist_lat}&detailLon={dist_lon}&width=100%25&height=480&zoom=9&level=surface&overlay=rain&product=ecmwf&menu=&message=true&marker=true&calendar=now&pressure=&type=map&location=coordinates&detail=&metricWind=km%2Fh&metricTemp=%C2%B0C&radarRange=-1"
            frameborder="0"
            style="border-radius: 12px; border: 1px solid rgba(255,255,255,0.12);">
        </iframe>
        """
        st.components.v1.html(windy_radar_html, height=495)
        st.caption("🛰️ Radar yansıtırlık verileri: Weather data by RainViewer | Görsel katman: Windy")
    
        now_hour_radar = datetime.now(TR_TZ).hour
        cur_idx_radar = now_hour_radar if now_hour_radar < len(df) else int(np.argmin(np.abs(df["time"].dt.hour - now_hour_radar)))
    
        cur_wind_deg = float(wind_dir_series.iloc[cur_idx_radar])
        cur_wind_spd = float(w_speed_series.iloc[cur_idx_radar])
        current_p = float(precip.iloc[cur_idx_radar])
        current_c = float(cloud_cover.iloc[cur_idx_radar])
        upcoming_p = any(p > 0.05 for p in api_hourly_precips[:4]) if len(api_hourly_precips) >= 4 else False
    
        rv_echo = analyze_live_radar_echo_malatya(float(dist_lat), float(dist_lon))
        if rv_echo.get("status") == "echo_detected":
            st.info(f"📡 **RainViewer Gerçek Radar Tespiti:** {rv_echo['summary']} (Kapsama oranı: %{rv_echo.get('echo_area_percent', 0)})")
        elif rv_echo.get("status") in ("no_coverage", "insufficient_coverage"):
            st.caption(f"ℹ️ {rv_echo['summary']}")

        if rv_echo.get("status") == "echo_detected":
            nowcast = analyze_radar_nowcast(float(dist_lat), float(dist_lon))
            if nowcast.get("status") == "ok":
                conf_color = {"yüksek": "#22c55e", "orta": "#f59e0b", "düşük": "#94a3b8"}.get(nowcast["confidence"], "#94a3b8")
                nc1, nc2, nc3, nc4 = st.columns(4)
                nc1.metric("💨 Hareket Hızı", f"{nowcast['speed_kmh']:.1f} km/s", delta=nowcast["direction_name"])
                nc2.metric("⏱️ Güvenilir Ufuk", f"~{nowcast['horizon_min']} dk")
                nc3.metric("📊 Şiddet Değişimi", f"%{nowcast['dbz_change_pct']:+.0f}")
                nc4.metric("🎯 Güven Seviyesi", nowcast["confidence"].capitalize())
                st.markdown(
                    f"""
                    <div class="benchmark-box" style="border-left: 4px solid {conf_color}; margin-top: 4px;">
                        <strong style="color: {conf_color};">🧭 Nowcasting (Kısa Vadeli Hareket) Analizi</strong>
                        <div style="font-size: 0.86rem; color: #cbd5e1; margin-top: 6px;">{nowcast['summary']}</div>
                        <div style="font-size: 0.74rem; color: #78909c; margin-top: 4px;">
                            {nowcast['frames_used']} ardışık radar karesi analiz edildi • en son kare {nowcast['frame_age_min']:.0f} dk önce üretildi
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif nowcast.get("status") == "insufficient_frames":
                st.caption(f"ℹ️ {nowcast['summary']}")

        has_active_radar_echo = bool(rv_echo.get("active")) or (current_p > 0.05) or upcoming_p
    
        if not has_active_radar_echo:
            st.markdown(
                """
                <div class="benchmark-box" style="border-left: 4px solid #22c55e; margin-top: 6px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; flex-wrap: wrap; gap: 6px;">
                        <strong style="color: #4ade80; font-size: 0.95rem;">🟢 RADAR YANKISI TEMİZ: Bölge Genelinde Aktif Kütle Saptanmadı</strong>
                        <span style="background: rgba(34, 197, 94, 0.15); border: 1px solid #22c55e; color: #22c55e; font-weight: 800; font-size: 0.76rem; padding: 2px 8px; border-radius: 4px;">Durum: Sakin / Açık</span>
                    </div>
                    <div style="font-size: 0.86rem; line-height: 1.5; color: #cbd5e1;">
- <strong>Yansıtırlık Eşiği:</strong> Malatya havzası ve çevre menzilde (0-60 km) 15 dBZ üzeri konvektif yağış hücresi bulunmamaktadır.<br>
- <strong>Nowcast Durumu:</strong> Atmosferik sütun kararlı. Kütle oluşumu algılandığında orografik yörünge motoru otomatik devreye girecektir.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            cur_cape = float(cape_series.iloc[cur_idx_radar]) if not cape_series.empty else 0.0
            upcoming_max_p = max(api_hourly_precips[:4]) if len(api_hourly_precips) >= 4 else current_p
            effective_p = max(current_p, upcoming_max_p)
    
            if cur_wind_spd < 9.0:
                traj_title = "⚠️ DURAĞAN KÜTLE: Yerel Çanak İçi Hapsolma Riski"
                traj_target = "Malatya Merkez, Yeşilyurt, Battalgazi"
                traj_color = "#f97316"
                traj_desc = (
                    f"Adveksiyon hızı düşük ({cur_wind_spd:.1f} km/s); kütleler yatay ötelenemiyor. "
                    "Gelişen bulutlar çanak içinde asılı kalarak lokal yağış bırakabilir."
                )
            elif 190 <= cur_wind_deg <= 240:
                traj_title = "⚠️ GÜNEYBATI AKIŞI: Beydağları Orografik Sapması (Elazığ Kırılması)"
                traj_target = "Elazığ, Baskil, Keban, Hazar Havzası"
                traj_color = "#f97316"
                traj_desc = (
                    f"Güneybatılı akış ({cur_wind_deg:.0f}°, {cur_wind_spd:.1f} km/s) Beydağları engeline çarpıp "
                    "Fırat Kanyonu koridoruna bükülerek Elazığ hattına yöneliyor."
                )
            elif 140 <= cur_wind_deg < 190:
                traj_title = "↗️ GÜNEY AKIŞI: Kuzey Oluğu (Hekimhan - Kangal - Sivas Hattı)"
                traj_target = "Yazıhan, Hekimhan, Kuluncak, Kangal, Sivas"
                traj_color = "#38bdf8"
                traj_desc = (
                    f"Güneyli rüzgâr ({cur_wind_deg:.0f}°, {cur_wind_spd:.1f} km/s) kütleleri şehir merkezine "
                    "bırakmadan Tohma Çayı ve Hekimhan vadisi boyunca kuzeye taşıyor."
                )
            elif 240 < cur_wind_deg <= 290:
                traj_title = "➡️ BATI SİKLONİK AKIŞI: Yukarı Fırat & Doğu Koridoru"
                traj_target = "Karakaya Barajı, Baskil, Tunceli Vadisi, Bingöl"
                traj_color = "#a855f7"
                traj_desc = (
                    f"Batılı akış ({cur_wind_deg:.0f}°, {cur_wind_spd:.1f} km/s) Karakaya Baraj Gölü üzerinden "
                    "nem kazanarak doğu yamaçlarına ilerliyor."
                )
            else:
                traj_title = "🟢 SİNOPTİK DEĞERLENDİRME: Standart Geçiş Rotası"
                traj_target = "Bölgesel Yayılım / Kararlı Vadi Akışı"
                traj_color = "#22c55e"
                traj_desc = (
                    f"Rüzgâr akışı ({cur_wind_deg:.0f}°, {cur_wind_spd:.1f} km/s) belirgin bir orografik sapmaya "
                    "uğramadan genel rotasını takip ediyor."
                )

            advection_badge = f"Adveksiyon: {cur_wind_spd:.1f} km/s • {int(round(cur_wind_deg))}°"

            st.markdown(
                f"""
                <div class="benchmark-box" style="border-left: 4px solid {traj_color}; margin-top: 6px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; flex-wrap: wrap; gap: 6px;">
                        <strong style="color: {traj_color}; font-size: 0.95rem;">{traj_title}</strong>
                        <span style="background: {traj_color}; color: #000; font-weight: 800; font-size: 0.76rem; padding: 2px 8px; border-radius: 4px;">{advection_badge}</span>
                    </div>
                    <div style="font-size: 0.86rem; line-height: 1.5; color: #cbd5e1;">
- <strong>Öngörülen Rota:</strong> {traj_target}<br>
- <strong>Mekanizma:</strong> {traj_desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
        st.write("")
        st.markdown("##### 🧭 Dinamik Afet Risk Haritası & 15 Dakikalık Zaman Çizelgesi")
    
        now_dt = datetime.now(TR_TZ)
        cur_real_h = now_dt.hour
        cur_real_m = int(round(now_dt.minute / 15.0) * 15)
        if cur_real_m == 60:
            cur_real_h = min(23, cur_real_h + 1)
            cur_real_m = 0
    
        is_viewing_today = (mode == "Canlı Operasyonel" and st.session_state.current_date == today_date)
        default_hour = cur_real_h if is_viewing_today else peak_idx
        default_min = cur_real_m if is_viewing_today else 0
    
        time_slots = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
        default_time_str = f"{default_hour:02d}:{default_min:02d}"
    
        if "selected_time_slot" not in st.session_state or st.session_state.selected_time_slot not in time_slots:
            st.session_state.selected_time_slot = default_time_str
    
        t_btn_col, t_slider_col = st.columns([1.2, 4.8])
        with t_btn_col:
            btn_text = f"📍 Canlı Saat ({cur_real_h:02d}:{cur_real_m:02d})" if is_viewing_today else f"⚡ Pik Saat ({peak_idx:02d}:00)"
            if st.button(btn_text, use_container_width=True):
                st.session_state.selected_time_slot = default_time_str
                st.rerun()
    
        with t_slider_col:
            sel_time = st.select_slider(
                "24 Saatlik Zaman Çizelgesi:",
                options=time_slots,
                value=st.session_state.selected_time_slot,
                key="time_stepper_slider",
                label_visibility="collapsed",
            )
            if sel_time != st.session_state.selected_time_slot:
                st.session_state.selected_time_slot = sel_time
                st.rerun()
    
            st.markdown(
                """
                <div style="display: flex; justify-content: space-between; font-family: monospace; font-size: 0.74rem; color: #78909c; padding: 0 4px; margin-top: -8px; margin-bottom: 8px;">
                    <span>00:00</span><span>03:00</span><span>06:00</span><span>09:00</span><span>12:00</span><span>15:00</span><span>18:00</span><span>21:00</span><span>23:45</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
        current_sel_h = int(st.session_state.selected_time_slot.split(":")[0])
        current_sel_m = int(st.session_state.selected_time_slot.split(":")[1])
        selected_time_str = st.session_state.selected_time_slot
        safe_sel_h = min(current_sel_h, max(0, len(df) - 1))
    
        is_now_selected = (is_viewing_today and current_sel_h == cur_real_h and current_sel_m == cur_real_m)
        frac = current_sel_m / 60.0
        next_h = min(safe_sel_h + 1, max(0, len(df) - 1))
    
        def interp_val(series):
            v1 = float(series.iloc[safe_sel_h])
            v2 = float(series.iloc[next_h])
            return v1 + (v2 - v1) * frac
    
        w_deg1 = float(wind_dir_series.iloc[safe_sel_h])
        w_deg2 = float(wind_dir_series.iloc[next_h])
        diff_deg = (w_deg2 - w_deg1 + 180) % 360 - 180
        sel_wind_deg = (w_deg1 + diff_deg * frac) % 360
    
        sel_gust = interp_val(gust_mean)
        sel_speed = interp_val(w_speed_series)
        sel_temp = interp_val(temp)
        sel_dew = interp_val(dew_point_series)
        sel_precip = interp_val(precip)
        sel_cape = interp_val(cape_series) if not cape_series.empty else 0.0
        sel_cloud = interp_val(cloud_cover)
        sel_risk = interp_val(pd.Series(probabilities))
    
        c_map1, c_map2 = st.columns([1.65, 1.35])
    
        with c_map1:
            stations = [
                                {"name": f"📍 {active_location_name.split(' (')[0]}", "lat": dist_lat, "lon": dist_lon, "type": dist_tag},
                {"name": "Erhaç (LTAT)", "lat": 38.4312, "lon": 38.0898, "type": "erhac"},
                {"name": "Tulga Meydanı", "lat": 38.3310, "lon": 38.2580, "type": "tulga"},
                {"name": "Battalgazi", "lat": 38.4215, "lon": 38.3650, "type": "battalgazi"},
                {"name": "Yeşilyurt", "lat": 38.2950, "lon": 38.2450, "type": "yesilyurt"},
                {"name": "Doğanşehir Boğazı", "lat": 38.0120, "lon": 37.8810, "type": "dogansehir"},
            ]
    
            lats, lons, hover_texts, pt_colors = [], [], [], []
            basin_data = fetch_basin_stations_hourly()
            for st_info in stations:
                lats.append(st_info["lat"])
                lons.append(st_info["lon"])

                loc_r = sel_risk
                loc_t = sel_temp
                loc_g = sel_gust

                st_key = st_info["type"]
                if st_key in basin_data and len(basin_data[st_key]["time"]) > 0:
                    b_times = basin_data[st_key]["time"]
                    b_mask = (b_times.date == st.session_state.current_date)
                    b_temps = np.array(basin_data[st_key]["temp"])[b_mask]
                    b_gusts = np.array(basin_data[st_key]["gust"])[b_mask]
                    if len(b_temps) > safe_sel_h and np.isfinite(b_temps[safe_sel_h]):
                        loc_t = float(b_temps[safe_sel_h])
                    if len(b_gusts) > safe_sel_h and np.isfinite(b_gusts[safe_sel_h]):
                        loc_g = float(b_gusts[safe_sel_h])
                        if loc_g >= 50.0:
                            loc_r = max(loc_r, 75.0)
                        elif loc_g >= 38.0:
                            loc_r = max(loc_r, 50.0)
    
                if loc_r >= 65.0:
                    pt_colors.append("#f44336")
                elif loc_r >= 35.0:
                    pt_colors.append("#ff9800")
                else:
                    pt_colors.append("#4caf50")
    
                hover_texts.append(
                    f"<b>{st_info['name']}</b> ({selected_time_str})<br>"
                    f"Risk: <b>%{loc_r:.0f}</b><br>"
                    f"Sıcaklık: {loc_t:.1f}°C<br>"
                    f"Hamle: {loc_g:.1f} km/s"
                )
    
            trace_points = go.Scattermap(
                lat=lats,
                lon=lons,
                mode="markers+text",
                marker=dict(size=14, color=pt_colors),
                text=[s["name"] for s in stations],
                textposition="top right",
                textfont=dict(color="#ffffff", size=11, family="Arial Black"),
                hovertext=hover_texts,
                hoverinfo="text",
                name="İstasyonlar",
            )
    
            fig_map = go.Figure(data=[trace_points])
            fig_map.update_layout(
               map=dict(
             style="white-bg",
             center=dict(lat=dist_lat, lon=dist_lon),
             zoom=9.4 if dist_tag != "merkez" else 8.3,
             layers=[
                        dict(
                            sourcetype="raster",
                            source=["https://a.tile.opentopomap.org/{z}/{x}/{y}.png"],
                            below="traces",
                        )
                    ],
                ),
                showlegend=False,
                height=380,
                margin=dict(l=0, r=0, t=5, b=0),
            )
            st.plotly_chart(fig_map, use_container_width=True)
    
            st.markdown(
                """
                <div style="display: flex; gap: 14px; justify-content: center; font-size: 0.80rem; margin-top: 2px; color: #94a3b8;">
                    <div style="display: flex; align-items: center; gap: 4px;"><div style="width: 10px; height: 10px; border-radius: 50%; background-color: #4caf50;"></div> Güvenli (<%35)</div>
                    <div style="display: flex; align-items: center; gap: 4px;"><div style="width: 10px; height: 10px; border-radius: 50%; background-color: #ff9800;"></div> Dikkat (%35-65)</div>
                    <div style="display: flex; align-items: center; gap: 4px;"><div style="width: 10px; height: 10px; border-radius: 50%; background-color: #f44336;"></div> Kritik Afet (>%65)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
        with c_map2:
            time_badge_text = "CANLI SAAT" if is_now_selected else "SEÇİLEN ZAMAN"
            time_badge_color = "#4caf50" if is_now_selected else "#ff9800"
    
            compass_directions = ["Kuzey", "Kuzeydoğu", "Doğu", "Güneydoğu", "Güney", "Güneybatı (Lodos)", "Batı", "Kuzeybatı"]
            comp_idx = int((sel_wind_deg + 22.5) % 360 // 45)
            cardinal_name = compass_directions[comp_idx]
    
            st.markdown(
                f"""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <h5 style="margin: 0; color: #90caf9;">Saat {selected_time_str} Durumu</h5>
                    <span style="background-color: {time_badge_color}; color: #000; font-size: 0.72rem; font-weight: 800; padding: 2px 7px; border-radius: 4px;">{time_badge_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
            st.markdown(
                f"""
                <div style="background: rgba(255, 255, 255, 0.025); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 10px 14px; margin-bottom: 10px; display: flex; align-items: center; justify-content: space-between;">
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <div style="font-size: 1.8rem; transform: rotate({sel_wind_deg:.0f}deg); display: inline-block; color: #ff9800;">⬆</div>
                        <div>
                            <div style="font-size: 0.72rem; color: #94a3b8; font-weight: 700; text-transform: uppercase;">Rüzgâr Yönü</div>
                            <div style="font-size: 0.95rem; font-weight: 700; color: #ffffff;">{cardinal_name} ({sel_wind_deg:.0f}°)</div>
                        </div>
                    </div>
                    <div style="text-align: right;">
                        <div style="font-size: 0.72rem; color: #94a3b8;">Hız / Hamle</div>
                        <div style="font-size: 0.95rem; font-weight: 700; color: #ffb74d;">{sel_speed:.1f} / {sel_gust:.1f} km/s</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    
            h_c1, h_c2 = st.columns(2)
            h_c1.metric("Sıcaklık", f"{sel_temp:.1f}°C", delta=f"Çiy: {sel_dew:.1f}°C")
            h_c2.metric("Pik Hamle", f"{sel_gust:.1f} km/s", delta=f"{sel_gust - sel_speed:+.1f} Hamle")
    
            sel_wb = interp_val(wet_bulb_s)
            sel_t850 = interp_val(t850_s)
            sel_t500 = interp_val(t500_s)
            sel_frz = interp_val(frz_level_s)
            sel_soil = interp_val(soil_t_s)
            sel_vis = interp_val(visib_s)
            sel_cin = interp_val(cin_s)
            sel_li = interp_val(li_s)
            sel_w850 = interp_val(w850_s)
            sel_blh = interp_val(blh_s)

            hazards_summary = []
            is_sel_hail = (sel_cape >= 800 and sel_cin <= 100 and sel_li <= -2.0 and sel_precip >= 0.5) or (sel_t500 <= -22.0 and sel_cape >= 600 and sel_gust >= 40.0)

            if sel_precip > 0.05:
                if is_sel_hail:
                    hazards_summary.append(f"⚡ <strong>Konvektif Dolu / Oraj:</strong> CAPE {sel_cape:.0f} J/kg, LI {sel_li:.1f}, 500 hPa {sel_t500:.1f}°C.")
                elif sel_wb <= 0.5 or (dist_elev is not None and sel_t850 <= -5.0 and sel_frz <= (dist_elev + 250)):
                    zemin_notu = f"Zemin {sel_soil:.1f}°C (Örtü tutar)" if sel_soil <= 0.5 else f"Zemin {sel_soil:.1f}°C (İlk aşamada ıslak)"
                    hazards_summary.append(f"❄️ <strong>Kar Yağışı ({sel_precip:.1f} mm/sa):</strong> Yaş termometre {sel_wb:.1f}°C, 850 hPa {sel_t850:.1f}°C • {zemin_notu}.")
                elif sel_wb <= 1.8 and sel_t850 <= -3.0:
                    hazards_summary.append(f"🌨️ <strong>Karla Karışık Yağmur ({sel_precip:.1f} mm/sa):</strong> Donma seviyesi {int(sel_frz)} m.")
                else:
                    hazards_summary.append(f"💧 <strong>Sıvı Yağış:</strong> {sel_precip:.1f} mm/sa (Donma seviyesi {int(sel_frz)} m).")
            else:
                if sel_vis <= 1000.0 or ((sel_temp - sel_dew) <= 1.2 and sel_gust <= 10.0):
                    hazards_summary.append(f"🌫️ <strong>Yoğun Sis / Görüş Kısıtı:</strong> Görüş ~{int(sel_vis)} m, çiy noktası açığı {sel_temp - sel_dew:.1f}°C.")
                else:
                    hazards_summary.append(f"☀️ <strong>Yağış Yok:</strong> Zemin kuru (Toprak: {sel_soil:.1f}°C, Görüş: >{min(10, int(sel_vis/1000))} km).")

            if sel_gust >= 50.0 or (sel_w850 >= 55.0 and sel_blh >= 1200.0):
                hazards_summary.append(f"🚨 <strong>Kuvvetli Rüzgâr / Türbülans:</strong> Yer hamlesi {sel_gust:.1f} km/s (850 hPa rüzgârı: {sel_w850:.0f} km/s).")

            is_sel_night = (current_sel_h >= 21) or (current_sel_h <= 7)
            if is_sel_night and (sel_temp <= 1.5 or sel_soil <= 0.0) and sel_cloud <= 35:
                hazards_summary.append(f"❄️ <strong>Zirai Don / Kırağı Riski:</strong> Hava {sel_temp:.1f}°C, Zemin {sel_soil:.1f}°C, Bulut %{sel_cloud:.0f}.")

            st.markdown(
                f"""
                <div class="benchmark-box" style="margin-top: 8px; padding: 12px; font-size: 0.84rem; line-height: 1.5; color: #e2e8f0;">
                    • {'<br>• '.join(hazards_summary)}
                </div>
                """,
                unsafe_allow_html=True,
            )
    
        st.write("")
        if dist_tag == "merkez":
            st.markdown("##### 🏢 Havza İstasyonları Değerlendirmesi")
            basin_cards = fetch_basin_stations_hourly()

            def _station_day_stats(key_s, fallback_g, fallback_t):
                if key_s in basin_cards and len(basin_cards[key_s]["time"]) > 0:
                    bt = basin_cards[key_s]["time"]
                    bm = (bt.date == st.session_state.current_date)
                    bg = np.array(basin_cards[key_s]["gust"])[bm]
                    btemp = np.array(basin_cards[key_s]["temp"])[bm]
                    g_val = float(np.nanmax(bg)) if len(bg) > 0 and np.any(np.isfinite(bg)) else fallback_g
                    t_val = float(np.nanmin(btemp)) if len(btemp) > 0 and np.any(np.isfinite(btemp)) else fallback_t
                    return g_val, t_val
                return fallback_g, fallback_t

            erh_g, erh_t = _station_day_stats("erhac", peak_gust, night_min_temp)
            tulga_g, tulga_t = _station_day_stats("tulga", peak_gust, night_min_temp)
            bat_g, bat_t = _station_day_stats("battalgazi", peak_gust, night_min_temp)
            yes_g, yes_t = _station_day_stats("yesilyurt", peak_gust, night_min_temp)
            dog_g, dog_t = _station_day_stats("dogansehir", peak_gust, night_min_temp)

            erh_color = "#f44336" if erh_t <= 0.0 else ("#ff9800" if erh_g >= 50 else "#4caf50")
            tulga_color = "#f44336" if tulga_g >= 45 else ("#ff9800" if tulga_g >= 38 else "#4caf50")
            bat_color = "#f44336" if bat_t <= 0.0 else "#4caf50"
            yes_color = "#ff9800" if yes_g >= 45 else "#4caf50"
            dog_color = "#f44336" if dog_g >= 50 else ("#ff9800" if dog_g >= 38 else "#4caf50")

            r1, r2, r3, r4, r5 = st.columns(5)
            with r1:
                st.markdown(f'<div class="region-card"><strong style="color:#90caf9;">🛫 Erhaç (LTAT)</strong><div style="font-size:0.75rem; color:#78909c;">Rakım: 862m</div><div style="font-size:0.85rem; margin-top:4px;">Pik: {erh_g:.1f} km/s<br>Min: {erh_t:.1f}°C</div><div style="font-size:0.75rem; font-weight:700; color:{erh_color}; margin-top:3px;">Ana Meydan</div></div>', unsafe_allow_html=True)
            with r2:
                st.markdown(f'<div class="region-card"><strong style="color:#80d8ff;">🚁 Tulga Üssü</strong><div style="font-size:0.75rem; color:#78909c;">Rakım: 975m</div><div style="font-size:0.85rem; margin-top:4px;">Pik: {tulga_g:.1f} km/s<br>Min: {tulga_t:.1f}°C</div><div style="font-size:0.75rem; font-weight:700; color:{tulga_color}; margin-top:3px;">Kara Havacılık</div></div>', unsafe_allow_html=True)
            with r3:
                st.markdown(f'<div class="region-card"><strong style="color:#ffb74d;">🍑 Battalgazi</strong><div style="font-size:0.75rem; color:#78909c;">Rakım: 885m</div><div style="font-size:0.85rem; margin-top:4px;">Pik: {bat_g:.1f} km/s<br>Min: {bat_t:.1f}°C</div><div style="font-size:0.75rem; font-weight:700; color:{bat_color}; margin-top:3px;">Ova Tabanı</div></div>', unsafe_allow_html=True)
            with r4:
                st.markdown(f'<div class="region-card"><strong style="color:#a5d6a7;">🏔️ Yeşilyurt</strong><div style="font-size:0.75rem; color:#78909c;">Rakım: 1.015m</div><div style="font-size:0.85rem; margin-top:4px;">Pik: {yes_g:.1f} km/s<br>Min: {yes_t:.1f}°C</div><div style="font-size:0.75rem; font-weight:700; color:{yes_color}; margin-top:3px;">Beydağı Eteği</div></div>', unsafe_allow_html=True)
            with r5:
                st.markdown(f'<div class="region-card"><strong style="color:#ef9a9a;">🌪️ Doğanşehir</strong><div style="font-size:0.75rem; color:#78909c;">Rakım: 1.245m</div><div style="font-size:0.85rem; margin-top:4px;">Pik: {dog_g:.1f} km/s<br>Min: {dog_t:.1f}°C</div><div style="font-size:0.75rem; font-weight:700; color:{dog_color}; margin-top:3px;">Boğaz Geçidi</div></div>', unsafe_allow_html=True)
    
    # ------------------------------------------------------------------------------
    # SEKME 3: YAPAY ZEKÂ (XAI) & NWP MODEL KIYASLAMASI
    # ------------------------------------------------------------------------------
    with tab_ai_nwp:
        st.markdown("##### 🧠 Açıklanabilir Yapay Zekâ (XAI): Model Kararını Gerekçelendirme")
        st.caption(f"Saat {selected_time_str} itibarıyla yapay zekânın kararını şekillendiren fiziksel unsurlar:")
    
        cur_xai_vec = X_norm[safe_sel_h]
        feature_contributions = cur_xai_vec * weights
    
        raw_p_diff = float(pressure_diff.iloc[safe_sel_h])
        raw_blk_pct = float(mountain_blockage.iloc[safe_sel_h]) * 100.0
        raw_gf = float(gust_factor.iloc[safe_sel_h])

        feature_info = [
            {
                "name": f"Rüzgâr Taban Hızı ({sel_speed:.1f} km/s)",
                "val": float(feature_contributions[0]),
                "pos_desc": "Taban rüzgârı havza ortalamasının üzerinde; dinamik rüzgâr baskısı artıyor.",
                "neg_desc": "Taban rüzgârı sakin; sürekli bir rüzgâr akışı bulunmuyor.",
            },
            {
                "name": f"3 Saatlik Basınç Eğilimi ({raw_p_diff:+.1f} hPa)",
                "val": float(feature_contributions[1]),
                "pos_desc": "Basınç değişimi kuzeyli soğuk cephe/yüksek basınç geçişini işaret ediyor.",
                "neg_desc": "Basınç değişimi modelde afet riskini artırıcı yönde değil.",
            },
            {
                "name": f"Beydağları Orografik Etkisi (%{raw_blk_pct:.0f})",
                "val": float(feature_contributions[2]),
                "pos_desc": "Güneyli/Lodos akışı dağ hattında cephe yağışı ve orografik kaldırma üretiyor.",
                "neg_desc": "Rüzgâr yönü orografik cephe tetiklemesi üretmiyor.",
            },
            {
                "name": f"Hamle / Taban Oranı ({raw_gf:.2f}x)",
                "val": float(feature_contributions[3]),
                "pos_desc": "Rüzgâr profili türbülanslı veya durgun ayaz rejimine kayıyor.",
                "neg_desc": "Rüzgâr esiş rejimi dengeli; ek afet baskısı oluşturmuyor.",
            },
            {
                "name": "Kar & Donma Fazı",
                "val": float(feature_contributions[4]),
                "pos_desc": "Yağış kar fazında veya yaş termometre donma eşiğinin altında.",
                "neg_desc": "Kar fazı aktif değil.",
            },
            {
                "name": "Konvektif Dolu / Sağanak Potansiyeli",
                "val": float(feature_contributions[5]),
                "pos_desc": "Yüksek kararsızlık ve kuvvetli sağanak koşulları aktif.",
                "neg_desc": "Konvektif dolu veya şiddetli oraj baskısı yok.",
            },
        ]
        if len(feature_contributions) > 6:
            feature_info.append({
                "name": f"Zirai Don & Radyasyon Ayazı ({sel_temp:.1f}°C, Bulut %{sel_cloud:.0f})",
                "val": float(feature_contributions[6]),
                "pos_desc": "Açık gökyüzü, düşük rüzgâr ve 1.5°C altı sıcaklık nedeniyle güçlü radyasyonel don baskısı aktif.",
                "neg_desc": "Radyasyonel zirai don koşulu aktif değil.",
            })
        if len(feature_contributions) > 7:
            raw_dew_dep = float(dew_depression[safe_sel_h])
            feature_info.append({
                "name": f"Çiy Noktası Açığı ({raw_dew_dep:.1f}°C)",
                "val": float(feature_contributions[7]),
                "pos_desc": "Hava doygunluğa yakın; nem birikimi yağış, sis veya kırağı oluşumunu destekliyor.",
                "neg_desc": "Alt atmosfer katmanı kuru; virga/buharlaşma etkisi yağış ve sis riskini sönümlüyor.",
            })
    
        shields = sorted([f for f in feature_info if f["val"] < 0], key=lambda x: x["val"])
        dangers = sorted([f for f in feature_info if f["val"] >= 0], key=lambda x: x["val"], reverse=True)
    
        net_score = sum(f["val"] for f in feature_info)
        if net_score < -0.20:
            verdict_text = "🟢 **GENEL TEŞHİS: GÜVENLİ VE SAKİN.** Malatya'nın doğal coğrafi kalkanları ve düşük rüzgâr tabanı, olası afet baskılarını tamamen etkisiz hale getiriyor."
            verdict_border = "#4caf50"
        elif net_score > 0.20:
            verdict_text = "🔴 **GENEL TEŞHİS: AFET ALARMI.** Atmosferdeki tehlike faktörleri dağ kalkanlarını aşmış durumda; tedbir protokolleri uygulanmalıdır."
            verdict_border = "#f44336"
        else:
            verdict_text = "🟡 **GENEL TEŞHİS: DENGELİ / DİKKAT.** Tehdit ve sönümleme unsurları birbirine yakın seyrediyor; ani lokal değişimler takip edilmelidir."
            verdict_border = "#ff9800"
    
        st.markdown(
            f'<div class="alert-strip" style="border-left: 4px solid {verdict_border};">{verdict_text}</div>',
            unsafe_allow_html=True,
        )
    
        xai_col1, xai_col2 = st.columns(2)
        with xai_col1:
            shield_items_html = ""
            for s in shields:
                shield_items_html += f"""
                <div style="margin-bottom: 8px; padding-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.06);">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px;">
                        <strong style="color: #69f0ae; font-size: 0.85rem;">🛡️ {s['name']}</strong>
                        <span style="background: rgba(0, 230, 118, 0.15); color: #00e676; font-size: 0.75rem; font-weight: 700; padding: 1px 6px; border-radius: 4px;">{s['val']:.2f} Etki</span>
                    </div>
                    <div style="font-size: 0.80rem; color: #94a3b8; line-height: 1.35;">{s['neg_desc']}</div>
                </div>
                """
            if not shield_items_html:
                shield_items_html = "<div style='font-size: 0.80rem; color: #78909c;'>Şu anda belirgin bir sönümleme kalkanı devrede değil.</div>"
    
            st.markdown(
                f"""
                <div class="directive-card" style="border-left: 4px solid #00e676;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <strong style="color: #00e676; font-size: 0.95rem;">🟢 Güvenlik Kalkanları (Riski Düşürenler)</strong>
                        <span style="font-size: 0.75rem; color: #78909c;">{len(shields)} Unsur</span>
                    </div>
                    {shield_items_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
    
        with xai_col2:
            danger_items_html = ""
            for d in dangers:
                danger_items_html += f"""
                <div style="margin-bottom: 8px; padding-bottom: 8px; border-bottom: 1px solid rgba(255,255,255,0.06);">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px;">
                        <strong style="color: #ff5252; font-size: 0.85rem;">⚠️ {d['name']}</strong>
                        <span style="background: rgba(244, 67, 54, 0.15); color: #ff5252; font-size: 0.75rem; font-weight: 700; padding: 1px 6px; border-radius: 4px;">+{d['val']:.2f} Baskı</span>
                    </div>
                    <div style="font-size: 0.80rem; color: #94a3b8; line-height: 1.35;">{d['pos_desc']}</div>
                </div>
                """
            if not danger_items_html:
                danger_items_html = "<div style='font-size: 0.80rem; color: #78909c;'>Aktif bir afet veya tehlike baskısı saptanmadı.</div>"
    
            st.markdown(
                f"""
                <div class="directive-card" style="border-left: 4px solid #ff1744;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <strong style="color: #ff5252; font-size: 0.95rem;">🔴 Afet Baskıları (Riski Artıranlar)</strong>
                        <span style="font-size: 0.75rem; color: #78909c;">{len(dangers)} Unsur</span>
                    </div>
                    {danger_items_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
    
        st.write("")
        st.markdown("##### 🌐 Küresel Sayısal Hava Tahmin Modelleri (NWP Verileri)")
    
        total_precip = float(precip.sum())
        dom_type = "☀️ Yağış Yok" if total_precip <= 0.05 else ("⚡ Dolu" if hail_potential.sum() > 0 else ("❄️ Kar" if is_snow_phase.sum() > 0 else "💧 Yağmur"))
        avg_cloud = float(cloud_cover.mean())
        cloud_desc_summary = f"%{avg_cloud:.0f} Açık" if avg_cloud <= 25 else (f"%{avg_cloud:.0f} Parçalı" if avg_cloud <= 65 else f"%{avg_cloud:.0f} Kapalı")
        max_cape = float(cape_series.max())
    
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Toplam Yağış", f"{total_precip:.1f} mm")
        s2.metric("Baskın Tür", dom_type)
        s3.metric("Bulutluluk", cloud_desc_summary)
        s4.metric("Termodinamik CAPE", f"{max_cape:.0f} J/kg")
        s5.metric("Basınç Eğilimi", f"{pressure_diff.iloc[peak_idx]:+.1f} hPa")
    
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.caption(f"📊 Rüzgâr Hamlesi Kıyası ({date_display})")
            fig_wind = go.Figure()
            fig_wind.add_trace(go.Scatter(x=[str(x) for x in df["time"].dt.strftime("%H:00")], y=[float(val) for val in ecmwf.values], name="ECMWF", line=dict(color="#38bdf8", width=2.5)))
            fig_wind.add_trace(go.Scatter(x=[str(x) for x in df["time"].dt.strftime("%H:00")], y=[float(val) for val in gfs.values], name="GFS", line=dict(color="#f87171", width=2.5)))
            fig_wind.add_trace(go.Scatter(x=[str(x) for x in df["time"].dt.strftime("%H:00")], y=[float(val) for val in icon_gusts.values], name="ICON", line=dict(color="#4ade80", width=2.5)))
            fig_wind.add_hline(y=50, line_dash="dash", line_color="#fb923c", annotation_text="Fırtına Eşiği (50 km/s)")
            fig_wind.update_layout(
                xaxis_title="Saat",
                yaxis_title="Hamle (km/s)",
                hovermode="x unified",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.02)",
                height=300,
                margin=dict(l=10, r=10, t=25, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_wind, use_container_width=True)
    
        with g_col2:
            st.caption("🌧️ Sıcaklık, Çiy Noktası ve Yağış Miktarı")
            fig_weather = go.Figure()
            fig_weather.add_trace(go.Scatter(x=[str(x) for x in df["time"].dt.strftime("%H:00")], y=[float(val) for val in temp.values], name="Sıcaklık (°C)", line=dict(color="#fb923c", width=2.5)))
            fig_weather.add_trace(go.Scatter(x=[str(x) for x in df["time"].dt.strftime("%H:00")], y=[float(val) for val in dew_point_series.values], name="Çiy Noktası (°C)", line=dict(color="#4ade80", width=1.8, dash="dot")))
            fig_weather.add_trace(go.Bar(x=[str(x) for x in df["time"].dt.strftime("%H:00")], y=[float(val) for val in precip.values], name="Yağış (mm)", marker_color=precip_colors, text=df["precip_type"].tolist(), yaxis="y2"))
            fig_weather.add_hline(y=0, line_dash="dot", line_color="#60a5fa", annotation_text="0°C")
            fig_weather.update_layout(
                xaxis_title="Saat",
                yaxis=dict(title="Sıcaklık (°C)"),
                yaxis2=dict(title="Yağış (mm)", overlaying="y", side="right", range=[0, 15]),
                hovermode="x unified",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.02)",
                height=300,
                margin=dict(l=10, r=10, t=25, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_weather, use_container_width=True)
    
        with st.expander("📋 Saatlik Detaylı Meteorolojik Parametreler"):
            display_df = pd.DataFrame({
                "Saat": df["time"].dt.strftime("%H:00"),
                "ECMWF": ecmwf.round(1),
                "GFS": gfs.round(1),
                "ICON": icon_gusts.round(1),
                "Ortalama": gust_mean.round(1),
                "Sıcaklık": temp.round(1),
                "Çiy Noktası": dew_point_series.round(1),
                "CAPE": cape_series.round(0).astype(int),
                "Yağış (mm)": precip.round(1),
                "Hadise": df["precip_type"],
                "ML Riski (%)": probabilities.round(1),
            })
            st.dataframe(display_df, use_container_width=True)

        with st.expander("🗄️ SQLite Otomatik Doğrulama Veri Tabanı (Audit Log)"):
            logs_data = get_all_logs()
            if not logs_data.empty:
                st.dataframe(logs_data, use_container_width=True)
                st.download_button("📥 Logları İndir (CSV)", data=logs_data.to_csv(index=False).encode("utf-8"), file_name="metacast_logs.csv", mime="text/csv")
            else:
                st.caption("Henüz kayıt bulunmuyor.")

        with st.expander("🗳️ Kullanıcı Geri Bildirimleri (Gerçek Gözlem Arşivi)"):
            fb_records = []
            seen_fb_keys = set()
            fb_jsonl_path = "data/user_feedback.jsonl"

            def _ingest_jsonl_lines(raw_text: str):
                for raw_ln in raw_text.splitlines():
                    ln = raw_ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict):
                            dedup_k = (obj.get("submitted_at"), obj.get("location_key"), obj.get("reported_event"))
                            if dedup_k not in seen_fb_keys:
                                seen_fb_keys.add(dedup_k)
                                fb_records.append(obj)
                    except Exception:
                        continue

            if os.path.exists(fb_jsonl_path):
                try:
                    with open(fb_jsonl_path, "r", encoding="utf-8") as f_fb:
                        _ingest_jsonl_lines(f_fb.read())
                except Exception:
                    pass

            try:
                import base64 as _b64_view

                try:
                    _gh_tok = st.secrets.get("GITHUB_TOKEN", None)
                except Exception:
                    _gh_tok = None
                _gh_headers = {"Accept": "application/vnd.github+json"}
                if _gh_tok:
                    _gh_headers["Authorization"] = f"Bearer {_gh_tok}"
                _gh_resp = requests.get(
                    "https://api.github.com/repos/ozirmakahmet/metacast-malatya/contents/data/user_feedback.jsonl",
                    headers=_gh_headers,
                    timeout=6,
                )
                if _gh_resp.status_code == 200:
                    _gh_content = _b64_view.b64decode(_gh_resp.json().get("content", "")).decode("utf-8")
                    _ingest_jsonl_lines(_gh_content)
            except Exception:
                pass

            if fb_records:
                feedback_df = pd.DataFrame(fb_records[::-1])
            else:
                try:
                    fb_conn_view = sqlite3.connect("data/metacast_logs.db")
                    feedback_df = pd.read_sql_query(
                        "SELECT * FROM user_feedback_events ORDER BY id DESC LIMIT 200",
                        fb_conn_view,
                    )
                    fb_conn_view.close()
                except Exception:
                    feedback_df = pd.DataFrame()

            if not feedback_df.empty:
                st.dataframe(feedback_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "📥 Geri Bildirimleri İndir (CSV)",
                    data=feedback_df.to_csv(index=False).encode("utf-8"),
                    file_name="user_feedback_events.csv",
                    mime="text/csv",
                )
            else:
                st.caption("Henüz kullanıcı geri bildirimi bulunmuyor.")
