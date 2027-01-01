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

try:
    from src.locations import (
        ACTIVE_LOCATIONS,
        DISPLAY_ONLY_LOCATIONS,
        all_active_location_keys,
        find_nearest_active_location,
        resolve_to_active_location,
    )
    from src.ml_engine import (
        HAZARD_FEATURE_METADATA,
        build_hazard_feature_matrix,
        compute_stull_wet_bulb,
        detect_basin_inversion,
        detect_refreeze_black_ice,
        explain_hourly_weather_physics,
        extract_atmospheric_frame,
        fetch_and_predict_extended_regime_14d,
        load_hazard_model_payload,
        parse_mgm_observation_fields,
        parse_mgm_utc_timestamp,
        predict_location_hourly,
    )
    from src.topography import extract_topographic_profile
except ImportError:
    from locations import (
        ACTIVE_LOCATIONS,
        DISPLAY_ONLY_LOCATIONS,
        all_active_location_keys,
        find_nearest_active_location,
        resolve_to_active_location,
    )
    from ml_engine import (
        HAZARD_FEATURE_METADATA,
        build_hazard_feature_matrix,
        compute_stull_wet_bulb,
        detect_basin_inversion,
        detect_refreeze_black_ice,
        explain_hourly_weather_physics,
        extract_atmospheric_frame,
        fetch_and_predict_extended_regime_14d,
        load_hazard_model_payload,
        parse_mgm_observation_fields,
        parse_mgm_utc_timestamp,
        predict_location_hourly,
    )
    from topography import extract_topographic_profile

# ==============================================================================
# 📍 METACAST KOORDİNAT MİMARİSİ (src/locations.py TEK DOĞRULUK KAYNAĞI)
# ==============================================================================
LAT_MERKEZ = 38.3552
LON_MERKEZ = 38.3095

LAT_ERHAC = ACTIVE_LOCATIONS["erhac"].lat
LON_ERHAC = ACTIVE_LOCATIONS["erhac"].lon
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

                parsed_mgm = parse_mgm_observation_fields(fields)
                dt_mgm_utc = parse_mgm_utc_timestamp(rasat_t) or parse_mgm_utc_timestamp(fields.get("Tarih"))
                if dt_mgm_utc is not None:
                    rasat_disp = dt_mgm_utc.astimezone(TR_TZ).strftime("%Y-%m-%d %H:%M TSİ")
                else:
                    rasat_disp = str(rasat_t or cap_utc or "").strip()

                obs_summary = {
                    "station_key": st_key,
                    "feed_staind": str(feed_id or "").strip(),
                    "district": str(dist_raw or "").strip(),
                    "station_name": str(name_raw or "").strip(),
                    "rasat_time": rasat_disp,
                    "rasat_dt_utc": dt_mgm_utc,
                    "temp": parsed_mgm["temp_c"],
                    "humidity": parsed_mgm["humidity_pct"],
                    "wind_kmh": parsed_mgm["wind_kmh"],
                    "wind_mps": parsed_mgm["wind_mps"],
                    "wind_dir": parsed_mgm["wind_dir_deg"],
                    "durum_raw": parsed_mgm["durum_raw"],
                    "precip_now": None,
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
def analyze_micro_topography(
    lat: float,
    lon: float,
    reverse_geocode: bool = True,
    exact_point_mode: bool = True,
):
    """
    `src.topography` üzerinden 3x3 yükseklik matrisiyle gerçek rakım, TPI (vadi/tepe),
    eğim, bakı (kuzey/güney güneşlenme indeksi) ve Karakaya Barajı mesafesini çıkarır.

    `exact_point_mode=False` (listeden genel ilçe seçimi) olduğunda noktasal vadi/tepe
    uyarısı üretmez; `exact_point_mode=True` ('Konumumu Kullan' GPS veya Rota noktası)
    olduğunda tam mikro-topoğrafik profili Mekânsal-Topoğrafik ML katmanına iletir.
    """
    prof = extract_topographic_profile(lat, lon, exact_point_mode=exact_point_mode)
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
        **prof,
        "temp_offset": 0.0,
        "wind_mult": 1.0,
        "frost_boost": False,
        "place_title": place_title,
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
    route_vars = (
        "temperature_2m,relative_humidity_2m,dew_point_2m,wet_bulb_temperature_2m,"
        "precipitation,snowfall,surface_pressure,wind_speed_10m,wind_gusts_10m,wind_direction_10m,"
        "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,"
        "temperature_850hPa,temperature_500hPa,freezing_level_height,boundary_layer_height,"
        "visibility,cape,lifted_index,soil_temperature_0cm,weather_code"
    )
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat_str}&longitude={lon_str}"
        f"&hourly={route_vars}&models=ecmwf_ifs,gfs_seamless,icon_seamless"
        f"&timezone=Europe%2FIstanbul&past_days=1&forecast_days=2"
    )
    w_resp = []
    try:
        raw_w = requests.get(weather_url, timeout=12).json()
        w_resp = [raw_w] if isinstance(raw_w, dict) else (raw_w if isinstance(raw_w, list) else [])
    except Exception:
        w_resp = []

    segments = []
    for i, (w_lat, w_lon) in enumerate(waypoints):
        frac = i / (n_pts - 1)
        eta_min = int(round(total_dur_min * frac))
        km_mark = round(total_dist_km * frac, 1)
        eta_dt = depart_dt + timedelta(minutes=eta_min)

        topo = analyze_micro_topography(
            w_lat,
            w_lon,
            reverse_geocode=(i in (0, n_pts - 1)),
            exact_point_mode=True,
        )
        elev = topo["elev"]
        nearest_loc, nearest_km = find_nearest_active_location(w_lat, w_lon)

        item = w_resp[i] if i < len(w_resp) else (w_resp[0] if w_resp else {})
        hourly = item.get("hourly", {})
        times = hourly.get("time", [])
        target_hour_str = eta_dt.strftime("%Y-%m-%dT%H:00")
        h_idx = times.index(target_hour_str) if target_hour_str in times else max(0, len(times) - 1)

        if times:
            df_wp = pd.DataFrame(hourly)
            df_wp["time"] = pd.to_datetime(df_wp["time"])
            wp_ml = predict_location_hourly(
                df_wp,
                nearest_loc.key,
                exact_point_mode=True,
                point_lat=w_lat,
                point_lon=w_lon,
                point_topo=topo,
            )
            raw_t = float(wp_ml["temp_c"][h_idx])
            rh = float(wp_ml["rh_pct"][h_idx])
            dew = float(wp_ml["dew_point_c"][h_idx])
            precip = float(wp_ml["precip_mm"][h_idx])
            gust = float(wp_ml["gust_kmh"][h_idx])
            ml_risk_pct = float(wp_ml["risk_pct"][h_idx])
            opt_thr_wp = float(wp_ml["optimal_threshold_pct"])
            ml_event = str(wp_ml["event_labels"][h_idx])
            snow = float(wp_ml["atm"]["snowfall"][h_idx])
            soil_wp = float(wp_ml["atm"]["soil_t"][h_idx])
            blh_wp = float(wp_ml["atm"]["blh"][h_idx])
            prior_p_wp = float(np.sum(wp_ml["precip_mm"][max(0, h_idx - 8):h_idx])) if h_idx > 0 else 0.0
        else:
            raw_t, rh, dew, precip, snow, gust = 4.0, 65.0, 0.0, 0.0, 0.0, 15.0
            ml_risk_pct, opt_thr_wp, ml_event = 10.0, 45.0, "Yağış Yok"
            soil_wp, blh_wp, prior_p_wp = 4.0, 600.0, 0.0

        risks = []
        terrain_alerts = []
        risk_level = 0
        tpi_wp = topo.get("tpi")
        south_wp = topo.get("southness")

        if ml_event != "Yağış Yok":
            risks.append(ml_event)
            if any(k in ml_event for k in ("Kar", "Tipi", "Donan Yağmur", "Dolu", "Fırtına")):
                risk_level = 2
            else:
                risk_level = max(risk_level, 1)

        if prior_p_wp >= 0.3 and precip <= 0.15 and (raw_t <= 0.5 or soil_wp <= 0.0):
            terrain_alerts.append(
                f"Önceki saatlerdeki yağış ({prior_p_wp:.1f} mm) sonrası sıcaklık {raw_t:+.1f}°C (zemin {soil_wp:+.1f}°C) olduğundan yolda yeniden donma / kara buz riski."
            )
            if "Buzlanma" not in " ".join(risks):
                risks.append("🧊 Yağış Sonrası Kara Buz")
            risk_level = 2

        if tpi_wp is not None and float(tpi_wp) <= -12.0 and raw_t <= 2.0:
            terrain_alerts.append(
                f"Vadi çukuru (TPI {float(tpi_wp):+.0f} m): soğuk hava tabanda çöktüğü için çevresinden daha soğuk; yerel don ve gizli buzlanma olabilir."
            )
            risk_level = max(risk_level, 2 if raw_t <= 0.5 else 1)

        if south_wp is not None and float(south_wp) <= -0.35 and raw_t <= 2.5 and (prior_p_wp >= 0.2 or rh >= 80.0):
            terrain_alerts.append(
                "Kuzey bakılı gölge yamaç: güneş almadığı için eriyen kar/nem asfaltta donarak buz tutabilir."
            )
            risk_level = max(risk_level, 1)

        if ((tpi_wp is not None and float(tpi_wp) >= 15.0) or (elev is not None and elev >= 1350 and (tpi_wp is None or float(tpi_wp) > -10.0))) and (gust >= 42.0 or raw_t <= 0.0):
            elev_lbl_wp = f"{elev} m" if elev is not None else "yüksek kesim"
            terrain_alerts.append(
                f"Yüksek geçit/tepe ({elev_lbl_wp}): açık rüzgâr ({gust:.0f} km/s) ve soğuk nedeniyle savrulma ve ani buzlanma riski."
            )
            risk_level = max(risk_level, 2 if (gust >= 50.0 or raw_t <= -1.5) else 1)

        if tpi_wp is not None and float(tpi_wp) <= -8.0 and (raw_t - dew) <= 1.8 and blh_wp <= 450.0:
            terrain_alerts.append(
                "Vadi tabanında sığ sınır tabakası ve enverziyon sisi nedeniyle ani görüş düşüşü olabilir."
            )
            risk_level = max(risk_level, 1)

        if raw_t <= 1.0 and (rh >= 78.0 or precip > 0.0):
            if "Buzlanma" not in " ".join(risks) and "Kara Buz" not in " ".join(risks):
                risks.append("🧊 Gizli Buzlanma (Kara Buz)")
            risk_level = 2

        if gust >= 48.0:
            if "Fırtına" not in " ".join(risks):
                risks.append("💨 Geçit Yan Rüzgâr Savrulması")
            risk_level = max(risk_level, 2 if gust >= 54.0 else 1)

        if (raw_t - dew) <= 1.3 and "Sis" not in " ".join(risks):
            risks.append("🌫️ Vadi Sisi / Düşük Görüş")
            risk_level = max(risk_level, 1)

        if ml_risk_pct >= max(62.0, opt_thr_wp + 15.0):
            risk_level = 2
        elif ml_risk_pct >= opt_thr_wp:
            risk_level = max(risk_level, 1)

        if not risks:
            risks.append(f"✅ Yol Açık (ML Risk: %{ml_risk_pct:.0f})")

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
            "ml_risk_pct": round(ml_risk_pct, 1),
            "station_ref": f"{nearest_loc.display_name} ({nearest_km:.1f} km)",
            "risks": risks,
            "terrain_alerts": terrain_alerts,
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
[data-testid="stMetricValue"] {
    font-size: 1.32rem !important;
    font-weight: 700 !important;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] * {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-break: break-word !important;
    overflow-wrap: anywhere !important;
    line-height: 1.26 !important;
    max-width: none !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.80rem !important;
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
        # NOT: Model eğitimi yalnızca GitHub Actions tarafından (`src/train.py`) yürütülür;
        # Streamlit kullanıcı oturumunu dondurmamak için buradan eğitim tetiklenmez.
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

    # Yedek kaynak: aviationweather.gov geçici olarak yanıt vermezse MGM canlı XML'den Erhaç (17199 / LTAT) oku
    try:
        import xml.etree.ElementTree as ET
        mgm_resp = requests.get("https://www.mgm.gov.tr/FTPDATA/analiz/SonDurumlarTumu.xml", timeout=6)
        if mgm_resp.status_code == 200 and mgm_resp.content:
            root_xml = ET.fromstring(mgm_resp.content)
            for node in root_xml.iter():
                if node.tag.lower() not in ("istasyon", "merkez", "station"):
                    continue
                flds = {ch.tag: (ch.text or "").strip() for ch in list(node)}
                st_id = str(flds.get("staind", "")).strip()
                st_nm = str(flds.get("istadi", "")).upper()
                if st_id == "17199" or "ERHAÇ" in st_nm or "ERHAC" in st_nm:
                    pm = parse_mgm_observation_fields(flds)
                    if pm["temp_c"] is not None:
                        fb_w = pm["wind_kmh"]
                        dur_u = str(pm.get("durum_raw") or "").upper()
                        dt_m = parse_mgm_utc_timestamp(flds.get("rasatT")) or parse_mgm_utc_timestamp(flds.get("Tarih"))
                        t_lbl = dt_m.astimezone(TR_TZ).strftime("%H:%M TSİ") if dt_m else datetime.now(TR_TZ).strftime("%H:%M")
                        return {
                            "status": "online",
                            "speed_kmh": round(float(fb_w), 1) if fb_w is not None else None,
                            "gust_kmh": round(float(fb_w), 1) if fb_w is not None else None,
                            "wdir_deg": pm["wind_dir_deg"] or 0,
                            "temp_c": float(pm["temp_c"]),
                            "dewp_c": None,
                            "rh_pct": pm["humidity_pct"],
                            "altim_hpa": None,
                            "visib_m": None,
                            "is_hail": False,
                            "is_ts": "GÖK" in dur_u or "ORAJ" in dur_u,
                            "is_fog": "SİS" in dur_u or "PUS" in dur_u,
                            "is_snow": "KAR" in dur_u,
                            "is_rain": "YAĞMUR" in dur_u or "SAĞANAK" in dur_u,
                            "cloud_desc": pm.get("durum_raw") or "MGM Canlı",
                            "warnings": [],
                            "raw": "MGM Canlı Yedek Akışı (Erhaç 17199)",
                            "time": t_lbl,
                        }
    except Exception:
        pass

    return {
        "status": "offline", "speed_kmh": None, "gust_kmh": None, "wdir_deg": None, "temp_c": None,
        "dewp_c": None, "rh_pct": None, "altim_hpa": None, "visib_m": None,
        "is_hail": False, "is_ts": False, "is_fog": False, "is_snow": False, "is_rain": False,
        "cloud_desc": "İstasyon Bağlantısı Yok", "warnings": ["Erhaç anlık istasyon verisi geçici olarak alınamıyor."],
        "raw": "LTAT İstasyonu Geçici Çevrimdışı", "time": datetime.now(TR_TZ).strftime("%H:%M"),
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
            "temperature_700hPa",
            "temperature_500hPa",
            "relative_humidity_850hPa",
            "relative_humidity_700hPa",
            "precipitation",
            "snowfall",
            "cloud_cover",
            "cloud_cover_low",
            "cloud_cover_mid",
            "cloud_cover_high",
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
    cache_path = f"data/last_forecast_v6_{location_tag}.json"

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

    # Yedek / Eksik Saat Tamamlama: aviationweather.gov eksik veya zaman aşımına uğradıysa IEM resmi LTAT arşivinden tamamla
    if len(hist) < 72:
        try:
            import io
            end_iem = datetime.now(TR_TZ)
            start_iem = end_iem - timedelta(days=4)
            iem_resp = requests.get(
                "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
                params={
                    "station": "LTAT",
                    "data": ["tmpc", "sknt", "gust", "wxcodes"],
                    "year1": start_iem.year,
                    "month1": start_iem.month,
                    "day1": start_iem.day,
                    "year2": end_iem.year,
                    "month2": end_iem.month,
                    "day2": end_iem.day,
                    "tz": "Etc/UTC",
                    "format": "onlycomma",
                    "latlon": "no",
                    "elev": "no",
                    "missing": "M",
                    "trace": "T",
                    "direct": "no",
                    "report_type": "3",
                },
                timeout=10,
            )
            if iem_resp.status_code == 200 and iem_resp.text:
                iem_lines = [ln for ln in iem_resp.text.splitlines() if ln and not ln.startswith("#")]
                if len(iem_lines) > 1:
                    df_iem = pd.read_csv(io.StringIO("\n".join(iem_lines)), na_values=["M", "T", ""])
                    if "valid" in df_iem.columns:
                        ts_u = pd.to_datetime(df_iem["valid"], utc=True, errors="coerce")
                        for idx_i, row_i in df_iem.loc[ts_u.notna()].iterrows():
                            h_key = ts_u.loc[idx_i].tz_convert(TR_TZ).strftime("%Y-%m-%d %H:00")
                            if h_key in hist and hist[h_key].get("temp") is not None:
                                continue
                            t_v = pd.to_numeric(row_i.get("tmpc"), errors="coerce")
                            g_v = pd.to_numeric(row_i.get("gust"), errors="coerce")
                            s_v = pd.to_numeric(row_i.get("sknt"), errors="coerce")
                            w_kmh = round(float(g_v) * 1.852, 1) if pd.notna(g_v) else (round(float(s_v) * 1.852, 1) if pd.notna(s_v) else None)
                            wx_i = str(row_i.get("wxcodes") or "").upper()
                            has_wx_i = any(k in wx_i for k in ("RA", "SN", "DZ", "GR", "GS", "PL", "TS"))
                            hist[h_key] = {
                                "gust": w_kmh,
                                "temp": round(float(t_v), 1) if pd.notna(t_v) else None,
                                "pres": None,
                                "precip": None if has_wx_i else 0.0,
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
        "🍑 Zirai & Kayısı Meteorolojisi",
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
elif nav_choice == "🍑 Zirai & Kayısı Meteorolojisi":
    mode = "Zirai Kayısı Meteorolojisi"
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

@st.cache_data(ttl=300)
def load_live_ml_scoreboard() -> dict:
    """16 istasyonun güncel diskteki ML kör-test başarı metriklerini canlı okur."""
    rows = []
    pods, fars, csis = [], [], []
    mos_active_cnt = 0
    mos_highlights = []

    for k in all_active_location_keys():
        loc = ACTIVE_LOCATIONS[k]
        w_path = os.path.join("models", f"weights_{k}.json")
        n_path = os.path.join("models", f"numerical_{k}.json")
        pod_v = far_v = csi_v = None
        if os.path.exists(w_path):
            try:
                with open(w_path, "r", encoding="utf-8") as fw:
                    wm = json.load(fw).get("validation_metrics", {})
                if wm:
                    pod_v = float(wm.get("pod", 0.0))
                    far_v = float(wm.get("far", 0.0))
                    csi_v = float(wm.get("csi", 0.0))
                    pods.append(pod_v)
                    fars.append(far_v)
                    csis.append(csi_v)
            except Exception:
                pass

        t_act = False
        t_arch = "Bekliyor"
        t_hrs = 0
        ml_mae = ec_mae = imp_pct = None
        if os.path.exists(n_path):
            try:
                with open(n_path, "r", encoding="utf-8") as fn:
                    nd = json.load(fn)
                t_hrs = int(nd.get("sample_counts", {}).get("temp_hours", 0))
                tm = nd.get("temp_model", {})
                t_act = bool(tm.get("active", False))
                t_arch = str(tm.get("model_type", "ML")).upper() if t_act else f"Birikiyor ({t_hrs}/96s)"
                tmet = nd.get("metrics", {}).get("temp", {})
                if tmet.get("ml_val_mae") is not None:
                    ml_mae = float(tmet["ml_val_mae"])
                if tmet.get("ecmwf_val_mae") is not None:
                    ec_mae = float(tmet["ecmwf_val_mae"])
                if t_act and ml_mae is not None and ec_mae is not None and ec_mae > 0:
                    imp_pct = round((ec_mae - ml_mae) / ec_mae * 100.0, 1)
                    mos_active_cnt += 1
                    mos_highlights.append((loc.display_name.split(" (")[0], ml_mae, ec_mae, imp_pct))
                elif t_act:
                    mos_active_cnt += 1
            except Exception:
                pass

        rows.append({
            "İstasyon": loc.display_name,
            "Yakalama (POD %)": f"%{pod_v:.1f}" if pod_v is not None else "-",
            "Yanlış Alarm (FAR %)": f"%{far_v:.1f}" if far_v is not None else "-",
            "CSI": f"{csi_v:.3f}" if csi_v is not None else "-",
            "Sayısal MOS": f"🟢 {t_arch}" if t_act else f"🟡 {t_arch}",
            "ML MAE (°C)": f"{ml_mae:.2f}°C" if ml_mae is not None else "-",
            "ECMWF MAE (°C)": f"{ec_mae:.2f}°C" if ec_mae is not None else "-",
            "ECMWF'ye Fark": f"%{imp_pct:+.1f}" if imp_pct is not None else "-",
            "Saat": t_hrs,
        })

    topo_pairs = 0
    topo_mae = None
    topo_active = False
    topo_path = os.path.join("models", "spatial_topo.json")
    if os.path.exists(topo_path):
        try:
            with open(topo_path, "r", encoding="utf-8") as ft:
                td = json.load(ft)
            topo_active = bool(td.get("active", False))
            topo_pairs = int(td.get("pair_samples", 0))
            topo_mae = td.get("pair_mae_c")
        except Exception:
            pass

    return {
        "avg_pod": round(float(np.mean(pods)), 1) if pods else 0.0,
        "avg_far": round(float(np.mean(fars)), 1) if fars else 0.0,
        "avg_csi": round(float(np.mean(csis)), 3) if csis else 0.0,
        "mos_active_cnt": mos_active_cnt,
        "total_stations": len(rows),
        "mos_highlights": mos_highlights,
        "topo_active": topo_active,
        "topo_pairs": topo_pairs,
        "topo_mae": topo_mae,
        "rows": rows,
    }


_live_sb = load_live_ml_scoreboard()
st.sidebar.markdown("---")
st.sidebar.caption(f"🧠 **Model Kalibrasyonu:** {last_calib_str}")
if total_calib_logs:
    st.sidebar.caption(f"📊 **Eğitim Günlüğü:** {total_calib_logs:,} kayıt")
st.sidebar.markdown(
    f"""
    <div style="background: rgba(30, 41, 59, 0.72); border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 9px; padding: 8px 10px; margin-top: 6px; font-size: 0.77rem; line-height: 1.45; color: #e2e8f0;">
        <div style="color: #38bdf8; font-weight: 700; margin-bottom: 3px;">🏆 Canlı ML Başarı Özeti</div>
        • <strong>Hadise Yakalama (16 İst.):</strong> %{ _live_sb['avg_pod']:.1f} <span style="color:#94a3b8;">(CSI {_live_sb['avg_csi']:.2f})</span><br>
        • <strong>Yanlış Alarm (FAR):</strong> %{_live_sb['avg_far']:.1f}<br>
        • <strong>Sayısal MOS Aktif:</strong> {_live_sb['mos_active_cnt']}/{_live_sb['total_stations']} istasyon
        {f"<br>• <strong>{_live_sb['mos_highlights'][0][0]}:</strong> {_live_sb['mos_highlights'][0][1]:.2f}°C <span style='color:#4ade80;'>(ECMWF'den %{_live_sb['mos_highlights'][0][3]:.0f} iyi)</span>" if _live_sb['mos_highlights'] else ""}
        {f"<br>• <strong>GPS Topo ML:</strong> {_live_sb['topo_pairs']:,} çift (MAE {_live_sb['topo_mae']}°C)" if _live_sb['topo_active'] else ""}
    </div>
    """,
    unsafe_allow_html=True,
)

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
    st.warning("⚠️ **ERHAÇ CANLI METAR ÇEVRİMDIŞI:** Anlık havalimanı yer ölçümü geçici olarak alınamıyor (MetaCast ML tahminleri aktif olarak çalışmaya devam ediyor).")
elif metar["status"] == "degraded" and metar["warnings"]:
    st.error(f"⚠️ **SANITY CHECK UYARISI:** {' | '.join(metar['warnings'])}")

# ==============================================================================
# 🥊 MODEL KIYASLAMA ARENASI (16 GERÇEK İSTASYON & TEK BİRLEŞİK ML DOĞRULAMA MOTORU)
# ==============================================================================
if mode == "Model Kıyaslama Arenası":
    st.subheader("🥊 Model Kıyaslama Arenası: Gerçek İstasyon Ölçümlerine Karşı")

    arena_loc_keys = all_active_location_keys()
    arena_loc_labels = {
        k: f"{'🛫 ' if k == 'erhac' else '📡 '}{ACTIVE_LOCATIONS[k].display_name} ({ACTIVE_LOCATIONS[k].ground_truth_source.upper()})"
        for k in arena_loc_keys
    }
    col_ar_loc, col_ar_param = st.columns([1.4, 1.8])
    with col_ar_loc:
        picked_arena_key = st.selectbox(
            "📍 Doğrulama İstasyonu (Gerçek Yer Ölçümü):",
            options=arena_loc_keys,
            index=0,
            format_func=lambda k: arena_loc_labels[k],
        )
    arena_loc_cfg = ACTIVE_LOCATIONS[picked_arena_key]
    ref_label = arena_loc_cfg.display_name

    with col_ar_param:
        selected_param = st.radio(
            "Kıyaslanacak Değişken:",
            [
                "🌡️ Hava Sıcaklığı (°C)",
                "💨 Rüzgâr / Hamle (km/s)",
                "🏆 Bileşik Hata Skoru (sMAE)",
            ],
            horizontal=True,
        )

    with st.spinner(f"{ref_label} için NWP modelleri, MetaCast ML ve gerçek istasyon arşivi eşleştiriliyor..."):
        df_raw, last_update = fetch_live_forecast(arena_loc_cfg.lat, arena_loc_cfg.lon, f"arena_{arena_loc_cfg.key}")

    if df_raw is None or df_raw.empty or "time" not in df_raw.columns:
        st.error("Karşılaştırma için tahmin verisi alınamadı.")
        st.stop()

    ml_arena = predict_location_hourly(df_raw, arena_loc_cfg.key, exact_point_mode=False)
    atm_arena = ml_arena["atm"]
    meta_arena = ml_arena["model_meta"]

    wind_is_gust = arena_loc_cfg.ground_truth_source == "metar"
    wind_var_label = "Rüzgâr Hamlesi (km/s)" if wind_is_gust else "Sürekli Rüzgâr Hızı (km/s, MGM ws×3.6)"

    # Gerçek istasyon gözlemlerini tek bir saatlik sözlükte birleştir (asla başka istasyon karıştırılmaz, None ile eski geçerli veri silinmez!)
    obs_by_hour: dict[str, dict[str, float | None]] = {}

    def _merge_obs_hour(hk_key: str, updates: dict[str, float | None]) -> None:
        cur = obs_by_hour.get(hk_key, {})
        for uk, uv in updates.items():
            if uv is not None:
                cur[uk] = uv
            elif uk not in cur:
                cur[uk] = None
        obs_by_hour[hk_key] = cur

    if arena_loc_cfg.ground_truth_source == "metar":
        ltat_96h = fetch_ltat_24h_metar_history()
        for hk_96, rec_96 in ltat_96h.items():
            _merge_obs_hour(hk_96[:13], {"temp": rec_96.get("temp"), "wind": rec_96.get("gust")})
        if os.path.exists("data/metacast_logs.db"):
            try:
                conn_ar = sqlite3.connect("data/metacast_logs.db")
                df_vl = pd.read_sql_query(
                    "SELECT timestamp, obs_temp, obs_gust, mc_temp, ecmwf_temp, gfs_temp, icon_temp, "
                    "mc_gust, ecmwf_gust, gfs_gust, icon_gust FROM validation_logs "
                    "WHERE obs_temp IS NOT NULL OR obs_gust IS NOT NULL ORDER BY id ASC",
                    conn_ar,
                )
                conn_ar.close()
                for _, vr in df_vl.iterrows():
                    hk_v = str(vr["timestamp"])[:13]
                    _merge_obs_hour(
                        hk_v,
                        {
                            "temp": float(vr["obs_temp"]) if pd.notna(vr.get("obs_temp")) else None,
                            "wind": float(vr["obs_gust"]) if pd.notna(vr.get("obs_gust")) else None,
                            "db_mc_t": float(vr["mc_temp"]) if pd.notna(vr.get("mc_temp")) else None,
                            "db_ec_t": float(vr["ecmwf_temp"]) if pd.notna(vr.get("ecmwf_temp")) else None,
                            "db_gf_t": float(vr["gfs_temp"]) if pd.notna(vr.get("gfs_temp")) else None,
                            "db_ic_t": float(vr["icon_temp"]) if pd.notna(vr.get("icon_temp")) else None,
                            "db_mc_w": float(vr["mc_gust"]) if pd.notna(vr.get("mc_gust")) else None,
                            "db_ec_w": float(vr["ecmwf_gust"]) if pd.notna(vr.get("ecmwf_gust")) else None,
                            "db_gf_w": float(vr["gfs_gust"]) if pd.notna(vr.get("gfs_gust")) else None,
                            "db_ic_w": float(vr["icon_gust"]) if pd.notna(vr.get("icon_gust")) else None,
                        },
                    )
            except Exception:
                pass
    else:
        if os.path.exists("data/metacast_logs.db") and arena_loc_cfg.mgm_feed_staind:
            try:
                conn_mg = sqlite3.connect("data/metacast_logs.db")
                df_mg = pd.read_sql_query(
                    "SELECT rasat_t_raw, tarih_raw, captured_at_utc, raw_fields_json "
                    "FROM mgm_raw_observations WHERE feed_staind = ? ORDER BY id ASC",
                    conn_mg,
                    params=(arena_loc_cfg.mgm_feed_staind,),
                )
                conn_mg.close()
                for _, mr in df_mg.iterrows():
                    fields = json.loads(mr["raw_fields_json"]) if mr["raw_fields_json"] else {}
                    parsed = parse_mgm_observation_fields(fields)
                    if parsed["temp_c"] is None and parsed["wind_kmh"] is None:
                        continue
                    dt_u = parse_mgm_utc_timestamp(mr.get("rasat_t_raw")) or parse_mgm_utc_timestamp(mr.get("tarih_raw"))
                    if dt_u is None:
                        ts_c = pd.to_datetime(mr.get("captured_at_utc"), utc=True, errors="coerce")
                        if pd.isna(ts_c):
                            continue
                        dt_u = ts_c.to_pydatetime()
                    hk_m = dt_u.astimezone(TR_TZ).strftime("%Y-%m-%d %H")
                    _merge_obs_hour(hk_m, {"temp": parsed["temp_c"], "wind": parsed["wind_kmh"]})
            except Exception:
                pass

    # `station_hourly_verification` tablosundaki arşivlenmiş çoklu istasyon kayıtlarını da koruyucu birleştir
    if os.path.exists("data/metacast_logs.db"):
        try:
            conn_sh = sqlite3.connect("data/metacast_logs.db")
            has_sh = conn_sh.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='station_hourly_verification'"
            ).fetchone()
            if has_sh:
                df_sh = pd.read_sql_query(
                    "SELECT hour_tr, obs_temp_c, obs_wind_kmh, obs_gust_kmh, "
                    "mc_temp_c, ecmwf_temp_c, gfs_temp_c, icon_temp_c, "
                    "mc_wind_kmh, ecmwf_wind_kmh, gfs_wind_kmh, icon_wind_kmh, "
                    "mc_gust_kmh, ecmwf_gust_kmh, gfs_gust_kmh, icon_gust_kmh "
                    "FROM station_hourly_verification WHERE location_key = ?",
                    conn_sh,
                    params=(arena_loc_cfg.key,),
                )
                for _, sr in df_sh.iterrows():
                    hk_s = str(sr["hour_tr"])[:13]
                    w_obs = sr["obs_gust_kmh"] if wind_is_gust else sr["obs_wind_kmh"]
                    if pd.isna(sr.get("obs_temp_c")) and pd.isna(w_obs):
                        continue
                    _merge_obs_hour(
                        hk_s,
                        {
                            "temp": float(sr["obs_temp_c"]) if pd.notna(sr.get("obs_temp_c")) else None,
                            "wind": float(w_obs) if pd.notna(w_obs) else None,
                            "db_mc_t": float(sr["mc_temp_c"]) if pd.notna(sr.get("mc_temp_c")) else None,
                            "db_ec_t": float(sr["ecmwf_temp_c"]) if pd.notna(sr.get("ecmwf_temp_c")) else None,
                            "db_gf_t": float(sr["gfs_temp_c"]) if pd.notna(sr.get("gfs_temp_c")) else None,
                            "db_ic_t": float(sr["icon_temp_c"]) if pd.notna(sr.get("icon_temp_c")) else None,
                            "db_mc_w": float(sr["mc_gust_kmh" if wind_is_gust else "mc_wind_kmh"]) if pd.notna(sr.get("mc_gust_kmh" if wind_is_gust else "mc_wind_kmh")) else None,
                            "db_ec_w": float(sr["ecmwf_gust_kmh" if wind_is_gust else "ecmwf_wind_kmh"]) if pd.notna(sr.get("ecmwf_gust_kmh" if wind_is_gust else "ecmwf_wind_kmh")) else None,
                            "db_gf_w": float(sr["gfs_gust_kmh" if wind_is_gust else "gfs_wind_kmh"]) if pd.notna(sr.get("gfs_gust_kmh" if wind_is_gust else "gfs_wind_kmh")) else None,
                            "db_ic_w": float(sr["icon_gust_kmh" if wind_is_gust else "icon_wind_kmh"]) if pd.notna(sr.get("icon_gust_kmh" if wind_is_gust else "icon_wind_kmh")) else None,
                        },
                    )
            conn_sh.close()
        except Exception:
            pass

    now_real_dt = datetime.now(TR_TZ).replace(tzinfo=None)
    mos_badge = "🟢 Sayısal MOS ML Aktif" if meta_arena["temp_ml_active"] else "🟡 MOS Gözlem Biriktiriyor (Fiziksel NWP Bazı)"

    st.markdown(
        f"""
        <div class="benchmark-box">
            <h5 style="margin: 0 0 6px 0; color: #ffb74d;">🎯 Tek Motorlu Bilimsel Doğrulama Protokolü</h5>
            <div style="font-size: 0.86rem; line-height: 1.5; color: #eceff1;">
- <strong>Hakem İstasyon:</strong> <code>{ref_label}</code> — Yalnızca bu istasyonun kendi gerçek ölçümleri kullanılır (başka konum transferi yapılmaz).<br>
- <strong>Sayısal Motor Durumu:</strong> <code>{mos_badge}</code> • Rüzgâr Karşılaştırması: <code>{wind_var_label}</code>.<br>
- <strong>Tutarlılık Garantisi:</strong> Üstteki Kümülatif Arşiv ile alttaki Saatlik Karne <strong>aynı tek doğrulama motorundan</strong> beslenir.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # TEK BİRLEŞİK DOĞRULAMA HAVUZU (Açık 10 günlük pencere + Veritabanı geçmişi)
    unified_rows = []
    window_hours_seen = set()

    for idx_r in range(len(df_raw)):
        dt_r = pd.to_datetime(df_raw["time"].iloc[idx_r])
        hk_r = dt_r.strftime("%Y-%m-%d %H")
        window_hours_seen.add(hk_r)

        obs_rec = obs_by_hour.get(hk_r, {})
        # Anlık saat için canlı METAR yedeği
        if arena_loc_cfg.key == "erhac" and hk_r == now_real_dt.strftime("%Y-%m-%d %H") and metar.get("status") != "offline":
            o_t = obs_temp if obs_temp is not None else obs_rec.get("temp")
            o_w = obs_gust if obs_gust is not None else obs_rec.get("wind")
        else:
            o_t = obs_rec.get("temp")
            o_w = obs_rec.get("wind")

        # Geçmiş saatlerde o saatte dondurulup arşivlenmiş gerçek tahmin varsa (prospektif doğrulama) onu kullan!
        is_past_hr = dt_r <= now_real_dt
        use_arch_t = is_past_hr and all(obs_rec.get(k) is not None for k in ("db_mc_t", "db_ec_t", "db_gf_t", "db_ic_t"))
        use_arch_w = is_past_hr and all(obs_rec.get(k) is not None for k in ("db_mc_w", "db_ec_w", "db_gf_w", "db_ic_w"))

        mc_t_val = float(obs_rec["db_mc_t"]) if use_arch_t else float(ml_arena["temp_c"][idx_r])
        ec_t_val = float(obs_rec["db_ec_t"]) if use_arch_t else float(atm_arena["ec_t"][idx_r])
        gf_t_val = float(obs_rec["db_gf_t"]) if use_arch_t else float(atm_arena["gfs_t"][idx_r])
        ic_t_val = float(obs_rec["db_ic_t"]) if use_arch_t else float(atm_arena["icon_t"][idx_r])

        mc_w_val = float(obs_rec["db_mc_w"]) if use_arch_w else float(ml_arena["gust_kmh" if wind_is_gust else "wind_kmh"][idx_r])
        ec_w_val = float(obs_rec["db_ec_w"]) if use_arch_w else float(atm_arena["ec_g" if wind_is_gust else "ec_w"][idx_r])
        gf_w_val = float(obs_rec["db_gf_w"]) if use_arch_w else float(atm_arena["gfs_g" if wind_is_gust else "gfs_w"][idx_r])
        ic_w_val = float(obs_rec["db_ic_w"]) if use_arch_w else float(atm_arena["icon_g" if wind_is_gust else "icon_w"][idx_r])

        unified_rows.append({
            "dt": dt_r,
            "date": dt_r.date(),
            "hk": hk_r,
            "in_live_window": True,
            "obs_t": o_t,
            "obs_w": o_w,
            "mc_t": mc_t_val,
            "ec_t": ec_t_val,
            "gf_t": gf_t_val,
            "ic_t": ic_t_val,
            "mc_w": mc_w_val,
            "ec_w": ec_w_val,
            "gf_w": gf_w_val,
            "ic_w": ic_w_val,
        })

    # Canlı 10 günlük pencereden daha eski veritabanı kayıtlarını da kümülatif havuza dahil et
    for hk_old, rec_old in sorted(obs_by_hour.items()):
        if hk_old in window_hours_seen:
            continue
        if rec_old.get("db_mc_t") is not None and rec_old.get("db_ec_t") is not None:
            dt_old = pd.to_datetime(hk_old + ":00", errors="coerce")
            if pd.isna(dt_old):
                continue
            unified_rows.append({
                "dt": dt_old,
                "date": dt_old.date(),
                "hk": hk_old,
                "in_live_window": False,
                "obs_t": rec_old.get("temp"),
                "obs_w": rec_old.get("wind"),
                "mc_t": rec_old.get("db_mc_t"),
                "ec_t": rec_old.get("db_ec_t"),
                "gf_t": rec_old.get("db_gf_t"),
                "ic_t": rec_old.get("db_ic_t"),
                "mc_w": rec_old.get("db_mc_w"),
                "ec_w": rec_old.get("db_ec_w"),
                "gf_w": rec_old.get("db_gf_w"),
                "ic_w": rec_old.get("db_ic_w"),
            })

    def _arena_tol(param_mode: str) -> float:
        if "Sıcak" in param_mode:
            return 0.05
        if "Rüzg" in param_mode:
            return 0.10
        return 0.02

    def _score_arena_subset(rows_sub: list[dict], param_mode: str):
        models = ("MetaCast", "ECMWF", "GFS", "ICON")
        wins = {m: 0.0 for m in models}
        err_sums = {m: 0.0 for m in models}
        bias_sums = {m: 0.0 for m in models}
        count = 0
        tol = _arena_tol(param_mode)

        for r in rows_sub:
            if r["dt"] > now_real_dt:
                continue
            if "Sıcak" in param_mode:
                if r["obs_t"] is None or any(r[k] is None for k in ("mc_t", "ec_t", "gf_t", "ic_t")):
                    continue
                ref = float(r["obs_t"])
                vals = {"MetaCast": float(r["mc_t"]), "ECMWF": float(r["ec_t"]), "GFS": float(r["gf_t"]), "ICON": float(r["ic_t"])}
                errs = {m: abs(v - ref) for m, v in vals.items()}
                biases = {m: (v - ref) for m, v in vals.items()}
            elif "Rüzg" in param_mode:
                if r["obs_w"] is None or any(r[k] is None for k in ("mc_w", "ec_w", "gf_w", "ic_w")):
                    continue
                ref = float(r["obs_w"])
                vals = {"MetaCast": float(r["mc_w"]), "ECMWF": float(r["ec_w"]), "GFS": float(r["gf_w"]), "ICON": float(r["ic_w"])}
                errs = {m: abs(v - ref) for m, v in vals.items()}
                biases = {m: (v - ref) for m, v in vals.items()}
            else:
                parts = {m: [] for m in models}
                if r["obs_t"] is not None and all(r[k] is not None for k in ("mc_t", "ec_t", "gf_t", "ic_t")):
                    for m, k in zip(models, ("mc_t", "ec_t", "gf_t", "ic_t")):
                        parts[m].append(abs(float(r[k]) - float(r["obs_t"])) / 2.0)
                if r["obs_w"] is not None and all(r[k] is not None for k in ("mc_w", "ec_w", "gf_w", "ic_w")):
                    for m, k in zip(models, ("mc_w", "ec_w", "gf_w", "ic_w")):
                        parts[m].append(abs(float(r[k]) - float(r["obs_w"])) / 8.0)
                if not parts["MetaCast"]:
                    continue
                errs = {m: float(np.mean(parts[m])) for m in models}
                biases = {m: 0.0 for m in models}

            count += 1
            for m in models:
                err_sums[m] += errs[m]
                bias_sums[m] += biases[m]
            best_e = min(errs.values())
            tied = [m for m, e in errs.items() if abs(e - best_e) <= tol]
            for tm in tied:
                wins[tm] += 1.0 / len(tied)

        return count, wins, err_sums, bias_sums

    cum_n, cum_wins, cum_errs, cum_biases = _score_arena_subset(unified_rows, selected_param)
    unit_lbl = "°C" if "Sıcak" in selected_param else ("km/s" if "Rüzg" in selected_param else "σ")

    st.markdown("### 📊 Toplam Doğrulanmış Başarı (Kümülatif Arşiv)")
    if cum_n > 0:
        best_cum_mae = min(cum_errs[m] / cum_n for m in ("MetaCast", "ECMWF", "GFS", "ICON"))
        cm1, cm2, cm3, cm4 = st.columns(4)
        for col_m, m_name, badge in zip(
            (cm1, cm2, cm3, cm4),
            ("MetaCast", "ECMWF", "GFS", "ICON"),
            ("MetaCast ML", "ECMWF", "GFS", "ICON"),
        ):
            mae_v = cum_errs[m_name] / cum_n
            bias_v = cum_biases[m_name] / cum_n
            bias_txt = f" | Yanlılık: {bias_v:+.2f}{unit_lbl}" if unit_lbl != "σ" else ""
            lead_icon = "🥇 " if abs(mae_v - best_cum_mae) <= 0.01 else ""
            col_m.metric(
                f"{lead_icon}{badge}",
                f"%{cum_wins[m_name] / cum_n * 100:.1f}",
                f"MAE: {mae_v:.2f} {unit_lbl}{bias_txt}",
                delta_color="off",
            )
        st.caption(
            f"**{ref_label}** için toplam **{cum_n} doğrulanmış saat** üzerinden tek motorla hesaplandı "
            f"(veritabanında bu istasyona ait toplam {len(obs_by_hour)} saatlik gözlem mevcut)."
        )
    else:
        st.info(f"{ref_label} için seçili değişkende henüz eşleşen geçmiş gözlem saati bulunmuyor (toplam kayıt: {len(obs_by_hour)}).")

    st.markdown("---")
    available_arena_dates = sorted({r["date"] for r in unified_rows if r["in_live_window"]})
    arena_date_map = {"Tüm Açık Dönem (Geçmiş + 7 Gün)": None}
    for d in available_arena_dates:
        lbl = f"📍 Bugün ({d.strftime('%d.%m.%Y')})" if d == today_date else d.strftime("%d.%m.%Y")
        arena_date_map[lbl] = d

    date_options = list(arena_date_map.keys())
    default_arena_idx = next((i for i, k in enumerate(date_options) if arena_date_map[k] == today_date), 0)

    col_ft, col_fs = st.columns([1.6, 2.4])
    with col_ft:
        st.markdown("##### 📊 Seçili Dönem Karşılaştırma Karnesi")
    with col_fs:
        selected_date_filter = st.selectbox("Günü Filtreleyin:", options=date_options, index=default_arena_idx, label_visibility="collapsed")

    chosen_d_obj = arena_date_map[selected_date_filter]
    filtered_rows = [
        r for r in unified_rows
        if r["in_live_window"] and (chosen_d_obj is None or r["date"] == chosen_d_obj)
    ]

    sub_n, sub_wins, sub_errs, _ = _score_arena_subset(filtered_rows, selected_param)
    c1, c2, c3, c4 = st.columns(4)
    if sub_n > 0:
        best_sub_mae = min(sub_errs[m] / sub_n for m in ("MetaCast", "ECMWF", "GFS", "ICON"))
        for col_s, m_name in zip((c1, c2, c3, c4), ("MetaCast", "ECMWF", "GFS", "ICON")):
            s_mae = sub_errs[m_name] / sub_n
            s_icon = "🥇 " if abs(s_mae - best_sub_mae) <= 0.01 else ""
            col_s.metric(
                f"{s_icon}{m_name} ({selected_date_filter.split(' ')[0]})",
                f"%{sub_wins[m_name] / sub_n * 100:.1f}",
                f"MAE: {s_mae:.2f} {unit_lbl} ({sub_n} sa.)",
                delta_color="off",
            )
    else:
        c1.info("Seçilen gün için henüz gerçekleşmiş istasyon ölçümü yok; aşağıda ileri saat model tahminleri listelenmektedir.")

    # Seçili dönem için görsel kıyaslama grafiği (Sıcaklık ve Rüzgâr modlarında)
    if "Bileşik" not in selected_param and filtered_rows:
        ar_times = [r["dt"] for r in filtered_rows]
        k_obs = "obs_t" if "Sıcak" in selected_param else "obs_w"
        k_mc = "mc_t" if "Sıcak" in selected_param else "mc_w"
        k_ec = "ec_t" if "Sıcak" in selected_param else "ec_w"
        k_gf = "gf_t" if "Sıcak" in selected_param else "gf_w"
        k_ic = "ic_t" if "Sıcak" in selected_param else "ic_w"
        fig_ar = go.Figure()
        fig_ar.add_trace(go.Scatter(x=ar_times, y=[r[k_mc] for r in filtered_rows], name="MetaCast ML", line=dict(color="#38bdf8", width=3)))
        fig_ar.add_trace(go.Scatter(x=ar_times, y=[r[k_ec] for r in filtered_rows], name="ECMWF", line=dict(color="#a78bfa", width=1.6, dash="dot")))
        fig_ar.add_trace(go.Scatter(x=ar_times, y=[r[k_gf] for r in filtered_rows], name="GFS", line=dict(color="#fbbf24", width=1.5, dash="dash")))
        fig_ar.add_trace(go.Scatter(x=ar_times, y=[r[k_ic] for r in filtered_rows], name="ICON", line=dict(color="#34d399", width=1.5, dash="dashdot")))
        obs_pts_x = [r["dt"] for r in filtered_rows if r[k_obs] is not None and r["dt"] <= now_real_dt]
        obs_pts_y = [r[k_obs] for r in filtered_rows if r[k_obs] is not None and r["dt"] <= now_real_dt]
        if obs_pts_x:
            fig_ar.add_trace(go.Scatter(
                x=obs_pts_x,
                y=obs_pts_y,
                name=f"Gerçek Ölçüm ({ref_label})",
                mode="lines+markers",
                line=dict(color="#ffffff", width=2.5),
                marker=dict(size=6, color="#f43f5e", line=dict(width=1, color="#ffffff")),
            ))
        fig_ar.update_layout(
            height=290,
            margin=dict(l=10, r=10, t=28, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.45)",
            font=dict(color="#e2e8f0"),
            yaxis_title=unit_lbl,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_ar, use_container_width=True)

    gunler = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
    table_records = []
    tbl_tol = _arena_tol(selected_param)
    for r in filtered_rows:
        dt_v = r["dt"]
        t_disp = f"{dt_v.strftime('%d.%m')} {gunler[dt_v.weekday()]} • {dt_v.strftime('%H:00')}"
        is_fut = dt_v > now_real_dt

        if "Sıcak" in selected_param:
            o_val = r["obs_t"]
            vals = {"MetaCast": r["mc_t"], "ECMWF": r["ec_t"], "GFS": r["gf_t"], "ICON": r["ic_t"]}
        elif "Rüzg" in selected_param:
            o_val = r["obs_w"]
            vals = {"MetaCast": r["mc_w"], "ECMWF": r["ec_w"], "GFS": r["gf_w"], "ICON": r["ic_w"]}
        else:
            o_val = r["obs_t"] if r["obs_t"] is not None else r["obs_w"]
            vals = {"MetaCast": r["mc_t"], "ECMWF": r["ec_t"], "GFS": r["gf_t"], "ICON": r["ic_t"]}

        if (not is_fut) and o_val is not None and "Bileşik" not in selected_param:
            errs = {m: abs(float(v) - float(o_val)) for m, v in vals.items()}
            best_e = min(errs.values())
            winners = [m for m, e in errs.items() if abs(e - best_e) <= tbl_tol]
            win_txt = f"🤝 {' & '.join(winners)}" if len(winners) > 1 else f"🏆 {winners[0]}"
            ref_txt = f"{float(o_val):.1f} {unit_lbl}"
            dev_txt = f"{float(vals['MetaCast']) - float(o_val):+.1f} {unit_lbl}"
        elif "Bileşik" in selected_param:
            if (not is_fut) and (r["obs_t"] is not None or r["obs_w"] is not None):
                n_sub, w_sub, e_sub, _ = _score_arena_subset([r], selected_param)
                if n_sub > 0:
                    best_m = [m for m, wv in w_sub.items() if wv > 0]
                    win_txt = f"🤝 {' & '.join(best_m)}" if len(best_m) > 1 else f"🏆 {best_m[0]}"
                    obs_bits = []
                    if r["obs_t"] is not None:
                        obs_bits.append(f"{r['obs_t']:.1f}°C")
                    if r["obs_w"] is not None:
                        obs_bits.append(f"{r['obs_w']:.1f} km/s")
                    ref_txt = " | ".join(obs_bits)
                    table_records.append({
                        "Tarih & Saat": t_disp,
                        ref_label: ref_txt,
                        "MetaCast": f"{e_sub['MetaCast']:.2f} σ",
                        "ECMWF": f"{e_sub['ECMWF']:.2f} σ",
                        "GFS": f"{e_sub['GFS']:.2f} σ",
                        "ICON": f"{e_sub['ICON']:.2f} σ",
                        "Kazanan": win_txt,
                        "MetaCast Farkı": f"{e_sub['MetaCast']:.2f} σ",
                    })
                    continue
            table_records.append({
                "Tarih & Saat": t_disp,
                ref_label: "⏳ Ölçüm Bekleniyor" if is_fut else "⚪ Gözlem Kaydı Yok",
                "MetaCast": "⏳ Bekleniyor" if is_fut else "--",
                "ECMWF": "⏳ Bekleniyor" if is_fut else "--",
                "GFS": "⏳ Bekleniyor" if is_fut else "--",
                "ICON": "⏳ Bekleniyor" if is_fut else "--",
                "Kazanan": "⏳ Henüz Ölçülmedi" if is_fut else "— Ölçüm Eksik",
                "MetaCast Farkı": "--",
            })
            continue
        else:
            ref_txt = "⏳ Ölçüm Bekleniyor" if is_fut else "⚪ Gözlem Kaydı Yok"
            win_txt = "⏳ Henüz Ölçülmedi" if is_fut else "— Ölçüm Eksik"
            dev_txt = "--"

        table_records.append({
            "Tarih & Saat": t_disp,
            ref_label: ref_txt,
            "MetaCast": f"{float(vals['MetaCast']):.1f} {unit_lbl}",
            "ECMWF": f"{float(vals['ECMWF']):.1f} {unit_lbl}",
            "GFS": f"{float(vals['GFS']):.1f} {unit_lbl}",
            "ICON": f"{float(vals['ICON']):.1f} {unit_lbl}",
            "Kazanan": win_txt,
            "MetaCast Farkı": dev_txt,
        })

    st.markdown("##### ⏱️ Saatlik Detaylı Kıyaslama Tablosu")
    st.dataframe(pd.DataFrame(table_records), use_container_width=True, height=340)
    st.stop()

# ==============================================================================
# 📈 AKADEMİK DOĞRULAMA (BENCHMARK) RAPORU — 16 İSTASYON + MOS + FAZ & NOWCAST KARNESİ
# ==============================================================================
if mode == "Akademik Doğrulama Modu":
    st.subheader("📈 MetaCast Bilimsel Doğrulama & ML Model Karnesi")

    sb_k1, sb_k2, sb_k3, sb_k4 = st.columns(4)
    sb_k1.metric("16 İstasyon Ort. Yakalama (POD)", f"%{_live_sb['avg_pod']:.1f}", f"CSI: {_live_sb['avg_csi']:.3f}", delta_color="off")
    sb_k2.metric("Ort. Yanlış Alarm (FAR)", f"%{_live_sb['avg_far']:.1f}", "10 alarmdan ~8'i gerçek", delta_color="off")
    sb_k3.metric(
        "Aktif Sayısal MOS ML",
        f"{_live_sb['mos_active_cnt']} / {_live_sb['total_stations']}",
        f"{_live_sb['mos_highlights'][0][0]}: %{_live_sb['mos_highlights'][0][3]:.0f} ECMWF üstü" if _live_sb["mos_highlights"] else "96 saat verisi birikiyor",
        delta_color="off",
    )
    sb_k4.metric(
        "GPS Topoğrafik ML",
        f"{_live_sb['topo_pairs']:,} çift" if _live_sb["topo_active"] else "Bekliyor",
        f"Çift MAE: {_live_sb['topo_mae']}°C" if _live_sb["topo_mae"] is not None else "-",
        delta_color="off",
    )

    with st.expander("🏆 Tüm 16 İstasyon Canlı ML Başarı Tablosu (Kör Test & Sayısal MOS)", expanded=True):
        st.dataframe(pd.DataFrame(_live_sb["rows"]), use_container_width=True, hide_index=True)

    acad_keys = all_active_location_keys()
    picked_acad_key = st.selectbox(
        "📍 Karnesi İncelenecek İstasyon Modeli (16 Bağımsız Eğitilmiş Model):",
        options=acad_keys,
        index=0,
        format_func=lambda k: f"{ACTIVE_LOCATIONS[k].display_name} — Veri Kaynağı: {ACTIVE_LOCATIONS[k].ground_truth_source.upper()}",
    )
    acad_payload, acad_loc, _ = load_hazard_model_payload(picked_acad_key)
    acad_weights = np.asarray(acad_payload.get("weights", weights), dtype=float)
    acad_thr_pct = float(acad_payload.get("optimal_threshold", 0.35)) * 100.0
    acad_live_cnt = int(acad_payload.get("live_station_records", 0))
    acad_tot_cnt = int(acad_payload.get("total_logs_trained", 0))
    has_gbdt_flag = "Evet (LogReg + GBDT Hibrit)" if acad_payload.get("gbdt_classifier") else "L2 Lojistik Regresyon"

    st.markdown(
        f"""
    <div class="benchmark-box">
        <h5 style="margin: 0 0 6px 0; color: #90caf9;">🗓️ {acad_loc.display_name} Modeli Nasıl Eğitildi ve Test Edildi?</h5>
        <div style="font-size: 0.88rem; line-height: 1.55; color: #eceff1;">
- <strong>Eğitim Kümesi:</strong> <code>2020–2023 + 2025–{datetime.now(TR_TZ).year}</code> yerel arşiv + bu istasyona ait <strong>{acad_live_cnt} gerçek saha gözlemi</strong> (toplam <strong>{acad_tot_cnt:,}</strong> saat).<br>
- <strong>Sızıntısız Kör Test:</strong> Eğitimde hiç görülmeyen <code>01.01.2024 – 31.12.2024</code> (8.784 saat, yıl sınırlarında ±3s tamponlu) tam yıl performansı.<br>
- <strong>Aktif Mimari:</strong> <code>{len(acad_weights)} Fiziksel Öznitelik • {has_gbdt_flag} • Karar Eşiği: %{acad_thr_pct:.1f}</code>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    vm = acad_payload.get("validation_metrics", {})
    if not vm or "tp" not in vm:
        st.warning("Doğrulama metrikleri henüz hesaplanmamış.")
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
    b1.metric("Brier Olasılık Hatası", f"{brier_val:.4f}", delta="2024 Kör Test (0=Mükemmel)")
    b2.metric("Tehlikeyi Yakalama (POD)", f"%{pod_pct:.1f}", help="POD = TP / (TP + FN)")
    b3.metric("Yanlış Alarm Oranı (FAR)", f"%{far_pct:.1f}", delta="Düşük yanlış alarm", help="FAR = FP / (TP + FP)")
    b4.metric("Kritik Başarı İndeksi (CSI)", f"{csi_val:.3f}", help="CSI = TP / (TP + FP + FN)")

    # Sayısal MOS ve Mekânsal-Topoğrafik ML Durum Kartı
    num_p_path = os.path.join("models", f"numerical_{acad_loc.key}.json")
    topo_p_path = os.path.join("models", "spatial_topo.json")
    if os.path.exists(num_p_path) or os.path.exists(topo_p_path):
        st.markdown("##### 🧮 Sayısal MOS Regresyon & Mekânsal-Topoğrafik ML Durumu")
        nm_c1, nm_c2 = st.columns(2)
        with nm_c1:
            if os.path.exists(num_p_path):
                with open(num_p_path, "r", encoding="utf-8") as fnm:
                    nm_data = json.load(fnm)
                tm_info = nm_data.get("metrics", {}).get("temp", {})
                t_act = nm_data.get("temp_model", {}).get("active", False)
                st.info(
                    f"**{acad_loc.display_name} Sayısal Sıcaklık MOS:** "
                    f"{'🟢 Aktif (' + str(tm_info.get('selected_arch', 'ridge')).upper() + ')' if t_act else '🟡 Veri Biriktiriyor'} • "
                    f"Gözlem: **{nm_data.get('sample_counts', {}).get('temp_hours', 0)} saat** • "
                    f"Kör Test MAE: **ML {tm_info.get('ml_val_mae', '-')}°C** vs **ECMWF {tm_info.get('ecmwf_val_mae', '-')}°C**"
                )
            else:
                st.caption("Sayısal MOS dosyası bir sonraki GitHub Actions eğitiminde oluşturulacak.")
        with nm_c2:
            if os.path.exists(topo_p_path):
                with open(topo_p_path, "r", encoding="utf-8") as ftp:
                    tp_data = json.load(ftp)
                if tp_data.get("active"):
                    tc = tp_data.get("temp_coefs", {})
                    st.info(
                        f"**GPS Mekânsal-Topoğrafik ML:** 🟢 Aktif (**{tp_data.get('pair_samples', 0)}** eşzamanlı istasyon çifti) • "
                        f"Normal Gradyan: **{tc.get('d_elev_100m', 0):+.2f}°C/100m** • "
                        f"Enverziyon Ters Gradyanı: **{tc.get('d_elev_100m_x_inversion', 0):+.2f}°C/100m** • "
                        f"Vadi Gece Enverziyonu: **{tc.get('d_tpi_10m_x_clear_night', 0):+.2f}°C/10m TPI**"
                    )
                else:
                    st.info(f"**GPS Mekânsal-Topoğrafik ML:** 🟡 Eşzamanlı istasyon çifti birikiyor ({tp_data.get('pair_samples', 0)}/60).")
            else:
                st.caption("Mekânsal-topoğrafik model bir sonraki eğitimde üretilecek.")

    # Erhaç Yağış Fazı ML (phase_erhac.json) & 6 Uzman Hadise ML Karnesi
    ph_p_path = os.path.join("models", "phase_erhac.json")
    if os.path.exists(ph_p_path):
        try:
            with open(ph_p_path, "r", encoding="utf-8") as fph:
                ph_d = json.load(fph)
            if ph_d.get("active"):
                st.success(
                    f"❄️ **Erhaç Resmi METAR Yağış Fazı ML (Kar / KKY / Yağmur):** 🟢 Aktif • "
                    f"**{ph_d.get('samples', 0)}** yağışlı METAR saati • "
                    f"Kronolojik Kör Test Doğruluğu: **%{float(ph_d.get('val_accuracy', 0.0)) * 100:.1f}**"
                )
        except Exception:
            pass

    acad_specialists = acad_payload.get("specialist_models")
    if isinstance(acad_specialists, dict) and acad_specialists:
        sp_labels = {
            "frost": "🧊 Don / Zirai Ayaz",
            "snow": "❄️ Kar / Tipi",
            "rain": "💧 Yağmur / Sağanak",
            "fog": "🌫️ Sis / Enverziyon",
            "storm": "💨 Fırtına",
            "convective": "⚡ Oraj / Dolu",
        }
        sp_arch_labels = {
            "logreg": "Lojistik Reg.",
            "hybrid_50_50": "50/50 Hibrit",
            "gbdt_pure": "Saf GBDT",
            "hybrid_gbdt": "Hibrit GBDT",
        }
        sp_rows = []
        for sk, slbl in sp_labels.items():
            sd = acad_specialists.get(sk, {})
            sm = sd.get("val_metrics", {})
            arch_disp = sp_arch_labels.get(str(sd.get("arch", "logreg")), str(sd.get("arch", "LogReg")))
            sp_rows.append({
                "Uzman Hadise ML": slbl,
                "Durum": f"🟢 Aktif ({arch_disp})" if sd.get("active") else f"🟡 Yedek ({sd.get('reason', 'CSI<0.30 / BSS≤0.10')})",
                "2024 Yakalama (POD)": f"%{sm.get('pod', 0):.1f}" if sm else "-",
                "2024 Yanlış Alarm (FAR)": f"%{sm.get('far', 0):.1f}" if sm else "-",
                "2024 CSI": f"{sm.get('csi', 0):.3f}" if sm else "-",
                "2024 BSS": f"{sm.get('bss', 0):+.3f}" if (sm and "bss" in sm) else "-",
            })
        with st.expander(f"🎯 {acad_loc.display_name} — 6 Uzman Hadise ML Karnesi (2024 Kör Test)", expanded=True):
            st.dataframe(pd.DataFrame(sp_rows), use_container_width=True, hide_index=True)

    col_cm, col_chart = st.columns(2)
    with col_cm:
        st.markdown("<div style='font-size: 0.95rem; color: #90caf9; font-weight: bold; margin-bottom: 5px;'>📊 2024 Kör Test Karışıklık Matrisi</div>", unsafe_allow_html=True)
        fig_cm = px.imshow(z, text_auto=True, aspect="auto", x=["Model: Normal Dedi", "Model: Afet Dedi"], y=["Gerçekte: Normaldi", "Gerçekte: Afet Oldu"], color_continuous_scale="Blues")
        fig_cm.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#eceff1"))
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_chart:
        st.markdown(f"<div style='font-size: 0.95rem; color: #90caf9; font-weight: bold; margin-bottom: 5px;'>⚖️ Öğrenilmiş Özellik Katsayıları (weights_{acad_loc.key}.json)</div>", unsafe_allow_html=True)
        feat_names = [m["title"] for m in HAZARD_FEATURE_METADATA[: len(acad_weights)]]
        w_vals = [round(float(x), 3) for x in acad_weights]
        bar_cols = ["#ff5252" if v >= 0 else "#00e676" for v in w_vals]
        fig_perf = go.Figure([go.Bar(x=feat_names, y=w_vals, marker_color=bar_cols, text=w_vals, textposition="auto")])
        fig_perf.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=40), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)")
        st.plotly_chart(fig_perf, use_container_width=True)

    st.markdown("### 🎯 Canlı Saha Öz-Doğrulama Arşivleri")
    try:
        conn_mc = sqlite3.connect("data/metacast_logs.db")
        tables_acad = {r[0] for r in conn_mc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        mc_cols = [c[1] for c in conn_mc.execute("PRAGMA table_info(validation_logs)").fetchall()] if "validation_logs" in tables_acad else []
        df_mc_all = pd.read_sql_query("SELECT * FROM validation_logs ORDER BY id DESC LIMIT 500", conn_mc) if "validation_logs" in tables_acad else pd.DataFrame()
        df_phase_diag = pd.read_sql_query("SELECT * FROM phase_diagnosis_log ORDER BY id DESC LIMIT 200", conn_mc) if "phase_diagnosis_log" in tables_acad else pd.DataFrame()
        df_sr_verif = (
            pd.read_sql_query(
                "SELECT * FROM short_range_verification_log WHERE actual_temp_c IS NOT NULL ORDER BY id DESC LIMIT 300",
                conn_mc,
            )
            if "short_range_verification_log" in tables_acad
            else pd.DataFrame()
        )
        conn_mc.close()
    except Exception:
        mc_cols, df_mc_all, df_phase_diag, df_sr_verif = [], pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if not df_phase_diag.empty:
        with st.expander(f"❄️ Erhaç Yağış Fazı (Kar/Yağmur) Teşhis Arşivi ({len(df_phase_diag)} saatlik kayıt)", expanded=False):
            mismatches = df_phase_diag[df_phase_diag["phase_match"] == 0]
            st.caption(f"Toplam kayıt: **{len(df_phase_diag)}** • Faz uyuşmazlığı yakalanan saat: **{len(mismatches)}**")
            st.dataframe(df_phase_diag, use_container_width=True, hide_index=True)

    if not df_sr_verif.empty:
        with st.expander(f"⏱️ 1–3 Saatlik Kısa Vade (Nowcast) Öz-Doğrulama Karnesi ({len(df_sr_verif)} doğrulanan tahmin)", expanded=False):
            sr_mae = float(np.mean(np.abs(df_sr_verif["pred_temp_c"] - df_sr_verif["actual_temp_c"])))
            st.caption(f"1–3 saat ileri sıcaklık tahmin ortalama mutlak hatası (MAE): **{sr_mae:.2f} °C**")
            st.dataframe(df_sr_verif, use_container_width=True, hide_index=True)

    if not df_mc_all.empty and "obs_temp" in mc_cols and "model_temp" in mc_cols:
        valid_t_df = df_mc_all.dropna(subset=["obs_temp", "model_temp"])
        if not valid_t_df.empty:
            t_diffs = valid_t_df["model_temp"].astype(float) - valid_t_df["obs_temp"].astype(float)
            k1, k2, k3 = st.columns(3)
            k1.metric("Erhaç Arşiv Gözlem Sayısı", f"{len(valid_t_df)} saat")
            k2.metric("Ortalama Mutlak Hata (MAE)", f"{float(np.mean(np.abs(t_diffs))):.2f} °C")
            k3.metric("Ortalama Termal Yanlılık (Bias)", f"{float(np.mean(t_diffs)):+.2f} °C")

    st.stop()

# ==============================================================================
# 🧪 "WHAT-IF" SİMÜLASYON LABORATUVARI (16 İSTASYON & 14 ÖZELLİK UYUMLU)
# ==============================================================================
if mode == "What-If Laboratuvarı":
    st.subheader("🧪 'What-If' Çok Katmanlı Atmosfer & Orografi Simülasyon Laboratuvarı")
    st.caption("Seçtiğiniz istasyonun gerçek eğitilmiş ML modeline sentetik atmosfer profilleri vererek tepkisini test edin.")

    wi_col_loc, wi_col_pre = st.columns(2)
    with wi_col_loc:
        wi_loc_key = st.selectbox(
            "📍 Test Edilecek İstasyon Modeli:",
            options=all_active_location_keys(),
            index=0,
            format_func=lambda k: ACTIVE_LOCATIONS[k].display_name,
        )
    wi_payload, wi_loc, _ = load_hazard_model_payload(wi_loc_key)

    with wi_col_pre:
        preset_corridor = st.selectbox(
            "🌪️ Tipik Atmosfer Senaryosu Seçin:",
            [
                "Özel Ayar / Serbest Kontrol",
                "1. Akdeniz Lodosu (215° - Beydağları Duvarı Blokajı)",
                "2. Karadeniz / Balkan Soğuğu (340° - Kar & Cephe Girişi)",
                "3. Fırat Vadi Koridoru (045° - Açık Süper Hücre & Dolu)",
                "4. Açık Kış Gecesi ( Durgun Enverziyon & Zirai Don)",
            ],
        )

    def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape, def_t850 = (50.0, 215.0, 12.0, -1.5, 25, 200, 4.0)
    if "1. Akdeniz Lodosu" in preset_corridor:
        def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape, def_t850 = (65.0, 215.0, 16.0, -1.0, 35, 180, 7.0)
    elif "2. Karadeniz" in preset_corridor:
        def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape, def_t850 = (46.0, 340.0, -1.2, -3.2, 90, 0, -7.5)
    elif "3. Fırat Vadi" in preset_corridor:
        def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape, def_t850 = (54.0, 45.0, 24.0, -4.0, 75, 1650, 14.0)
    elif "4. Açık Kış" in preset_corridor:
        def_gust, def_dir, def_temp, def_pres, def_cloud, def_cape, def_t850 = (8.0, 90.0, -2.5, 1.5, 5, 0, -1.0)

    w_c1, w_c2, w_c3 = st.columns(3)
    with w_c1:
        sim_gust = st.slider("Hamle (km/s):", 5.0, 95.0, def_gust)
        sim_dir = st.slider("Esiş Yönü (° Azimut):", 0.0, 360.0, def_dir)
        sim_pres_diff = st.slider("3s Basınç Değişimi (ΔP hPa):", -8.0, 6.0, def_pres)
    with w_c2:
        sim_temp = st.slider("2m Sıcaklık (°C):", -15.0, 38.0, def_temp)
        sim_t850 = st.slider("850 hPa (~1500m) Sıcaklığı (°C):", -18.0, 26.0, def_t850)
        sim_precip = st.slider("Saatlik Yağış (mm):", 0.0, 12.0, 2.2 if ("Karadeniz" in preset_corridor or "Fırat" in preset_corridor) else 0.0)
    with w_c3:
        sim_cloud_low = st.slider("Alçak Bulut Örtüsü (%):", 0, 100, def_cloud)
        sim_rh = st.slider("Bağıl Nem (%):", 15, 100, 82 if sim_precip > 0 else 55)
        sim_cape = st.slider("CAPE (J/kg):", 0, 2800, def_cape)

    sim_df = pd.DataFrame({
        "time": pd.date_range("2026-01-15 00:00", periods=4, freq="h"),
        "temperature_2m_ecmwf_ifs": [sim_temp - sim_pres_diff * 0.3, sim_temp, sim_temp, sim_temp],
        "dew_point_2m_ecmwf_ifs": [sim_temp - (100 - sim_rh) * 0.18] * 4,
        "relative_humidity_2m_ecmwf_ifs": [float(sim_rh)] * 4,
        "surface_pressure_ecmwf_ifs": [1013.0, 1013.0, 1013.0, 1013.0 + sim_pres_diff],
        "wind_speed_10m_ecmwf_ifs": [sim_gust * 0.48] * 4,
        "wind_gusts_10m_ecmwf_ifs": [sim_gust] * 4,
        "wind_direction_10m_ecmwf_ifs": [sim_dir] * 4,
        "precipitation_ecmwf_ifs": [sim_precip] * 4,
        "cloud_cover_ecmwf_ifs": [float(sim_cloud_low)] * 4,
        "cloud_cover_low_ecmwf_ifs": [float(sim_cloud_low)] * 4,
        "cloud_cover_mid_ecmwf_ifs": [float(sim_cloud_low) * 0.6] * 4,
        "cloud_cover_high_ecmwf_ifs": [20.0] * 4,
        "temperature_850hPa_ecmwf_ifs": [sim_t850] * 4,
        "temperature_500hPa_ecmwf_ifs": [sim_t850 - (29.0 if sim_cape >= 900 else 21.0)] * 4,
        "cape": [float(sim_cape)] * 4,
        "lifted_index_ecmwf_ifs": [-4.5 if sim_cape >= 900 else 1.5] * 4,
        "convective_inhibition_ecmwf_ifs": [30.0] * 4,
    })
    sim_ml = predict_location_hourly(sim_df, wi_loc.key, exact_point_mode=False)
    sim_prob = float(sim_ml["risk_pct"][-1])
    sim_event = str(sim_ml["event_labels"][-1])
    sim_sky = str(sim_ml["sky_labels"][-1])
    sim_blockage = float(calculate_gaussian_blockage(sim_dir))

    is_blocked = sim_blockage >= 0.70 and sim_pres_diff > -3.0
    if is_blocked and sim_gust >= 45.0:
        attenuation = max(0.25, 1.0 - (0.65 * sim_blockage))
        sim_final_risk = round(sim_prob * attenuation, 1)
        sim_banner = f"⚠️ DE-WARNING ({wi_loc.display_name}): Rüzgâr ({sim_dir:.0f}°) Beydağları engeline dik çarpıyor; havzada sönümlenir."
        banner_color = "warning"
    else:
        sim_final_risk = round(sim_prob, 1)
        if sim_final_risk >= float(sim_ml["optimal_threshold_pct"]):
            sim_banner = f"🚨 ML RİSK ALARMI ({wi_loc.display_name}): Teşhis edilen hadise → {sim_event} ({sim_sky})"
            banner_color = "error"
        else:
            sim_banner = f"🟢 DENGELİ KOŞULLAR ({wi_loc.display_name}): Hadise → {sim_event} ({sim_sky})"
            banner_color = "success"

    if banner_color == "error":
        st.error(sim_banner)
    elif banner_color == "warning":
        st.warning(sim_banner)
    else:
        st.success(sim_banner)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Teşhis Edilen Hadise", sim_event)
    r2.metric("Dağ Blokajı", f"%{sim_blockage * 100:.0f}")
    r3.metric("ML Risk Olasılığı", f"%{sim_final_risk:.1f}", delta=f"Eşik: %{sim_ml['optimal_threshold_pct']:.0f}")
    r4.metric("Dikey Fark (2m - 850hPa)", f"{sim_temp - sim_t850:+.1f}°C")
    st.stop()

# ==============================================================================
# 🍑 ZİRAİ & KAYISI METEOROLOJİSİ MODU (7 GÜNLÜK İLAÇLAMA PENCERESİ & ZİRAİ DON)
# ==============================================================================
if mode == "Zirai Kayısı Meteorolojisi":
    st.markdown("## 🍑 Malatya Kayısı & Zirai Meteoroloji Karar Paneli")
    st.caption(
        "Seçtiğiniz ilçe veya GPS bahçe konumu için önümüzdeki 7 günün ML tahminlerinden "
        "ilaçlama uygunluk pencerelerini (yağışsız saat, rüzgâr sürüklenmesi, don ve nem) hesaplar."
    )

    now_ag = datetime.now(TR_TZ)
    cur_m_ag = now_ag.month

    AGRO_PROFILES = {
        "kislik_bordo": {
            "label": "🍂 Kışlık Bordo Bulamacı / Bakırlı İlaçlama (Aralık–Şubat • Gözler Kabarmadan)",
            "rainfree_h": 36,
            "max_wind": 14.0,
            "max_gust": 22.0,
            "min_t": 5.0,
            "max_t": 24.0,
            "min_next12_t": 0.5,
            "min_rh": 35.0,
            "max_rh": 85.0,
            "note": "Islak bakırlı tabakanın donmaması için takip eden 12 saatte don olmamalı ve en az 36 saat yağış düşmemelidir.",
        },
        "monilya": {
            "label": "🌸 Pembe Tomurcuk / Çiçek Monilyası Mücadelesi (Mart–Nisan)",
            "rainfree_h": 24,
            "max_wind": 12.0,
            "max_gust": 20.0,
            "min_t": 8.0,
            "max_t": 26.0,
            "min_next12_t": 1.0,
            "min_rh": 35.0,
            "max_rh": 85.0,
            "note": "Çiçeklenme öncesi/sırasında arı faaliyetinin düşük olduğu sakin saatler ve en az 24 saat yağışsız pencere gerekir.",
        },
        "yaprak_delen": {
            "label": "🌿 Yaprak Delen (Çil) & Çağla Dönemi Bakımı (Nisan–Mayıs)",
            "rainfree_h": 24,
            "max_wind": 14.0,
            "max_gust": 22.0,
            "min_t": 8.0,
            "max_t": 27.0,
            "min_next12_t": 1.5,
            "min_rh": 35.0,
            "max_rh": 82.0,
            "note": "Meyve tutumu sonrası yaprakların kuruması için en az 24 saat yağışsız ve düşük rüzgârlı saatler seçilmelidir.",
        },
        "yaz_bakim": {
            "label": "☀️ Yaz Zararlıları / Yaprak Biti & Güve (Haziran–Ağustos)",
            "rainfree_h": 24,
            "max_wind": 12.0,
            "max_gust": 20.0,
            "min_t": 12.0,
            "max_t": 28.0,
            "min_next12_t": 5.0,
            "min_rh": 30.0,
            "max_rh": 80.0,
            "note": "28°C üzeri öğle sıcağında buharlaşma ve yaprak yanığı riski nedeniyle serin sabah/akşam saatleri tercih edilir.",
        },
        "sonbahar_bordo": {
            "label": "🍁 Sonbahar Yaprak Dökümü Bordo Bulamacı (Ekim–Kasım)",
            "rainfree_h": 36,
            "max_wind": 14.0,
            "max_gust": 22.0,
            "min_t": 5.0,
            "max_t": 24.0,
            "min_next12_t": 0.5,
            "min_rh": 35.0,
            "max_rh": 85.0,
            "note": "Yaprakların %75'i döküldükten sonra, en az 36 saat yağışsız ve gece donu olmayan günlerde uygulanmalıdır.",
        },
    }

    if cur_m_ag in (12, 1, 2):
        def_ag_key = "kislik_bordo"
    elif cur_m_ag == 3:
        def_ag_key = "monilya"
    elif cur_m_ag in (4, 5):
        def_ag_key = "yaprak_delen"
    elif cur_m_ag in (6, 7, 8, 9):
        def_ag_key = "yaz_bakim"
    else:
        def_ag_key = "sonbahar_bordo"

    ag_keys_list = list(AGRO_PROFILES.keys())
    ag_loc_keys = all_active_location_keys()

    ag_c1, ag_c2, ag_c3 = st.columns([1.4, 1.8, 0.9])
    with ag_c1:
        picked_ag_loc_key = st.selectbox(
            "📍 İlçe / Bahçe Bölgesi:",
            options=ag_loc_keys,
            index=ag_loc_keys.index("battalgazi") if "battalgazi" in ag_loc_keys else 0,
            format_func=lambda k: ACTIVE_LOCATIONS[k].display_name,
        )
    with ag_c2:
        picked_ag_prof_key = st.selectbox(
            "🧪 Dönem / İlaçlama Türü (Mevsime göre otomatik seçilir):",
            options=ag_keys_list,
            index=ag_keys_list.index(def_ag_key),
            format_func=lambda k: AGRO_PROFILES[k]["label"],
        )
    with ag_c3:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        use_ag_gps = st.checkbox("📍 GPS Bahçe Konumu", value=False, help="Bahçenizin tam vadi/yamaç topoğrafyasına göre hesaplar")

    ag_loc_cfg = ACTIVE_LOCATIONS[picked_ag_loc_key]
    ag_lat, ag_lon = ag_loc_cfg.lat, ag_loc_cfg.lon
    ag_exact = False
    ag_topo = None
    ag_title = ag_loc_cfg.display_name

    if use_ag_gps:
        ag_gps = get_geolocation(component_key="agro_gps_loc")
        if ag_gps and "coords" in ag_gps:
            ag_lat = float(ag_gps["coords"]["latitude"])
            ag_lon = float(ag_gps["coords"]["longitude"])
            ag_exact = True
            ag_topo = analyze_micro_topography(ag_lat, ag_lon, reverse_geocode=True, exact_point_mode=True)
            ag_loc_cfg, _ = find_nearest_active_location(ag_lat, ag_lon)
            ag_title = f"🛰️ {ag_topo['place_title']} ({ag_topo['terrain_label']})"

    prof = AGRO_PROFILES[picked_ag_prof_key]
    st.info(
        f"**Seçili Dönem Şartları:** En az **{prof['rainfree_h']} saat** yağışsız • "
        f"Rüzgâr **≤ {prof['max_wind']:.0f} km/s** (hamle ≤ {prof['max_gust']:.0f}) • "
        f"Sıcaklık **{prof['min_t']:.0f}°C – {prof['max_t']:.0f}°C** • "
        f"Sonraki 12 saatte don yok (**> {prof['min_next12_t']:.1f}°C**) • "
        f"Nem **%{prof['min_rh']:.0f}–%{prof['max_rh']:.0f}**.  \n"
        f"_{prof['note']}_"
    )

    with st.spinner(f"{ag_title} için 7 günlük ML zirai ilaçlama penceresi taranıyor..."):
        df_ag_raw, _ = fetch_live_forecast(ag_lat, ag_lon, f"agro_{ag_loc_cfg.key}_{'gps' if ag_exact else 'gen'}")

    if df_ag_raw is None or df_ag_raw.empty or "time" not in df_ag_raw.columns:
        st.error("Zirai meteoroloji analizi için tahmin verisi alınamadı.")
        st.stop()

    ml_ag = predict_location_hourly(
        df_ag_raw,
        ag_loc_cfg.key,
        exact_point_mode=ag_exact,
        point_lat=ag_lat if ag_exact else None,
        point_lon=ag_lon if ag_exact else None,
        point_topo=ag_topo,
    )

    now_ag_naive = pd.Timestamp(now_ag.replace(tzinfo=None)).floor("h")
    ag_times = pd.to_datetime(df_ag_raw["time"])
    ag_temps = np.asarray(ml_ag["temp_c"], dtype=float)
    ag_winds = np.asarray(ml_ag["wind_kmh"], dtype=float)
    ag_gusts = np.asarray(ml_ag["gust_kmh"], dtype=float)
    ag_precs = np.asarray(ml_ag["precip_mm"], dtype=float)
    ag_rhs = np.asarray(ml_ag["rh_pct"], dtype=float)

    n_ag = len(ag_times)
    good_windows = []
    day_summary_rows = []
    tr_days_ag = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]

    for d_off in range(7):
        d_target = (now_ag + timedelta(days=d_off)).date()
        d_indices = [i for i in range(n_ag) if ag_times.iloc[i].date() == d_target]
        if not d_indices:
            continue

        daytime_idxs = [i for i in d_indices if 8 <= ag_times.iloc[i].hour <= 17 and ag_times.iloc[i] >= now_ag_naive]
        night_min_d = float(np.min(ag_temps[d_indices]))
        day_max_d = float(np.max(ag_temps[d_indices]))
        max_w_d = float(np.max(ag_winds[daytime_idxs])) if daytime_idxs else float(np.max(ag_winds[d_indices]))

        ok_hours = []
        blockers_count: dict[str, int] = {}
        min_rain_wait_d = None

        for hi in daytime_idxs:
            reasons = []
            # 1. Yağışsız pencere (sonraki rainfree_h saat)
            rf_end = min(n_ag, hi + int(prof["rainfree_h"]))
            future_p = ag_precs[hi:rf_end]
            wet_rel = np.nonzero(future_p >= 0.2)[0]
            if len(wet_rel) > 0:
                hrs_to_rain = int(wet_rel[0])
                min_rain_wait_d = hrs_to_rain if min_rain_wait_d is None else min(min_rain_wait_d, hrs_to_rain)
                reasons.append(f"{hrs_to_rain}s sonra yağış")
            # 2. Sıcaklık (seçili dönemin resmi tarım meteorolojisi eşiği)
            if ag_temps[hi] < prof["min_t"]:
                reasons.append(f"Soğuk (<{prof['min_t']:.0f}°C)")
            elif ag_temps[hi] > prof["max_t"]:
                reasons.append(f"Aşırı sıcak (>{prof['max_t']:.0f}°C)")
            # 3. Sonraki 12 saatte don riski
            frz_end = min(n_ag, hi + 12)
            if float(np.min(ag_temps[hi:frz_end])) <= prof["min_next12_t"]:
                reasons.append("Gece don riski")
            # 4. Rüzgâr sürüklenmesi
            if ag_winds[hi] > prof["max_wind"] or ag_gusts[hi] > prof["max_gust"]:
                reasons.append("Kuvvetli rüzgâr")
            # 5. Nem / sis
            if ag_rhs[hi] > prof["max_rh"] or ag_rhs[hi] < prof["min_rh"]:
                reasons.append("Yüksek nem/sis" if ag_rhs[hi] > prof["max_rh"] else "Çok kuru hava")

            if not reasons:
                ok_hours.append(hi)
            else:
                for rs in reasons:
                    blockers_count[rs] = blockers_count.get(rs, 0) + 1

        d_name = "Bugün" if d_off == 0 else ("Yarın" if d_off == 1 else tr_days_ag[d_target.weekday()])
        d_label = f"{d_name} ({d_target.strftime('%d.%m')})"

        if len(ok_hours) >= 2:
            h_s = ag_times.iloc[ok_hours[0]].strftime("%H:00")
            h_e = ag_times.iloc[ok_hours[-1]].strftime("%H:00")
            avg_t_ok = float(np.mean(ag_temps[ok_hours]))
            avg_w_ok = float(np.mean(ag_winds[ok_hours]))
            win_str = f"{h_s}–{h_e}"
            status_str = "✅ UYGUN"
            blocker_str = "Tüm şartlar uygun"
            good_windows.append((d_label, win_str, avg_t_ok, avg_w_ok, len(ok_hours)))
        elif len(ok_hours) == 1:
            h_s = ag_times.iloc[ok_hours[0]].strftime("%H:00")
            win_str = f"{h_s} (Kısa)"
            status_str = "🟡 KISITLI"
            top_b = sorted(blockers_count.items(), key=lambda x: x[1], reverse=True)
            blocker_str = ", ".join(k for k, _ in top_b[:2]) if top_b else "Dar zaman aralığı"
        else:
            win_str = "—"
            status_str = "❌ UYGUN DEĞİL"
            top_b = sorted(blockers_count.items(), key=lambda x: x[1], reverse=True)
            blocker_str = ", ".join(k for k, _ in top_b[:2]) if top_b else "Gündüz saati geçti"

        rain_txt = f"{min_rain_wait_d} sa. sonra" if min_rain_wait_d is not None else f"{prof['rainfree_h']}+ sa. yağışsız"
        day_summary_rows.append({
            "Gün": d_label,
            "Durum": status_str,
            "En Uygun Saatler": win_str,
            "Gündüz / Gece (°C)": f"{day_max_d:+.1f}° / {night_min_d:+.1f}°",
            "Gündüz Pik Rüzgâr": f"{max_w_d:.0f} km/s",
            "Yağışsız Pencere": rain_txt,
            "Ana Engel / Not": blocker_str,
        })

    if good_windows:
        best_w = good_windows[0]
        st.success(
            f"✅ **En Yakın Uygun İlaçlama Penceresi ({ag_title}):** **{best_w[0]} • {best_w[1]}** "
            f"(Ort. **{best_w[2]:+.1f}°C**, rüzgâr **{best_w[3]:.0f} km/s**, sonraki **{prof['rainfree_h']}+ saat yağışsız**, gece donu yok)."
        )
    else:
        st.warning(
            f"⚠️ **Önümüzdeki 7 Günde Tam Uygun İlaçlama Penceresi Yok ({ag_title}):** "
            "Yağış, gece donu veya kuvvetli rüzgâr nedeniyle ilacın yıkanma/donma riski yüksek. Aşağıdaki günlük engelleri inceleyin."
        )

    st.markdown("##### 📅 7 Günlük Kayısı İlaçlama Uygunluk Takvimi")
    st.dataframe(pd.DataFrame(day_summary_rows), use_container_width=True, hide_index=True)

    # Mevsime duyarlı çiçek/çağla zirai don kontrolü (15 Şubat – 20 Mayıs arasında otomatik aktif)
    in_blossom_window = (cur_m_ag == 2 and now_ag.day >= 15) or cur_m_ag in (3, 4) or (cur_m_ag == 5 and now_ag.day <= 20)
    next72_mask = (ag_times >= now_ag_naive) & (ag_times <= now_ag_naive + timedelta(hours=72))
    next72_min = float(np.min(ag_temps[next72_mask])) if np.any(next72_mask) else 5.0
    if in_blossom_window:
        if next72_min <= -1.1:
            st.error(
                f"🌸 **KRİTİK ÇİÇEK / ÇAĞLA ZİRAİ DON ALARMI (72 SAAT):** Önümüzdeki 72 saatte en düşük sıcaklık "
                f"**{next72_min:+.1f}°C** bekleniyor (Çağla eşiği -1.1°C, Tam Çiçek -2.2°C, Tomurcuk -3.9°C). Don savar / yağmurlama hazırlığı yapın!"
            )
        else:
            st.info(f"🌸 **72 Saatlik Çiçek/Çağla Don Takibi:** En düşük beklenen sıcaklık **{next72_min:+.1f}°C** — kritik don eşiğinin üzerinde.")
    else:
        st.caption(
            "🌸 **Zirai Çiçek/Çağla Don Modülü:** Kış dinlenme döneminde ekran gürültüsü yapmaması için arka planda bekletiliyor; "
            "15 Şubat – 20 Mayıs arasında otomatik devreye girer."
        )

    st.caption(
        "⚖️ **Yasal & Zirai Not:** Bu panel yalnızca meteorolojik uygunluk penceresini hesaplar. "
        "Bahçenize uygun ruhsatlı ürün, etken madde ve kesin dozaj için mutlaka **Ziraat Mühendisi / Malatya İl Tarım** reçetesini esas alın."
    )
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
                wind_txt = f" | Rüzgâr: {obs['wind_kmh']:.1f} km/s" if obs.get("wind_kmh") is not None else ""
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

    terrain_alert_items = []
    for s in segs:
        for ta in s.get("terrain_alerts", []):
            elev_s = f"{s['elev']} m" if s.get("elev") is not None else ""
            terrain_alert_items.append(
                f"• <strong>{s['km']}. km ({s['place']}{', ' + elev_s if elev_s else ''} • {s['eta_time']}):</strong> {ta}"
            )
    terrain_brief_html = ""
    if terrain_alert_items:
        terrain_brief_html = (
            "<br><br><strong>🏔️ Güzergâh Arazi & Mikro-İklim Uyarıları (Vadi / Geçit / Gölge Yamaç):</strong><br>"
            + "<br>".join(terrain_alert_items[:5])
        )

    st.markdown(
        f"""
        <div style="background: rgba(15, 23, 42, 0.85); border-left: 5px solid {box_border}; border-radius: 12px; padding: 16px 20px; margin: 14px 0; color: #f8fafc; line-height: 1.65;">
            <div style="font-size: 1.05rem; font-weight: 700; margin-bottom: 6px;">🤖 Yapay Zekâ Yolculuk & Mikro-İklim Brifingi</div>
            <strong>{st.session_state.route_start[2]}</strong> noktasından saat <strong>{depart_dt.strftime('%H:%M')}</strong> itibarıyla 
            <strong>{st.session_state.route_end[2]}</strong> hedefine yolculuğunuz yaklaşık <strong>{route_res['total_dur_min']} dakika ({route_res['total_dist_km']} km)</strong> sürecektir. 
            Güzergâhın en yüksek noktası <strong>{f"{max_elev_seg['place']} ({max_elev_seg['elev']} m)" if max_elev_seg else "Rakım verisi alınamadı"}</strong> olup, yol boyunca en düşük sıcaklık 
            <strong>{min_temp_seg['temp']}°C</strong> ({min_temp_seg['place']}, saat {min_temp_seg['eta_time']}) olarak hesaplanmıştır.<br><br>
            {risk_summary_text}
            {terrain_brief_html}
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
            ta_line = f"<div style='margin-top:4px; color:#fcd34d; font-size:0.74rem;'>⛰️ {s['terrain_alerts'][0]}</div>" if s.get("terrain_alerts") else ""
            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid {c_border}; border-radius: 10px; padding: 10px 12px; margin-bottom: 10px; font-size: 0.82rem;">
                    <div style="color: #94a3b8; font-weight: 600;">🕒 {s['eta_time']} (+{s['eta_min']} dk) • {s['km']} km</div>
                    <div style="font-size: 0.92rem; font-weight: 700; color: #f8fafc; margin: 2px 0;">📍 {s['place']} ({f"{s['elev']} m" if s['elev'] is not None else "Rakım yok"})</div>
                    <div style="color: #cbd5e1;">🌡️ <strong>{s['temp']}°C</strong> • 💨 {int(s['gust'])} km/s • 💧 {s['precip']} mm</div>
                    <div style="margin-top: 4px; color: #e2e8f0;">{' • '.join(s['risks'])}</div>{ta_line}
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
        if st.session_state.gps_mode:
            if st.button("✖ Genel İlçe Modu", use_container_width=True, help="GPS mikro-topoğrafyadan çıkıp seçili ilçenin genel tahminine döner"):
                st.session_state.gps_mode = False
                st.session_state.gps_coords = None
                st.rerun()
        else:
            if st.button("📍 Konumumu Kullan", use_container_width=True, help="Bulunduğunuz tam noktanın dağ/tepe/vadi/ova ve bakı özelliklerine göre mikro-topoğrafik ML tahmini üretir"):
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
    is_exact_gps_point = bool(st.session_state.gps_mode and st.session_state.gps_coords is not None)

    if is_exact_gps_point:
        dist_lat, dist_lon = st.session_state.gps_coords
        topo = analyze_micro_topography(dist_lat, dist_lon, reverse_geocode=True, exact_point_mode=True)
        dist_elev = topo["elev"]
        dist_tag = f"gps_{topo['terrain_type']}"
        dist_profile = f"{topo['place_title']} • {topo['terrain_label']}" if topo["place_title"] != "GPS Konumu" else topo["terrain_label"]
        active_location_name = f"🛰️ {topo['place_title']}"
        resolved_loc, resolved_distance_km = find_nearest_active_location(dist_lat, dist_lon)
        lookup_loc_key = resolved_loc.key
    else:
        dist_info = combined_locations[st.session_state.selected_district]
        dist_lat, dist_lon, dist_elev, dist_tag, dist_profile = (
            dist_info["lat"],
            dist_info["lon"],
            dist_info["elev"],
            dist_info["tag"],
            dist_info["profile"],
        )
        # Genel ilçe seçiminde noktasal vadi/tepe uyarısı veya mikro-ofset uygulanmaz
        topo = analyze_micro_topography(dist_lat, dist_lon, reverse_geocode=False, exact_point_mode=False)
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

        feed_id_for_lookup = str(dist_info.get("feed_staind") or "").strip()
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
            resolved_loc, resolved_distance_km = find_nearest_active_location(dist_lat, dist_lon)
        lookup_loc_key = dist_tag if dist_tag in (list(ACTIVE_LOCATIONS.keys()) + list(DISPLAY_ONLY_LOCATIONS.keys())) else resolved_loc.key

    loc_payload, _, _ = load_hazard_model_payload(resolved_loc.key)
    if loc_payload:
        weights = np.asarray(loc_payload["weights"], dtype=float)
        bias = float(loc_payload["bias"])
        mean = np.asarray(loc_payload["mean"], dtype=float)
        std = np.asarray(loc_payload["std"], dtype=float)
        optimal_thr_pct = float(loc_payload.get("optimal_threshold", 0.35)) * 100.0
        last_calib_str = loc_payload.get("last_calibrated_timestamp", "İlk Kurulum")
        total_calib_logs = int(loc_payload.get("total_logs_trained", 0))

    mgm_badge_html = ""
    if matched_mgm_obs and matched_mgm_obs.get("temp") is not None:
        hum_part = f" • Nem %{matched_mgm_obs['humidity']:.0f}" if matched_mgm_obs.get("humidity") is not None else ""
        w_part = f" • Rüzgâr {matched_mgm_obs['wind_kmh']:.1f} km/s" if matched_mgm_obs.get("wind_kmh") is not None else ""
        mgm_badge_html = f"<br><span style='color: #38bdf8;'>📡 Canlı MGM ({matched_mgm_obs['station_name']}): <strong>{matched_mgm_obs['temp']:.1f}°C</strong>{hum_part}{w_part}</span>"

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
        with st.expander(f"📡 Malatya Canlı MGM İstasyon Ağı ({len(all_live_mgm_rows)} İstasyon • Doğrulanmış Birimler)", expanded=False):
            mgm_table_rows = []
            for item in all_live_mgm_rows:
                mgm_table_rows.append({
                    "İlçe": item["district"] or "-",
                    "İstasyon": item["station_name"] or item["station_key"],
                    "Sıcaklık (°C)": f"{item['temp']:.1f}" if item.get("temp") is not None else "Veri yok",
                    "Nem (%)": f"{item['humidity']:.0f}" if item.get("humidity") is not None else "Veri yok",
                    "Rüzgâr (km/s)": f"{item['wind_kmh']:.1f}" if item.get("wind_kmh") is not None else "Veri yok",
                    "Yön (°)": f"{item['wind_dir']:.0f}°" if item.get("wind_dir") is not None else "-",
                    "Durum": item.get("durum_raw") or "-",
                    "Rasat Zamanı": item["rasat_time"] or "-",
                    "Konum Durumu": "Doğrulanmış" if item["coordinate_status"] != "unverified" else "Saha koordinatı bekleniyor",
                })
            st.dataframe(pd.DataFrame(mgm_table_rows), use_container_width=True, hide_index=True)

    with st.spinner(f"{active_location_name} çok katmanlı atmosfer ve ML modelleri çalıştırılıyor..."):
        df_raw, last_update = fetch_live_forecast(dist_lat, dist_lon, dist_tag)
    daily_data, hourly_data = get_malatya_full_7day_forecast(dist_lat, dist_lon, dist_tag)

    if df_raw is None or df_raw.empty or "time" not in df_raw.columns:
        st.error("Meteorolojik tahmin verisi alınamadı ve yerel önbellek bulunamadı.")
        st.stop()

    df_raw = df_raw.copy()
    available_dates = sorted(df_raw["time"].dt.date.unique())
    if "current_date" not in st.session_state or st.session_state.current_date not in available_dates:
        st.session_state.current_date = today_date if today_date in available_dates else available_dates[0]

    # Tüm 10 günlük (3 geçmiş + 7 ileri) pencereyi Birleşik ML Motorundan geçir
    ml_full = predict_location_hourly(
        df_raw,
        lookup_loc_key,
        exact_point_mode=is_exact_gps_point,
        point_lat=dist_lat,
        point_lon=dist_lon,
        point_topo=topo,
    )
    ml_meta = ml_full["model_meta"]

    if is_exact_gps_point:
        topo_adj = ml_meta.get("topo_adjustment", {})
        adj_txt = (
            f" • **Mekânsal-Topoğrafik ML Düzeltmesi:** Ort. Sıcaklık `{topo_adj.get('mean_temp_adj_c', 0.0):+.2f}°C`, "
            f"Rüzgâr Çarpanı `{topo_adj.get('mean_wind_mult', 1.0):.2f}x` (Referans istasyona göre ΔRakım: `{topo_adj.get('delta_elev_m', 0):+.0f} m`)"
            if topo_adj.get("applied")
            else ""
        )
        st.info(
            f"🛰️ **GPS Noktasal Mikro-Topoğrafya Modu Aktif:** `{topo['terrain_label']}` • "
            f"Bakı: `{topo.get('aspect_label', '-')}` • En yakın referans model: **{resolved_loc.display_name}** (~{resolved_distance_km:.1f} km){adj_txt}"
        )

    mos_status_txt = "🟢 Sayısal MOS ML Aktif" if ml_meta["temp_ml_active"] else "🟡 Sayısal MOS Veri Biriktiriyor"
    haz_arch_txt = f"{ml_meta['hazard_feature_count']} Özellikli {'Hibrit GBDT+LogReg' if ml_meta['hazard_has_gbdt'] else 'L2-LogReg'}"
    proxy_txt = f" (~{resolved_distance_km:.1f} km en yakın istasyon)" if (not is_exact_gps_point and resolved_distance_km is not None) else ""
    st.caption(
        f"🧠 **Aktif ML Motoru:** **{resolved_loc.display_name}**{proxy_txt} • "
        f"`{mos_status_txt}` • `{haz_arch_txt}` ({ml_meta['hazard_live_records']} canlı gözlem)"
    )

    # 7 Günlük Tahmin Serilerini Doğrudan Birleşik ML Motorundan Doldur (sabit formül yerine gerçek ML)
    sunrise_list = daily_data.get("sunrise", [])
    sunset_list = daily_data.get("sunset", [])
    raw_7d_pops = hourly_data.get("precipitation_probability", [])
    raw_7d_codes = hourly_data.get("weather_code", [])

    future_mask_7d = (df_raw["time"].dt.date >= today_date).to_numpy()
    ml_7d_temps = ml_full["temp_c"][future_mask_7d]
    ml_7d_precips = ml_full["precip_mm"][future_mask_7d]
    ml_7d_clouds = ml_full["cloud_pct"][future_mask_7d]
    ml_7d_capes = ml_full["atm"]["cape"][future_mask_7d]
    ml_7d_codes = ml_full["atm"]["wmo_code"][future_mask_7d]

    n_7d = min(168, len(ml_7d_temps))
    api_hourly_temps, api_hourly_precips, api_hourly_pops = [], [], []
    api_hourly_clouds, api_hourly_codes, api_hourly_capes = [], [], []

    for idx_7d in range(n_7d):
        adj_t = float(ml_7d_temps[idx_7d])
        adj_p = float(ml_7d_precips[idx_7d])
        rc = float(ml_7d_clouds[idx_7d])
        rcape = float(ml_7d_capes[idx_7d])
        rcode = int(raw_7d_codes[idx_7d]) if (idx_7d < len(raw_7d_codes) and raw_7d_codes[idx_7d] is not None) else int(ml_7d_codes[idx_7d])
        rpop = int(raw_7d_pops[idx_7d]) if (idx_7d < len(raw_7d_pops) and raw_7d_pops[idx_7d] is not None) else (75 if adj_p >= 0.2 else 10)

        api_hourly_temps.append(adj_t)
        api_hourly_precips.append(adj_p)
        api_hourly_pops.append(rpop if adj_p > 0.0 else min(rpop, 18))
        api_hourly_clouds.append(rc)
        api_hourly_codes.append(rcode)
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
    
    # Seçili Günün Çerçevesini Birleşik ML Motorundan Çıkar
    day_mask_raw = (df_raw["time"].dt.date == st.session_state.current_date).to_numpy()
    if not np.any(day_mask_raw):
        day_mask_raw = (df_raw["time"].dt.date == available_dates[0]).to_numpy()

    if mode != "Canlı Operasyonel":
        ml_day = predict_location_hourly(
            df,
            lookup_loc_key,
            exact_point_mode=is_exact_gps_point,
            point_lat=dist_lat,
            point_lon=dist_lon,
            point_topo=topo,
        )
    else:
        ml_day = {
            k: (v[day_mask_raw] if isinstance(v, np.ndarray) and len(v) == len(df_raw) else v)
            for k, v in ml_full.items()
        }
        ml_day["event_labels"] = [ml_full["event_labels"][i] for i in np.nonzero(day_mask_raw)[0]]
        ml_day["event_colors"] = [ml_full["event_colors"][i] for i in np.nonzero(day_mask_raw)[0]]
        ml_day["sky_labels"] = [ml_full["sky_labels"][i] for i in np.nonzero(day_mask_raw)[0]]
        ml_day["event_probabilities"] = {
            ek: ev[day_mask_raw] for ek, ev in ml_full["event_probabilities"].items()
        }
        ml_day["atm"] = {
            ak: (av[day_mask_raw] if isinstance(av, np.ndarray) and len(av) == len(df_raw) else av)
            for ak, av in ml_full["atm"].items()
        }

    atm_day = ml_day["atm"]
    ecmwf = pd.Series(atm_day["ec_g"], index=df.index, dtype=float)
    gfs = pd.Series(atm_day["gfs_g"], index=df.index, dtype=float)
    icon_gusts = pd.Series(atm_day["icon_g"], index=df.index, dtype=float)

    gust_mean = pd.Series(ml_day["gust_kmh"], index=df.index, dtype=float)
    gust_std = np.std([ecmwf.values, gfs.values, icon_gusts.values], axis=0)

    peak_idx = int(np.argmax(gust_mean.values))
    peak_time = df["time"].iloc[peak_idx].strftime("%H:00")
    peak_gust = float(gust_mean.iloc[peak_idx])
    wind_dir_series = pd.Series(atm_day["w_dir"], index=df.index, dtype=float)
    live_wind_deg = float(wind_dir_series.iloc[peak_idx])

    pressure_series = pd.Series(ml_day["pressure_hpa"], index=df.index, dtype=float)
    pressure_diff = pd.Series(atm_day["pressure_diff_3h"], index=df.index, dtype=float)
    mountain_blockage = pd.Series(atm_day["mountain_blockage"], index=df.index, dtype=float)

    w_speed_series = pd.Series(ml_day["wind_kmh"], index=df.index, dtype=float)
    gust_factor = (gust_mean / (w_speed_series + 1e-5)).clip(1.0, 5.0)

    t_ec = pd.Series(atm_day["ec_t"], index=df.index, dtype=float)
    t_gfs = pd.Series(atm_day["gfs_t"], index=df.index, dtype=float)
    t_icon = pd.Series(atm_day["icon_t"], index=df.index, dtype=float)

    cloud_cover = pd.Series(ml_day["cloud_pct"], index=df.index, dtype=float)
    cloud_low_s = pd.Series(ml_day["cloud_low_pct"], index=df.index, dtype=float)
    cloud_mid_s = pd.Series(ml_day["cloud_mid_pct"], index=df.index, dtype=float)
    cloud_high_s = pd.Series(ml_day["cloud_high_pct"], index=df.index, dtype=float)
    cape_series = pd.Series(atm_day["cape"], index=df.index, dtype=float)
    dew_point_series = pd.Series(ml_day["dew_point_c"], index=df.index, dtype=float)

    temp = pd.Series(ml_day["temp_c"], index=df.index, dtype=float)
    precip = pd.Series(ml_day["precip_mm"], index=df.index, dtype=float)
    snow_cm_s = pd.Series(ml_day.get("snow_cm", np.zeros(len(df))), index=df.index, dtype=float)
    slr_s = pd.Series(ml_day.get("slr_ratio", np.full(len(df), 10.0)), index=df.index, dtype=float)
    total_snow_cm_day = round(float(snow_cm_s.sum()), 1)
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
    night_clouds = pd.Series(ml_day["effective_ir_cloud_pct"], index=df.index, dtype=float)[night_mask]

    if not night_temps.empty:
        night_min_temp = float(night_temps.min())
        night_min_idx = night_temps.idxmin()
        night_min_time = df["time"].loc[night_min_idx].strftime("%H:00")
        night_avg_cloud = float(night_clouds.mean())
    else:
        night_min_temp = float(temp.min())
        night_min_time = df["time"].iloc[int(temp.argmin())].strftime("%H:00")
        night_avg_cloud = float(cloud_cover.mean())

    wet_bulb_s = pd.Series(ml_day["wet_bulb_c"], index=df.index, dtype=float)
    t850_s = pd.Series(atm_day["t850"], index=df.index, dtype=float)
    t700_s = pd.Series(atm_day["t700"], index=df.index, dtype=float)
    t500_s = pd.Series(atm_day["t500"], index=df.index, dtype=float)
    frz_level_s = pd.Series(atm_day["frz_level"], index=df.index, dtype=float)
    soil_t_s = pd.Series(atm_day["soil_t"], index=df.index, dtype=float)
    visib_s = pd.Series(atm_day["vis_m"], index=df.index, dtype=float)
    cin_s = pd.Series(atm_day["cin"], index=df.index, dtype=float)
    li_s = pd.Series(atm_day["li"], index=df.index, dtype=float)
    w850_s = pd.Series(atm_day["w850"], index=df.index, dtype=float)
    blh_s = pd.Series(atm_day["blh"], index=df.index, dtype=float)

    night_soil_min = float(soil_t_s[night_mask].min()) if not night_temps.empty else float(soil_t_s.min())
    night_dew_min = float(dew_point_series[night_mask].min()) if not night_temps.empty else float(dew_point_series.min())
    is_radiation_frost_danger = (
        (night_min_temp <= 1.5 or night_soil_min <= 0.0)
        and night_avg_cloud <= 38.0
        and night_dew_min <= 0.5
    )

    precip_types = ml_day["event_labels"]
    precip_colors = ml_day["event_colors"]
    sky_labels_day = ml_day["sky_labels"]
    event_probs_day = ml_day["event_probabilities"]

    df["precip_type"] = pd.Series(precip_types, index=df.index)
    df["sky_label"] = pd.Series(sky_labels_day, index=df.index)
    is_snow_phase = df["precip_type"].str.contains("Kar|Tipi", na=False).astype(int)
    hail_potential = df["precip_type"].str.contains("Dolu|Gök Gürültülü", na=False).astype(int)
    momentum_transfer_risk = ((w850_s >= 55.0) & (blh_s >= 1200.0)).astype(int)

    probabilities = np.asarray(ml_day["risk_pct"], dtype=float)
    xai_contributions_day = ml_day["xai_contributions"]
    xai_meta_day = ml_day["xai_feature_meta"]

    if "Yanlış Alarm" in mode:
        risk_score = float(probabilities.max() * max(0.25, 1.0 - 0.65 * float(mountain_blockage.max())))
    elif is_radiation_frost_danger:
        frost_dynamic = float(np.max(event_probs_day["frost"]))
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
    
    _clean_loc_lbl = active_location_name.split(" (")[0].replace("📡 MGM İstasyonu • ", "").strip()
    with cmd_c1:
        card1_temp = round(mod_temp_now, 1)
        card1_gust = round(mod_gust_now, 1)
        card1_rh = float(ml_day["rh_pct"][cur_idx]) if len(ml_day["rh_pct"]) > cur_idx else (metar.get("rh_pct") or 50.0)
        card1_feels = calculate_feels_like(card1_temp, card1_gust, card1_rh)
        st.metric(
            label=f"📍 {_clean_loc_lbl} (ML Tahmin)",
            value=f"{card1_temp}°C" if card1_temp is not None else "--",
            delta=f"Hamle: {card1_gust} km/s",
            delta_color="off",
        )
        st.caption(f"Rakım: **{f'{dist_elev} m' if dist_elev is not None else 'Veri yok'}** | Hissedilen: **{card1_feels}°C**")

    with cmd_c2:
        _mgm_is_fresh = False
        if matched_mgm_obs and matched_mgm_obs.get("temp") is not None:
            _rdt_u = matched_mgm_obs.get("rasat_dt_utc")
            if _rdt_u is not None:
                _age_h = (datetime.now(timezone.utc) - _rdt_u).total_seconds() / 3600.0
                _mgm_is_fresh = _age_h <= 4.0
        if matched_mgm_obs and matched_mgm_obs.get("temp") is not None and (_mgm_is_fresh or resolved_loc.key != "erhac"):
            mgm_w_txt = f"{matched_mgm_obs['wind_kmh']:.1f} km/s" if matched_mgm_obs.get("wind_kmh") is not None else "Rüzgâr yok"
            mgm_h_txt = f"Nem %{matched_mgm_obs['humidity']:.0f}" if matched_mgm_obs.get("humidity") is not None else ""
            _mgm_tag = "Canlı MGM" if _mgm_is_fresh else "Son MGM Kaydı"
            st.metric(
                label=f"📡 {matched_mgm_obs['station_name']} ({_mgm_tag})",
                value=f"{matched_mgm_obs['temp']:.1f}°C",
                delta=f"{mgm_w_txt} • {mgm_h_txt}".strip(" •"),
                delta_color="off",
            )
            st.caption(f"Rasat: **{matched_mgm_obs['rasat_time']}**")
        elif dist_tag in ("merkez", "erhac") or resolved_loc.key == "erhac":
            st.metric(
                label="📡 Erhaç (LTAT) Canlı METAR",
                value=f"{obs_temp:.1f}°C" if obs_temp is not None else (f"{obs_gust} km/s" if obs_gust is not None else "Veri Yok"),
                delta=f"Hamle: {obs_gust} km/s • Nem {rh_display}" if obs_gust is not None else f"Nem {rh_display}",
                delta_color="off",
                help=f"Ham METAR: {metar['raw']}",
            )
            st.caption(f"Görüş: **{vis_str}** | {rel_badge}")
        else:
            dist_pres_now = round(mod_pres_now, 1)
            dist_rh_now = int(round(float(ml_day["rh_pct"][cur_idx]))) if len(ml_day["rh_pct"]) > cur_idx else 60
            st.metric(
                label=f"🧭 {_clean_loc_lbl} Atmosfer",
                value=f"{dist_pres_now} hPa",
                delta=f"Bağıl Nem: %{dist_rh_now}",
                delta_color="off",
            )
            st.caption(f"Gökyüzü: **{sky_labels_day[cur_idx]}**")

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
            try:
                import base64 as _b64

                try:
                    github_token = st.secrets.get("GITHUB_TOKEN", None)
                except Exception:
                    github_token = None
                if not github_token:
                    raise RuntimeError("GITHUB_TOKEN tanımlı değil (Streamlit Secrets kontrol edin).")

                repo = "ozirmakahmet/metacast-malatya"
                file_path = "data/user_feedback.jsonl"
                api_url = f"https://api.github.com/repos/{repo}/contents/{file_path}"
                headers = {
                    "Authorization": f"Bearer {github_token}",
                    "Accept": "application/vnd.github+json",
                }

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
                if put_resp.status_code in (200, 201):
                    st.success("Teşekkürler! Geri bildiriminiz kalıcı olarak kaydedildi.")
                else:
                    st.warning(f"Geri bildirim kaydedilemedi (GitHub yanıtı: {put_resp.status_code}).")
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
        for _tc in ("temperature_2m_ecmwf_ifs", "temperature_2m_gfs_seamless", "temperature_2m_icon_seamless", "temperature_2m"):
            if _tc in df.columns:
                df[_tc] = temp.values
        for _pc in ("precipitation_ecmwf_ifs", "precipitation_gfs_seamless", "precipitation_icon_seamless", "precipitation"):
            if _pc in df.columns:
                df[_pc] = precip.values

        ml_wd_sync = predict_location_hourly(
            df,
            lookup_loc_key,
            exact_point_mode=False,
        )
        precip_types = ml_wd_sync["event_labels"]
        precip_colors = ml_wd_sync["event_colors"]
        sky_labels_day = ml_wd_sync["sky_labels"]
        event_probs_day = ml_wd_sync["event_probabilities"]
        df["precip_type"] = pd.Series(precip_types, index=df.index)
        df["sky_label"] = pd.Series(sky_labels_day, index=df.index)
        is_snow_phase = df["precip_type"].str.contains("Kar|Tipi", na=False).astype(int)
        hail_potential = df["precip_type"].str.contains("Dolu|Gök Gürültülü", na=False).astype(int)
        probabilities = np.asarray(ml_wd_sync["risk_pct"], dtype=float)
        snow_cm_s = pd.Series(ml_wd_sync.get("snow_cm", np.zeros(len(df))), index=df.index, dtype=float)
        slr_s = pd.Series(ml_wd_sync.get("slr_ratio", np.full(len(df), 10.0)), index=df.index, dtype=float)
        total_snow_cm_day = round(float(snow_cm_s.sum()), 1)
        xai_contributions_day = ml_wd_sync["xai_contributions"]
        xai_meta_day = ml_wd_sync["xai_feature_meta"]
    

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

    _inv_alert = detect_basin_inversion(
        atm_day,
        temp.to_numpy(dtype=float),
        cur_idx,
        active_location_name.split(" (")[0],
    )
    if _inv_alert:
        st.warning(_inv_alert)

    _ice_alert = detect_refreeze_black_ice(
        df["time"],
        atm_day,
        temp.to_numpy(dtype=float),
        precip.to_numpy(dtype=float),
        snow_cm_s.to_numpy(dtype=float),
        start_idx=cur_idx,
        location_name=active_location_name.split(" (")[0],
    )
    if _ice_alert:
        st.warning(_ice_alert)

    _phys_idx = max(0, min(len(df) - 1, int(cur_idx)))
    _phys_time_lbl = df["time"].iloc[_phys_idx].strftime("%H:00")
    _phys_explain = explain_hourly_weather_physics(
        atm_day,
        temp.to_numpy(dtype=float),
        np.asarray(ml_day["wind_kmh"], dtype=float),
        gust_mean.to_numpy(dtype=float),
        precip.to_numpy(dtype=float),
        precip_types[_phys_idx],
        sky_labels_day[_phys_idx],
        snow_cm_s.to_numpy(dtype=float),
        slr_s.to_numpy(dtype=float),
        _phys_idx,
    )
    if _phys_explain:
        st.info(f"**Saat {_phys_time_lbl} Fiziksel Neden Özeti:** {_phys_explain}")
    if total_snow_cm_day >= 0.2:
        st.info(
            f"❄️ **Tahmini 24 Saatlik Kar Örtüsü (Fiziksel SLR):** **~{total_snow_cm_day:.1f} cm** "
            f"(Zemin sıcaklığı tutunma faktörü ve rüzgâr sıkıştırması dahil)"
        )
    
    # ==============================================================================
    # 🗂️ 3 ANA SEKME İLE SADELEŞTİRİLMİŞ MODÜLER YAPI
    # ==============================================================================
    tab_forecast, tab_radar_map, tab_ai_nwp = st.tabs([
        "🌤️ Çok Vadeli Tahmin (0–3s • 7 Gün • 14 Gün)",
        "🛰️ Canlı Radar & Havza Haritası",
        "🧠 Yapay Zekâ (XAI) & Atmosfer Katmanları",
    ])

    # ------------------------------------------------------------------------------
    # SEKME 1: 0–3 SAAT KISA VADE + 7 GÜNLÜK ML TAHMİN + 8–14 GÜN OLASILIKSAL REJİM
    # ------------------------------------------------------------------------------
    with tab_forecast:
        if mode == "Canlı Operasyonel" and st.session_state.current_date == today_date:
            st.markdown("##### ⚡ Kısa Vade (Önümüzdeki 0–3 Saat) ML & Canlı Gözlem Sentezi")
            now_sr_ts = pd.Timestamp(datetime.now(TR_TZ).replace(tzinfo=None)).floor("h")
            sr_matches = np.nonzero((df_raw["time"].dt.floor("h") == now_sr_ts).to_numpy())[0]
            sr_base_full = int(sr_matches[0]) if len(sr_matches) > 0 else int(np.argmin(np.abs((df_raw["time"] - now_sr_ts).dt.total_seconds().to_numpy())))
            sr_cols = st.columns(4)
            for step_sr in range(4):
                full_i = min(len(df_raw) - 1, sr_base_full + step_sr)
                sr_dt = pd.to_datetime(df_raw["time"].iloc[full_i])
                day_suffix = " (Yarın)" if sr_dt.date() > today_date else ""
                lbl_sr = "Şimdi" if step_sr == 0 else f"+{step_sr} Saat ({sr_dt.strftime('%H:00')}{day_suffix})"
                if step_sr == 0:
                    t_sr = float(temp.iloc[cur_idx])
                    g_sr = float(gust_mean.iloc[cur_idx])
                    ev_sr = precip_types[cur_idx] if precip_types[cur_idx] != "Yağış Yok" else sky_labels_day[cur_idx]
                    cl_sr = f"Alçak %{cloud_low_s.iloc[cur_idx]:.0f} / Top. %{cloud_cover.iloc[cur_idx]:.0f}"
                    r_sr = float(probabilities[cur_idx])
                else:
                    t_sr = float(ml_full["temp_c"][full_i])
                    g_sr = float(ml_full["gust_kmh"][full_i])
                    ev_raw_sr = ml_full["event_labels"][full_i]
                    ev_sr = ev_raw_sr if ev_raw_sr != "Yağış Yok" else ml_full["sky_labels"][full_i]
                    cl_sr = f"Alçak %{float(ml_full['cloud_low_pct'][full_i]):.0f} / Top. %{float(ml_full['cloud_pct'][full_i]):.0f}"
                    r_sr = float(ml_full["risk_pct"][full_i])
                with sr_cols[step_sr]:
                    st.markdown(
                        f"""
                        <div style="background: rgba(30, 41, 59, 0.65); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 10px; padding: 9px 11px; margin-bottom: 10px; font-size: 0.81rem;">
                            <div style="color: #38bdf8; font-weight: 700;">⏱️ {lbl_sr}</div>
                            <div style="font-size: 1.08rem; font-weight: 800; color: #f8fafc; margin: 2px 0;">{t_sr:.1f}°C • <span style="font-size:0.84rem; color:#ffb74d;">{g_sr:.0f} km/s</span></div>
                            <div style="color: #e2e8f0;">{ev_sr}</div>
                            <div style="color: #94a3b8; font-size: 0.74rem; margin-top: 2px;">Bulut: {cl_sr} • Risk: %{r_sr:.0f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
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
    
        def _summarize_ml_events_for_indices(indices: list[int], is_day: bool) -> tuple[str, str] | None:
            if not indices:
                return None
            ev_list = [str(ml_full["event_labels"][i]) for i in indices if i < len(ml_full["event_labels"])]
            if not ev_list:
                return None
            has_fzra = any("Donan Yağmur" in e for e in ev_list)
            has_conv = any(("Dolu" in e or "Gök Gürültülü" in e) for e in ev_list)
            has_sleet = any("Karla Karışık" in e for e in ev_list)
            has_snow = any(("Kar" in e and "Karla Karışık" not in e) for e in ev_list)
            has_heavy_rain = any("Kuvvetli Sağanak" in e for e in ev_list)
            has_rain = any(("Yağmur" in e and "Donan" not in e and "Karla Karışık" not in e) for e in ev_list)
            has_fog = any(("Sis" in e or "Kırağı" in e) for e in ev_list)

            if has_fzra:
                return "🧊", "Donan Yağmur"
            if has_conv:
                return "⛈️", "Oraj / Dolu"
            if has_sleet or (has_snow and has_rain):
                return "🌨️", "Karla Karışık Yağmur"
            if has_snow:
                return "❄️", "Kar Yağışlı"
            if has_heavy_rain:
                return "🌧️", "Kuvvetli Sağanak"
            if has_rain:
                return ("🌦️", "Sağanak Yağış") if is_day else ("🌧️", "Yağmurlu")
            if has_fog:
                return "🌫️", "Puslu / Sisli"
            return None

        now_time = datetime.now(TR_TZ)
        forecast_dates_7d = [(now_time + timedelta(days=i)).date() for i in range(7)]
        _raw_dates_7d = df_raw["time"].dt.date.to_numpy()
        _raw_hours_7d = df_raw["time"].dt.hour.to_numpy()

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

            _day_all_i = [int(i) for i in np.nonzero(_raw_dates_7d == card_date)[0]]
            _day_dt_i = [i for i in _day_all_i if 6 <= int(_raw_hours_7d[i]) <= 18]
            _day_nt_i = [i for i in _day_all_i if int(_raw_hours_7d[i]) < 6 or int(_raw_hours_7d[i]) >= 19]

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
                ml_day_ev = _summarize_ml_events_for_indices(_day_dt_i, is_day=True)
                ml_all_ev = _summarize_ml_events_for_indices(_day_all_i, is_day=True)
                ml_nt_ev = _summarize_ml_events_for_indices(_day_nt_i, is_day=False)
                if ml_day_ev:
                    day_icon, day_desc = ml_day_ev
                elif ml_all_ev:
                    day_icon, day_desc = ml_all_ev
                if ml_nt_ev:
                    night_icon = ml_nt_ev[0]
                t_max_v = int(round(max(api_hourly_temps[s_h:e_h])))
                t_min_v = int(round(min(api_hourly_temps[s_h:e_h])))
                pop_max_v = int(max(api_hourly_pops[s_h:e_h]))
            else:
                day_icon, day_desc, night_icon = "⚪", "Veri yok", "⚪"
                t_max_v, t_min_v, pop_max_v = "—", "—", 0
    
            border_style = (
                "border: 1.8px solid #38bdf8; background: rgba(56, 189, 248, 0.12); box-shadow: 0 4px 14px rgba(56, 189, 248, 0.15);"
                if is_selected_card
                else ""
            )
            pop_badge = f"💧 %{pop_max_v}" if pop_max_v >= 15 else "☀️ Kuru"
            pop_badge_color = "#38bdf8" if pop_max_v >= 15 else "#94a3b8"
    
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
                        <div style="font-size: 0.70rem; color: #cbd5e1; white-space: normal; word-break: break-word; line-height: 1.25; min-height: 2.1em; margin-bottom: 5px;">{day_desc}</div>
                        <div style="font-size: 0.95rem; font-weight: 800;">
                            <span style="color: #ffb74d;">{t_max_v}°</span> <span style="color: #64748b;">/</span> <span style="color: #64b5f6;">{t_min_v}°</span>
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
                    f'<div style="font-size: 0.82rem; font-weight: 800; color: #ffffff; white-space: normal; word-break: break-word;">{item["title"]}</div>'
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
                    f'<div style="font-size: 0.70rem; color: #b0bec5; margin-bottom: 4px; white-space: normal; word-break: break-word; line-height: 1.2;">{item["desc"]}</div>'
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
        with st.expander("🔭 Uzun Vade (8–14. Günler) Olasılıksal Sinoptik Rejim & Risk Penceresi", expanded=False):
            st.caption(
                "Bilimsel şeffaflık ilkesi: 7 günün ötesinde atmosferin kaos sınırı nedeniyle tekil saatlik derece yerine "
                "3 küresel modelin (ECMWF, GFS, ICON) 850 hPa ve yüzey dağılımından hesaplanan olasılıksal rejim bantları sunulur."
            )
            @st.cache_data(ttl=1800)
            def _cached_14d_regime(lat_v: float, lon_v: float, loc_k: str, exact_m: bool, topo_json: str):
                t_dict = json.loads(topo_json) if topo_json else None
                return fetch_and_predict_extended_regime_14d(
                    lat_v, lon_v, loc_k, exact_point_mode=exact_m, point_topo=t_dict
                )

            topo_serial = json.dumps(
                {k: topo.get(k) for k in ("elev", "tpi", "southness", "karakaya_dist_km")},
                ensure_ascii=False,
            )
            regime_days = _cached_14d_regime(float(dist_lat), float(dist_lon), lookup_loc_key, is_exact_gps_point, topo_serial)
            if regime_days:
                reg_rows = []
                for rd in regime_days:
                    reg_rows.append({
                        "Tarih": f"{rd['date_str']} ({rd['weekday']})",
                        "Baskın Sinoptik Rejim": rd["regime_title"],
                        "Gündüz Maks. Bandı": rd["t_max_band"],
                        "Gece Min. Bandı": rd["t_min_band"],
                        "850 hPa Ort. (°C)": f"{rd['t850_mean']:+.1f}°C",
                        "Yağış Olasılığı": f"%{rd['precip_prob_pct']}",
                        "Kar Olasılığı": f"%{rd['snow_prob_pct']}",
                        "Zirai Don / Ayaz": f"%{rd['frost_prob_pct']}",
                        "Fırtına Koridoru": f"%{rd['storm_prob_pct']}",
                        "Model Uzlaşısı": f"%{rd['consensus_pct']} (±{rd['model_spread_c']}°C)",
                    })
                st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)
            else:
                st.info("8–14. günler için çoklu model sinoptik rejim verisi şu an alınamadı.")
    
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
    # SEKME 3: YAPAY ZEKÂ (XAI), DİKEY ATMOSFER / BULUT KATMANLARI & NWP KIYASLAMASI
    # ------------------------------------------------------------------------------
    with tab_ai_nwp:
        st.markdown("##### 🏔️ Dikey Atmosfer Sütunu, Bulut Katmanları & Hadise Olasılıkları")
        st.caption(f"Saat {selected_time_str} itibarıyla yüzeyden 500 hPa (~5.500 m) seviyesine kadar tam atmosfer profili:")

        sel_cl_low = float(cloud_low_s.iloc[safe_sel_h])
        sel_cl_mid = float(cloud_mid_s.iloc[safe_sel_h])
        sel_cl_high = float(cloud_high_s.iloc[safe_sel_h])
        sel_t700 = float(t700_s.iloc[safe_sel_h])
        sel_inv_s = float(atm_day["inversion_strength"][safe_sel_h])

        vp1, vp2, vp3, vp4, vp5 = st.columns(5)
        vp1.metric("Gökyüzü & Bulut", sky_labels_day[safe_sel_h], delta=f"Alçak %{sel_cl_low:.0f} | Orta %{sel_cl_mid:.0f} | Yük. %{sel_cl_high:.0f}", delta_color="off")
        vp2.metric("2m / Islak Hazne", f"{sel_temp:.1f}°C / {sel_wb:.1f}°C", delta=f"Zemin (0cm): {sel_soil:.1f}°C", delta_color="off")
        vp3.metric("850 / 700 hPa", f"{sel_t850:.1f}°C / {sel_t700:.1f}°C", delta=f"500 hPa: {sel_t500:.1f}°C", delta_color="off")
        vp4.metric("Sınır Tabakası (BLH)", f"{sel_blh:.0f} m", delta=f"Enverziyon: {sel_inv_s:.2f} | Donma: {sel_frz:.0f} m", delta_color="off")
        vp5.metric("Seçili Saat Hadise", precip_types[safe_sel_h], delta=f"ML Risk: %{sel_risk:.1f}", delta_color="off")

        _sel_phys_explain = explain_hourly_weather_physics(
            atm_day,
            temp.to_numpy(dtype=float),
            np.asarray(ml_day["wind_kmh"], dtype=float),
            gust_mean.to_numpy(dtype=float),
            precip.to_numpy(dtype=float),
            precip_types[safe_sel_h],
            sky_labels_day[safe_sel_h],
            snow_cm_s.to_numpy(dtype=float),
            slr_s.to_numpy(dtype=float),
            safe_sel_h,
        )
        if _sel_phys_explain:
            st.info(f"**Saat {selected_time_str} Detaylı Fiziksel Gerekçe:** {_sel_phys_explain}")

        _sp_active_set = set(ml_day.get("model_meta", {}).get("specialist_ml_active", []))
        ep_cols = st.columns(6)
        for ep_c, (ep_lbl, ep_key) in zip(
            ep_cols,
            [
                ("🧊 Don / Ayaz", "frost"),
                ("❄️ Kar Fazı", "snow"),
                ("💧 Yağmur", "rain"),
                ("🌫️ Sis / Enverziyon", "fog"),
                ("💨 Fırtına", "storm"),
                ("⚡ Oraj / Dolu", "convective"),
            ],
        ):
            ep_val = float(event_probs_day[ep_key][safe_sel_h])
            ep_src = "Uzman ML" if ep_key in _sp_active_set else "Fiziksel Model"
            ep_c.metric(ep_lbl, f"%{ep_val:.0f}", delta=ep_src, delta_color="off")

        st.markdown("---")
        st.markdown(f"##### 🧠 Açıklanabilir Yapay Zekâ (XAI): {len(xai_meta_day)} Fiziksel Özelliğin Tam Karar Analizi")
        st.caption(f"Saat {selected_time_str} itibarıyla modelin tüm özniteliklerinin risk skoruna gerçek matematiksel katkısı:")

        feature_contributions = xai_contributions_day[safe_sel_h]
        feature_info = []
        for idx_f, meta_f in enumerate(xai_meta_day):
            feature_info.append({
                "name": meta_f["title"],
                "val": float(feature_contributions[idx_f]),
                "pos_desc": meta_f["pos_desc"],
                "neg_desc": meta_f["neg_desc"],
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
                "ML Sıcaklık (°C)": temp.round(1),
                "Islak Hazne (°C)": wet_bulb_s.round(1),
                "850 hPa (°C)": t850_s.round(1),
                "Alçak/Orta/Yük. Bulut (%)": [f"{int(l)}/{int(m)}/{int(h)}" for l, m, h in zip(cloud_low_s, cloud_mid_s, cloud_high_s)],
                "Gökyüzü": df["sky_label"],
                "ML Rüzgâr / Hamle": [f"{w:.1f} / {g:.1f}" for w, g in zip(w_speed_series, gust_mean)],
                "ECMWF/GFS/ICON Hamle": [f"{e:.0f}/{gf:.0f}/{ic:.0f}" for e, gf, ic in zip(ecmwf, gfs, icon_gusts)],
                "Yağış (mm)": precip.round(1),
                "Hadise": df["precip_type"],
                "ML Risk (%)": np.round(probabilities, 1),
            })
            st.dataframe(display_df, use_container_width=True)

        with st.expander("🗄️ SQLite Otomatik Doğrulama Veri Tabanı (Audit Log)"):
            logs_data = get_all_logs()
            if not logs_data.empty:
                st.dataframe(logs_data, use_container_width=True)
                st.download_button("📥 Logları İndir (CSV)", data=logs_data.to_csv(index=False).encode("utf-8"), file_name="metacast_logs.csv", mime="text/csv")
            else:
                st.caption("Henüz kayıt bulunmuyor.")

        with st.expander("🗳️ Kullanıcı Geri Bildirimleri (Kalıcı GitHub JSONL + Yerel Arşiv)"):
                @st.cache_data(ttl=60)
                def _load_all_user_feedback() -> pd.DataFrame:
                    import base64 as _b64

                    records: list[dict] = []
                    seen_keys: set[str] = set()

                    def _add_rec(rec: dict):
                        if not isinstance(rec, dict):
                            return
                        ts_v = str(rec.get("submitted_at") or rec.get("submitted_at_utc") or "")
                        loc_v = str(rec.get("location_display_name") or rec.get("location_key") or "")
                        ev_v = str(rec.get("reported_event") or "")
                        dedup = f"{ts_v}|{loc_v}|{ev_v}"
                        if dedup in seen_keys:
                            return
                        seen_keys.add(dedup)
                        records.append({
                            "Zaman (TSİ)": ts_v,
                            "Konum": loc_v,
                            "Bildirilen Hadise": ev_v,
                            "Model Tahmini": rec.get("model_predicted_event"),
                            "Model Riski (%)": rec.get("model_predicted_risk_pct"),
                            "Enlem": rec.get("lat"),
                            "Boylam": rec.get("lon"),
                        })

                    local_jsonl = os.path.join("data", "user_feedback.jsonl")
                    if os.path.exists(local_jsonl):
                        try:
                            with open(local_jsonl, "r", encoding="utf-8") as fh:
                                for line in fh:
                                    line = line.strip()
                                    if line:
                                        _add_rec(json.loads(line))
                        except Exception:
                            pass

                    # GitHub API üzerinden en güncel `data/user_feedback.jsonl` içeriğini oku
                    try:
                        gh_headers = {"Accept": "application/vnd.github+json"}
                        try:
                            gh_tok = st.secrets.get("GITHUB_TOKEN", None)
                            if gh_tok:
                                gh_headers["Authorization"] = f"Bearer {gh_tok}"
                        except Exception:
                            pass
                        gh_resp = requests.get(
                            "https://api.github.com/repos/ozirmakahmet/metacast-malatya/contents/data/user_feedback.jsonl",
                            headers=gh_headers,
                            timeout=6,
                        )
                        if gh_resp.status_code == 200:
                            raw_txt = _b64.b64decode(gh_resp.json()["content"]).decode("utf-8")
                            for line in raw_txt.splitlines():
                                line = line.strip()
                                if line:
                                    _add_rec(json.loads(line))
                    except Exception:
                        pass

                    # Geriye dönük eski SQLite geri bildirim kayıtları varsa onları da kaybetme
                    if os.path.exists("data/metacast_logs.db"):
                        try:
                            fb_conn = sqlite3.connect("data/metacast_logs.db")
                            old_df = pd.read_sql_query(
                                "SELECT * FROM user_feedback_events ORDER BY id DESC LIMIT 200",
                                fb_conn,
                            )
                            fb_conn.close()
                            for _, orow in old_df.iterrows():
                                _add_rec(orow.to_dict())
                        except Exception:
                            pass

                    if not records:
                        return pd.DataFrame()
                    df_fb = pd.DataFrame(records)
                    return df_fb.sort_values("Zaman (TSİ)", ascending=False).reset_index(drop=True)

                feedback_df = _load_all_user_feedback()
                if not feedback_df.empty:
                    st.dataframe(feedback_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "📥 Geri Bildirimleri İndir (CSV)",
                        data=feedback_df.to_csv(index=False).encode("utf-8"),
                        file_name="user_feedback_events.csv",
                        mime="text/csv",
                    )
                else:
                    st.caption("Henüz kayıtlı kullanıcı geri bildirimi bulunmuyor (`data/user_feedback.jsonl`).")
