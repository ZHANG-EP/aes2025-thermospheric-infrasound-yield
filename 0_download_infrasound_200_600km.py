#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :download_infrasound_200_600km.py
# @Description: 下载 AES 爆炸(2025-10-10) 周边 200~600 km 内所有次声台站的数据
#               (波形从发震时刻起 3000 s + 仪器响应), 存到 data/, 并生成 CSV
# @input     : IRIS FDSN
# @output    : data/*.mseed, data/*.xml, data/infrasound_stations_200_600km.csv
import csv
import os
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

# -------------------- 事件参数 --------------------
EVENT_LAT = 35.9207
EVENT_LON = -87.6583
ORIGIN = UTCDateTime("2025-10-10T12:47:50.81")   # 发震时刻

MIN_RADIUS_KM = 200.0
MAX_RADIUS_KM = 600.0
DATA_START = ORIGIN          # 波形起始点 = 爆炸时刻
DATA_END = ORIGIN + 3000.0   # 往后 3000 s

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

client = Client("IRIS")

# -------------------- 1) 查询 200~600 km 内的台站 --------------------
print("查询 IRIS: %.0f ~ %.0f km 内的台站 ..." % (MIN_RADIUS_KM, MAX_RADIUS_KM))
inv = client.get_stations(
    latitude=EVENT_LAT, longitude=EVENT_LON,
    minradius=kilometers2degrees(MIN_RADIUS_KM),
    maxradius=kilometers2degrees(MAX_RADIUS_KM),
    level="channel",
)

# 收集次声台站 (通道 orientation code == 'F' 即次声, 如 BDF/HDF/LDF/OCF)
stations = {}
for net in inv:
    for sta in net:
        dist_m, az, baz = gps2dist_azimuth(EVENT_LAT, EVENT_LON, sta.latitude, sta.longitude)
        dist_km = dist_m / 1000.0
        if not (MIN_RADIUS_KM <= dist_km <= MAX_RADIUS_KM):
            continue
        infra = []
        for ch in sta:
            if len(ch.code) >= 3 and ch.code[2] == "F":   # 次声通道
                infra.append((ch.location_code, ch.code, ch.sample_rate))
        if infra:
            stations[(net.code, sta.code)] = {
                "network": net.code,
                "station": sta.code,
                "lat": sta.latitude,
                "lon": sta.longitude,
                "elev": sta.elevation,
                "dist_km": dist_km,
                "site": (sta.site.name or "").strip(),
                "channels": infra,
            }

print("共发现 %d 个次声台站" % len(stations))

# -------------------- 2) 下载波形 + 响应 --------------------
csv_rows = []
for (net, sta) in sorted(stations.keys()):
    d = stations[(net, sta)]
    print("\n[%s.%s] %.1f km  %s" % (net, sta, d["dist_km"], d["site"]))
    wave_files = []

    # 下载每个次声通道的波形
    for (loc, cha, sr) in d["channels"]:
        try:
            st = client.get_waveforms(net, sta, loc, cha, DATA_START, DATA_END)
            if len(st) > 0:
                fname = "%s.%s.%s.%s.mseed" % (net, sta, loc, cha)   # SEED 风格命名
                st.write(os.path.join(OUTPUT_DIR, fname), format="MSEED")
                wave_files.append(fname)
                print("  波形 OK  %s  (%d 道, %.1f s)" % (fname, len(st), st[0].stats.npts / st[0].stats.sampling_rate))
            else:
                print("  波形空  %s.%s.%s.%s" % (net, sta, loc, cha))
        except Exception as e:
            print("  波形失败 %s.%s.%s.%s : %s" % (net, sta, loc, cha, str(e)[:60]))

    # 下载该台仪器响应 (stationXML)
    resp_file = ""
    try:
        inv_resp = client.get_stations(network=net, station=sta,
                                       starttime=DATA_START, endtime=DATA_END,
                                       level="response")
        resp_file = "%s.%s.response.xml" % (net, sta)
        inv_resp.write(os.path.join(OUTPUT_DIR, resp_file), format="STATIONXML")
        print("  响应 OK  %s" % resp_file)
    except Exception as e:
        print("  响应失败 %s.%s : %s" % (net, sta, str(e)[:60]))

    csv_rows.append([
        net, sta, d["lat"], d["lon"], d["elev"], "%.2f" % d["dist_km"], d["site"],
        ",".join("%s" % c for (_, c, _) in d["channels"]),
        ",".join(wave_files),
        resp_file,
    ])

# -------------------- 3) 写 CSV --------------------
csv_path = os.path.join(OUTPUT_DIR, "infrasound_stations_200_600km.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["network", "station", "station_lat", "station_lon", "elevation_m",
                "distance_km", "site_name", "infrasound_channels",
                "waveform_files", "response_file"])
    for row in csv_rows:
        w.writerow(row)

print("\n完成。")
print("  次声台站数: %d" % len(csv_rows))
print("  波形/响应保存在: %s" % os.path.abspath(OUTPUT_DIR))
print("  CSV: %s" % os.path.abspath(csv_path))
