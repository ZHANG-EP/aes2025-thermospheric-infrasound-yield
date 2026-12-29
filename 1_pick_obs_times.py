#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :pick_times.py
# @Time      :2026/11/28
# @Author    :ZHANG Yun in Rocket Force of University
# @Description: 拾取 data/used/ 的次声波形 t1/t2/tmin, 存到 data/picked_times.csv。
#               两个入口:
#                 main()        拾取【所有】台站, 覆盖写 CSV (原有功能, 未变)。
#                 pick_single() 只拾取【指定台站】, 只替换 CSV 里该台站那一行, 其它台站保留。
#               通过顶部 STATION_ONLY 切换: 填台站名(如 "146B")则只拾该台站; 填 None 则拾全部。
#               操作: 点击波形拾取(可放大/平移/多次点击, 以最后一次为准);
#                     按 Enter 或直接关窗进入下一步。
# @input     : data/used/*.mseed, data/xml/*.response.xml
# @output    : data/picked_times.csv
import os
import csv

import obspy
import matplotlib.pyplot as plt
from obspy.geodetics import gps2dist_azimuth

# 震源位置 (AES 爆炸)
EVENT_LAT = 35.9207
EVENT_LON = -87.6583

# 到时线对应的视速度 (m/s)
VELOCITIES = [240.0, 270.0]

# 三次拾取的标签 (按顺序)
ROUND_LABELS = ["t1", "t2", "tmin"]

OUTPUT_CSV = "./data/picked_times.csv"

# ===== 只拾取指定台站: 填台站名(如 "146B"/"COVE"); 填 None 则拾取全部 =====
STATION_ONLY = "Y45B"
# ==========================================================================


def preprocess(st):
    """预处理: 去趋势 -> 去均值 -> taper"""
    st.detrend("linear")
    st.detrend("demean")
    st.taper(max_percentage=0.05, type="cosine")
    return st


def pick_one(st, inv, net, sta, dist_km, dist_m, round_idx, label):
    """显示一条波形, 返回最后一次点击的横坐标(秒); 未点击则返回 None"""
    sta_lat = inv[0][0].latitude
    sta_lon = inv[0][0].longitude
    colors = ["tab:blue", "tab:red"]
    arrival_t = [dist_m / v for v in VELOCITIES]

    fig, ax = plt.subplots(figsize=(12, 5))
    for tr in st:
        ax.plot(tr.times(), tr.data, lw=0.6, color="black")
    for v, ta, c in zip(VELOCITIES, arrival_t, colors):
        ax.axvline(ta, color=c, ls="--", lw=1.5, alpha=0.8, label=f"{v:.0f} m/s")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("Time since origin (s)")
    ax.set_ylabel("Pressure (Pa)")
    ax.set_title(f"{net}.{sta}  dist = {dist_km:.1f} km  |  第 {round_idx}/3 次拾取: {label}\n"
                 f"点击波形拾取(可放大/多次点击, 以最后一次为准), Enter 或关窗进入下一步",
                 fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    last_click = [None]
    marker = []

    def on_click(event):
        """记录点击的横坐标(时间), 并在图上画一条紫色竖线标记"""
        if event.inaxes is not None and event.xdata is not None:
            last_click[0] = event.xdata
            for m in marker:
                m.remove()
            marker.clear()
            marker.append(ax.axvline(event.xdata, color="magenta", ls="-", lw=1.2, alpha=0.9))
            fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("enter", " "):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()   # 阻塞, 直到用户关闭窗口

    return last_click[0]


def process_station(file):
    """处理一个 mseed 文件: 读取 + 预处理 + 拾取 t1/t2/tmin。

    返回行 [net, sta, file, dist_km, t1, t2, tmin]; 缺响应文件等跳过时返回 None。
    """
    net, sta = file.split(".")[0], file.split(".")[1]
    xml = f"./data/xml/{net}.{sta}.response.xml"
    mseed = f"./data/used/{file}"

    if not os.path.exists(xml):
        print(f"跳过 {file}: 缺响应文件 {xml}")
        return None

    # 读取 + 处理 (与 plot.py 一致)
    st = obspy.read(mseed)
    inv = obspy.read_inventory(xml)
    preprocess(st)
    st.remove_response(inventory=inv, output="DEF",
                       water_level=60, pre_filt=(0.01, 0.05, 15, 18))
    st.filter("bandpass", freqmin=0.1, freqmax=15.0, corners=4, zerophase=True)

    # 台站位置 + 震中距
    sta_lat = inv[0][0].latitude
    sta_lon = inv[0][0].longitude
    dist_m, az, baz = gps2dist_azimuth(EVENT_LAT, EVENT_LON, sta_lat, sta_lon)
    dist_km = dist_m / 1000.0

    print(f"{net}.{sta}  (dist = {dist_km:.1f} km)")

    # 三次拾取
    picked = []
    for r, label in enumerate(ROUND_LABELS, 1):
        t = pick_one(st, inv, net, sta, dist_km, dist_m, r, label)
        picked.append(t)
        print(f"    {label} = {t:.3f} s" if t is not None else f"    {label} = 未拾取")

    return [net, sta, file, "%.2f" % dist_km] + \
           [("" if t is None else "%.3f" % t) for t in picked]


def main():
    """拾取 data/used/ 下【所有】台站, 覆盖写 data/picked_times.csv (原有功能)。"""
    files = sorted(f for f in os.listdir("./data/used") if f.endswith(".mseed"))
    if not files:
        print("data/used/ 里没有 .mseed 文件")
        return

    # 先写表头 (每次运行覆盖旧文件, utf-8-sig 便于 Excel 打开)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow(["network", "station", "filename", "distance_km", "t1", "t2", "tmin"])

    n_saved = 0
    for idx, file in enumerate(files, 1):
        print("\n[%d/%d] %s" % (idx, len(files), file))
        row = process_station(file)
        if row is None:
            continue

        # 实时追加写入 CSV (防止中途中断丢数据)
        with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
            f.flush()
        n_saved += 1

    print("\n完成: 拾取 %d 条, 已保存到 %s" % (n_saved, os.path.abspath(OUTPUT_CSV)))


def pick_single(station):
    """只拾取【指定台站】, 只替换 data/picked_times.csv 里该台站那一行, 其它台站保留。"""
    files = sorted(f for f in os.listdir("./data/used")
                   if f.endswith(".mseed") and f.split(".")[1] == station)
    if not files:
        print("data/used/ 里没有台站 %s 的 .mseed 文件" % station)
        return

    file = files[0]              # 默认一个台站一个文件
    row = process_station(file)
    if row is None:
        return
    sta = row[1]

    # 读已有 CSV (保留其它台站行)
    header = ["network", "station", "filename", "distance_km", "t1", "t2", "tmin"]
    rows = []
    if os.path.isfile(OUTPUT_CSV):
        with open(OUTPUT_CSV, "r", newline="", encoding="utf-8-sig") as f:
            rdr = csv.reader(f)
            first = next(rdr, None)
            if first:
                header = first
            rows = [r for r in rdr if any(c.strip() for c in r)]

    # 用新拾取的行替换该台站 (按 station 列匹配)
    updated = False
    new_rows = []
    for r in rows:
        if len(r) >= 2 and r[1] == sta:
            new_rows.append(row)
            updated = True
        else:
            new_rows.append(r)
    if not updated:
        new_rows.append(row)     # 该台站原本不在 CSV 里, 追加

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in new_rows:
            w.writerow(r)

    print("\n完成: 台站 %s 已更新到 %s" % (sta, os.path.abspath(OUTPUT_CSV)))


if __name__ == "__main__":
    if STATION_ONLY:
        pick_single(STATION_ONLY)
    else:
        main()
