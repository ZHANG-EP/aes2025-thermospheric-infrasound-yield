#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :auto_pick.py
# @Time      :2026/12/1
# @Author    :ZHANG Yun in Rocket Force of University
# @Description: 批量自动拾取所有模拟波形的 t1/t2/tmin, 存到每个大气模型文件夹下。
#               拾取定义:
#                 tmin = 总压力最小值的时刻(波谷/负峰)
#                 t2   = 波谷之后总压力最大值的时刻(正峰)
#                 t1   = 第一个峰: 波谷之前总压力最大值的时刻(首个正峰)
#               只拾取当量 >= MIN_YIELD (默认 3.0t), 更小的当量跳过。
#               FORCE_OVERWRITE=True 时重新拾取已有 CSV(更新 t1); False 时跳过已有(断点续跑)。
# @input     : simulate/<台站>/<大气>/<当量>/wvfrm.wvfrms.dat
# @output    : simulate/<台站>/<大气>/picked_times.csv  (列: yield,t1,t2,tmin)
import os
import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_ROOT = os.path.join(HERE, "simulate")

MIN_YIELD = 4.0         # 只拾取当量 >= 该值(吨); 更小的当量跳过
FORCE_OVERWRITE = True  # True=重新拾取已有 CSV(更新 t1); False=跳过已有 CSV(断点续跑)
PROGRESS_EVERY = 200    # 每处理多少个文件夹打印一次进度
N_WORKERS = min(64, os.cpu_count() or 1)   # 并行进程数
WAVEFILE = "wvfrm.wvfrms.dat"
OUT_CSV = "picked_times.csv"


def read_waveform(wvfrms_file):
    """读模拟波形, 返回 (时间 t, 总压力 p)"""
    data = np.loadtxt(wvfrms_file)
    if data.ndim == 1:
        data = data[None, :]
    t = data[:, 0]
    p = data[:, 1:].sum(axis=1)
    return t, p


def auto_pick(t, p):
    """自动拾取, 返回 (t1, tmin, t2)。

    tmin = 总压力最小值的时刻(波谷/负峰)
    t2   = 波谷之后总压力最大值的时刻(正峰)
    t1   = 第一个峰: 波谷之前总压力最大值的时刻(首个正峰)
    """
    imin = int(np.argmin(p))                      # 波谷 (tmin)
    imax = imin + int(np.argmax(p[imin:]))        # 波谷之后的正峰 (t2)
    i1 = int(np.argmax(p[:imin])) if imin > 0 else 0   # 第一个峰 (t1)
    return t[i1], t[imin], t[imax]


def yield_sort_key(name):
    """按当量数值排序, '0.5t' -> 0.5, '10.0t' -> 10.0"""
    try:
        return float(name.rstrip("t"))
    except ValueError:
        return float("inf")


def pick_folder(atmo_dir):
    """拾取一个大气模型文件夹下所有当量波形, 返回 [(当量, t1, t2, tmin), ...]"""
    rows = []
    for yname in sorted(os.listdir(atmo_dir), key=yield_sort_key):
        if yield_sort_key(yname) < MIN_YIELD:   # 只拾取 >= MIN_YIELD 的当量
            continue
        wf = os.path.join(atmo_dir, yname, WAVEFILE)
        if not os.path.isfile(wf):
            continue
        try:
            t, p = read_waveform(wf)
            t1, tmin, t2 = auto_pick(t, p)
        except Exception:
            continue
        rows.append((yname, t1, t2, tmin))
    return rows


def process_one(atmo_dir):
    """处理一个大气模型文件夹: 拾取并写 CSV, 返回状态 'done' / 'skip' / 'empty'。"""
    out = os.path.join(atmo_dir, OUT_CSV)
    if os.path.isfile(out) and not FORCE_OVERWRITE:
        return "skip"
    rows = pick_folder(atmo_dir)
    if not rows:
        return "empty"
    # 先写临时文件再原子替换, 中途出错不破坏已有 CSV
    tmp = out + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["yield", "t1", "t2", "tmin"])
        for yname, t1, t2, tmin in rows:
            w.writerow([yname, "%.3f" % t1, "%.3f" % t2, "%.3f" % tmin])
    os.replace(tmp, out)
    return "done"


def main():
    # 收集所有 (台站, 大气) 组合
    combos = []
    for station in sorted(os.listdir(RESULT_ROOT)):
        station_dir = os.path.join(RESULT_ROOT, station)
        if not os.path.isdir(station_dir):
            continue
        for atmo in sorted(os.listdir(station_dir)):
            atmo_dir = os.path.join(station_dir, atmo)
            if os.path.isdir(atmo_dir):
                combos.append((station, atmo, atmo_dir))

    total = len(combos)
    print("任务数: %d, 并行进程数: %d" % (total, N_WORKERS))

    n_done = n_skip = n_empty = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(process_one, atmo_dir): (station, atmo)
                   for (station, atmo, atmo_dir) in combos}
        for i, fut in enumerate(as_completed(futures), 1):
            station, atmo = futures[fut]
            try:
                status = fut.result()
            except Exception as e:
                status = "empty"
                print("  [错误] %s | %s | %s" % (station, atmo, e))
            if status == "done":
                n_done += 1
            elif status == "skip":
                n_skip += 1
            else:
                n_empty += 1
            if i % PROGRESS_EVERY == 0 or i == total:
                print("[%d/%d] done=%d skip=%d empty=%d" % (i, total, n_done, n_skip, n_empty))

    print("\n完成: 自动拾取 %d 个大气模型文件夹, 跳过 %d 个(已存在), 空 %d 个"
          % (n_done, n_skip, n_empty))


if __name__ == "__main__":
    main()
