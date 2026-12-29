#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :run_eigenray.py
# @Description: 用 infraGA 跑本征线(eigenray), 遍历 data/atmo/ 下所有大气模型(约1000个),
#              对指定台站跑, 支持多进程并行加速 + 断点续跑。
#              结果按 eigenray_results/<台站>/<大气时刻>/ 存放。
#              用法 (infraga_env 环境, 项目根目录):
#                  conda activate infraga_env
#                  python run_eigenray.py
import os
import sys
import csv
import glob
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))

# ==================== 震源 (AES 爆炸) ====================
SRC_LAT = 35.9207
SRC_LON = -87.6583
SRC_ALT = 0.225

# ==================== 台站列表: (台站名, 纬度, 经度) ====================
STATIONS = [
    ("COVE", 35.7759, -91.8258),
    ("146B", 32.6368, -89.0573),
    ("250A", 31.9778, -86.2677),
    ("N47A", 40.8801, -85.6942),
    ("Q44B", 38.9033, -89.0169),
    ("Q51A", 39.0260, -83.3456),
    ("S44A", 37.6936, -89.2551),
    ("Y45B", 33.8656, -89.5431),
]

# ==================== 大气模型: 自动读取所有 .met ====================
ATMO_DIR = os.path.join(HERE, "data", "atmo")
ATMO_FILES = sorted(glob.glob(os.path.join(ATMO_DIR, "*.met")))


def extract_atmo_name(fname):
    """从文件名提取大气时刻: ncpag2s_YYYYMMDDHHMMSS_+... -> YYYYMMDDHHMMSS"""
    return os.path.basename(fname).split("_")[1]


# 可选: 只跑指定大气时刻 (YYYYMMDDHHMMSS); 留空 [] 表示跑全部
ATMO_TIMES = []
if ATMO_TIMES:
    ATMO_FILES = [f for f in ATMO_FILES if extract_atmo_name(f) in ATMO_TIMES]

# ==================== 本征线搜索参数 ====================
BNC_MAX = 3  # 最大地面反射次数 (0,1,2 都搜)
INCL_MIN = 0.5  # 最小发射仰角(相对水平, 度)
INCL_MAX = 60.0  # 最大发射仰角(度)
Z_GRND = 0.225  # 地面高程(km)
MAX_RNG = 800.0  # 最大传播距离(km)
TOLERANCE = 0.1  # 本征线命中台站的阈值(km)
VERBOSE = False  # 批量跑时关掉详细输出

# ==================== 并行加速 ====================
N_WORKERS = 12  # 同时跑的进程数 (改成 os.cpu_count() 用满所有核)

RESULT_ROOT = os.path.join(HERE, "eigenray_results")
CSV_OUT = os.path.join(HERE, "eigenray_found.csv")


def count_eigenrays(arrivals_file):
    """统计 arrivals.dat 里的本征线数据行数(非 # 注释行); 文件不存在返回 0"""
    if not os.path.isfile(arrivals_file):
        return 0
    cnt = 0
    with open(arrivals_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                cnt += 1
    return cnt


def run_eigenray(args):
    """跑一个 (台站, 大气) 的本征线, 返回结果字典(含本征线条数 n_eig)"""
    station_name, station_lat, station_lon, atmo_file, atmo_name = args
    out_dir = os.path.join(RESULT_ROOT, station_name, atmo_name)
    arrivals_file = os.path.join(out_dir, "eigenray.arrivals.dat")

    # 断点续跑: 已跑过则直接复用已有结果
    if not os.path.isfile(arrivals_file):
        os.makedirs(out_dir, exist_ok=True)
        output_id = os.path.join(out_dir, "eigenray").replace("\\", "/")

        cmd = [
            "infraga", "sph", "eigenray",
            "--atmo-file", atmo_file.replace("\\", "/"),
            "--src-lat", str(SRC_LAT),
            "--src-lon", str(SRC_LON),
            "--src-alt", str(SRC_ALT),
            "--rcvr-lat", str(station_lat),
            "--rcvr-lon", str(station_lon),
            "--bnc-max", str(BNC_MAX),
            "--incl-min", str(INCL_MIN),
            "--incl-max", str(INCL_MAX),
            "--z-grnd", str(Z_GRND),
            "--max-rng", str(MAX_RNG),
            "--tolerance", str(TOLERANCE),
            "--output-id", output_id,
            "--verbose", str(VERBOSE),
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print("警告: infraga 返回码 %d -> %s | %s" % (r.returncode, station_name, atmo_name),
                  file=sys.stderr)

    n_eig = count_eigenrays(arrivals_file)

    return {
        "name": station_name,
        "lat": station_lat,
        "lon": station_lon,
        "atmo": atmo_name,
        "atmo_file": atmo_file,
        "n_eig": n_eig,
    }


def write_csv(rows):
    """把找到本征线的情况写进 CSV, 供 simulate_waveforms.py 只跑这些组合"""
    fieldnames = ["name", "lat", "lon", "atmo", "atmo_file", "n_eig"]
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main():
    files = ATMO_FILES
    tasks = [(sta, lat, lon, atmo_file, extract_atmo_name(atmo_file))
             for (sta, lat, lon) in STATIONS for atmo_file in files]

    print("任务数: %d, 并行进程数: %d" % (len(tasks), N_WORKERS))

    results = []
    n = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(run_eigenray, t): t for t in tasks}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            n += 1
            print("(%d/%d) %s | %s | %d 条本征线" % (n, len(tasks), res["name"], res["atmo"], res["n_eig"]))

    found = [r for r in results if r["n_eig"] > 0]
    found.sort(key=lambda r: (r["name"], r["atmo"]))
    write_csv(found)

    print("\n完成。共 %d 个任务, 找到本征线的 %d 个 (写入 %s)" % (len(tasks), len(found), CSV_OUT))
    print("结果在 %s" % RESULT_ROOT)


if __name__ == "__main__":
    main()
