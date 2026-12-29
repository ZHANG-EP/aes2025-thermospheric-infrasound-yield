#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :simulate_waveforms.py
# @Description: 复用 eigenray_results/ 里已算好的本征线, 对每个 (台站, 大气, 当量)
#              用 infraga sph wnl_wvfrm 计算波形并合并, 不再重复本征线搜索。
#              组合清单来自 run_eigenray.py 生成的 eigenray_found.csv。
#              输出 simulate/<台站>/<大气时刻>/<当量>/wvfrm.wvfrms.dat
#              用法 (infraga_env 环境, 项目根目录):
#                  conda activate infraga_env
#                  python simulate_waveforms.py
import os
import sys
import csv
import glob
import shutil
import tempfile
import subprocess
import numpy as np
from scipy.interpolate import interp1d
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))

# ==================== 震源 (AES 爆炸) ====================
SRC_LAT = 35.9207
SRC_LON = -87.6583
SRC_ALT = 0.225

# ==================== 输入 ====================
CSV_IN = os.path.join(HERE, "eigenray_found.csv")  # 找到本征线的组合清单
EIG_ROOT = os.path.join(HERE, "eigenray_results")  # 已算好的本征线结果
ATMO_DIR = os.path.join(HERE, "data", "atmo")  # 大气模型目录
# ==================== 当量列表: (名字, 当量 kg TNT) ====================
# 10~1920 吨, 对数均匀 60 个 (四舍五入到整数吨)
YIELD_TONS = [int(round(y)) for y in np.geomspace(10, 1920, 60)]
YIELDS = [("%dt" % y, y * 1000) for y in YIELD_TONS]

# 只处理这些日期的大气模型 (按 atmo 时间戳前 8 位过滤, 即每年的 10 月 10 日,
# 含 11/12/13/14/15 五个时点); 空列表 [] 表示不过滤
ATMO_DATES = ["20211010", "20221010", "20231010", "20241010", "20251010"]

# 只处理这些台站; 空列表 [] 表示全部
STATIONS_ONLY = ["146B", "250A", "COVE", "Q44B"]

# ==================== 波形参数 ====================
Z_GRND = 0.225  # 地面高程(km)
MAX_RNG = 800.0  # 最大传播距离(km)

# ==================== 并行加速 ====================
N_WORKERS = min(64, os.cpu_count() or 12)  # 自动取核数, 封顶 64

RESULT_ROOT = os.path.join(HERE, "simulate")


def read_eigenrays(station, atmo):
    """读本征线列表, 返回 [(incl, az, bounces), ...]; 无文件/无数据返回空列表"""
    arrivals = os.path.join(EIG_ROOT, station, atmo, "eigenray.arrivals.dat")
    rows = []
    if not os.path.isfile(arrivals):
        return rows
    with open(arrivals, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            rows.append((float(p[0]), float(p[1]), int(float(p[2]))))
    return rows


def resolve_atmo_file(atmo):
    """根据大气时刻, 在 data/atmo/ 下找到 .met 文件的【本机】完整路径"""
    matches = glob.glob(os.path.join(ATMO_DIR, "ncpag2s_%s_*.met" % atmo))
    return matches[0] if matches else None


def run_wnl(atmo_file, incl, az, bounces, yield_kg, output_id):
    """对一条本征线跑 wnl_wvfrm, 成功(产出 wvfrm_out.dat)返回 True"""
    cmd = [
        "infraga", "sph", "wnl_wvfrm",
        "--atmo-file", atmo_file.replace("\\", "/"),
        "--src-lat", str(SRC_LAT),
        "--src-lon", str(SRC_LON),
        "--src-alt", str(SRC_ALT),
        "--inclination", str(incl),
        "--azimuth", str(az),
        "--bounces", str(bounces),
        "--wvfrm-yield", str(int(yield_kg)),
        "--expl-type", "chemical",
        "--z-grnd", str(Z_GRND),
        "--max-rng", str(MAX_RNG),
        "--output-id", output_id,
    ]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    ok = os.path.isfile(output_id + ".wvfrm_out.dat")
    if not ok:
        err = (r.stderr or "").strip().replace("\n", " ")
        print("[wnl失败] %s bnc=%s rc=%d: %s" % (os.path.basename(atmo_file), bounces, r.returncode, err[-300:]),
              file=sys.stderr)
    return ok


def merge_wvfrms(wf_files, eig_list, out_file, atmo_file, lat, lon, yield_kg):
    """把多条本征线的 wvfrm_out.dat 合并成 wvfrms.dat (格式同 eig_wvfrm)"""
    wvfrms = []
    t_min, t_max, dt = np.inf, -np.inf, None
    for wf in wf_files:
        if not os.path.isfile(wf):
            continue
        try:
            a = np.loadtxt(wf)
        except Exception:
            continue
        if a.ndim == 1:
            a = a[None, :]
        if a.shape[0] < 2:
            continue
        wvfrms.append(interp1d(a[:, 0], a[:, 1], bounds_error=False, fill_value=0.0, kind="cubic"))
        t_min = min(t_min, float(a[0, 0]))
        t_max = max(t_max, float(a[-1, 0]))
        if dt is None:
            dt = float(a[1, 0] - a[0, 0])

    if not wvfrms or dt is None or dt <= 0:
        return False

    t_vals = np.arange(t_min, t_max, dt)

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("# 'infraga sph eig_wvfrm' waveform results\n#\n")
        f.write("#\tprofile: %s\n" % atmo_file)
        f.write("#\tsource location (lat, lon, alt): %s, %s, %s\n" % (SRC_LAT, SRC_LON, SRC_ALT))
        f.write("#\treceiver location (lat, lon, alt): %s, %s, 0.0\n" % (lat, lon))
        f.write("#\tground elevation: %s\n" % Z_GRND)
        f.write("#\trange max: %s\n" % MAX_RNG)
        f.write("#\twaveform source yield: %s\n" % yield_kg)
        f.write("#\n# Eigenray arrivals:\n")
        f.write("# incl [deg]\taz [deg]\tn_b\n")
        for (incl, az, bn) in eig_list:
            f.write("# %s\t%s\t%s\n" % (incl, az, bn))
        f.write("#\n# t [s]\tp1 [Pa]\tp2 [Pa] ...\n")
        for t in t_vals:
            f.write("%.8g" % t)
            for wf in wvfrms:
                f.write("\t%.8g" % float(wf(t)))
            f.write("\n")
    return True


def run_one(args):
    """跑一个 (台站, 大气, 当量): 复用本征线, 只算波形"""
    station, lat, lon, atmo, atmo_file, eig_list, yname, ykg = args
    out_dir = os.path.join(RESULT_ROOT, station, atmo, yname)
    wvfrms_file = os.path.join(out_dir, "wvfrm.wvfrms.dat")

    # 断点续跑
    if os.path.isfile(wvfrms_file):
        return station, atmo, yname, "skip"

    if not eig_list:
        return station, atmo, yname, "noeig"

    os.makedirs(out_dir, exist_ok=True)

    tmp = tempfile.mkdtemp(prefix="wvfrm_")
    try:
        base = tmp.replace("\\", "/")
        wf_files = []
        ok = 0
        for i, (incl, az, bn) in enumerate(eig_list):
            oid = "%s/eig%d" % (base, i)
            if run_wnl(atmo_file, incl, az, bn, ykg, oid):
                wf_files.append(oid + ".wvfrm_out.dat")
                ok += 1

        if ok == 0:
            return station, atmo, yname, "fail"

        if merge_wvfrms(wf_files, eig_list, wvfrms_file, atmo_file, lat, lon, ykg):
            return station, atmo, yname, "done"
        return station, atmo, yname, "fail"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    if not os.path.isfile(CSV_IN):
        print("找不到 %s。请先运行 run_eigenray.py 生成该文件。" % CSV_IN)
        return

    combos = []
    with open(CSV_IN, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r.get("n_eig", 0)) > 0:
                combos.append(r)

    if not combos:
        print("%s 为空（没有找到本征线的组合）。" % CSV_IN)
        return

    tasks = []
    for r in combos:
        # 只处理指定台站
        if STATIONS_ONLY and r["name"] not in STATIONS_ONLY:
            continue
        # 从 atmo_file 文件名反推大气时刻, 不直接信 CSV 的 atmo 列:
        # atmo 是 14 位数字, 被 Excel 打开会变科学计数法而丢失精度
        atmo = os.path.basename(r["atmo_file"]).split("_")[1]
        if ATMO_DATES and not any(atmo.startswith(d) for d in ATMO_DATES):   # 只处理指定日期
            continue
        # 大气文件按【本机】路径重新解析, 不依赖 CSV 里记录的绝对路径
        # (项目拷到别的机器/盘符后, 旧绝对路径会失效导致每条都 fail)
        atmo_file = resolve_atmo_file(atmo)
        if atmo_file is None:
            print("警告: 找不到大气文件 ncpag2s_%s_*.met" % atmo, file=sys.stderr)
            continue
        eig_list = read_eigenrays(r["name"], atmo)
        if not eig_list:
            continue
        for (yname, ykg) in YIELDS:
            tasks.append((r["name"], r["lat"], r["lon"], atmo,
                          atmo_file, eig_list, yname, ykg))

    print("组合数: %d, 当量数: %d, 总任务数: %d, 并行进程数: %d"
          % (len(combos), len(YIELDS), len(tasks), N_WORKERS))

    n = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futures):
            sta, atmo, yname, status = fut.result()
            n += 1
            print("(%d/%d) %s | %s | %s | %s" % (n, len(tasks), sta, atmo, yname, status))

    print("\n完成。结果在 %s" % RESULT_ROOT)


if __name__ == "__main__":
    main()
