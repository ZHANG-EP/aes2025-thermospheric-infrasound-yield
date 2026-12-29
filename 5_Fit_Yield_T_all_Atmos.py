#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :fit_all_atmos.py
# @Time      :2026/12/2
# @Author    :ZHANG Yun in Rocket Force of University
# @Description: 批量拟合 simulate/ 下所有 picked_times.csv 的 T = t2 - t1 vs Yield 关系,
#               并把结果(系数 + cel_obs + 各本征线 cel_pred) 汇总成一个 CSV 存到 simulate/。
#               拟合函数: T = A * W^B + C   (幂律 + 常数项)
#               cel_obs = 观测波形视速度 = distance_km / tmin  (来自 data/picked_times.csv)
#               cel_pred_k = 本征线视速度 (eigenray.arrivals.dat 的 cel 列),
#                            按透射系数从大到小排序(主导本征线在前),
#                            不足 max_n 条的剩余列写成空。
# @input     : simulate/<台站>/<大气>/picked_times.csv
#              eigenray_results/<台站>/<大气>/eigenray.arrivals.dat
#              data/picked_times.csv
# @output    : simulate/fit_results.csv
import os
import csv
import glob
import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_ROOT = os.path.join(HERE, "simulate")
EIG_ROOT = os.path.join(HERE, "eigenray_results")
OBS_CSV = os.path.join(HERE, "data", "picked_times.csv")
OUT_CSV = os.path.join(HERE, "simulate", "fit_results.csv")


def load_picks(csv_file):
    """读 picked_times.csv, 返回 (yield, T=t2-t1) 数组 (只保留 t1,t2 都有效的行)。"""
    yields, Ts = [], []
    with open(csv_file, "r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                w = float(row["yield"].rstrip("t"))
                t1 = float(row["t1"])
                t2 = float(row["t2"])
            except (ValueError, KeyError):
                continue
            yields.append(w)
            Ts.append(t2 - t1)
    return np.asarray(yields), np.asarray(Ts)


def fit_power_offset(w, q):
    """拟合 q = A * w^B + C (幂律 + 常数项), 返回 (A, B, C, r2)。

    先用纯幂律(对数线性)得到初值, 夹进边界后做约束拟合(A>0, B∈(0,1], C>=0),
    拟合失败时退化为纯幂律(C=0)。
    """
    def model(W, A, B, C):
        return A * W ** B + C

    B0, lnA0 = np.polyfit(np.log(w), np.log(q), 1)
    A0 = float(np.clip(np.exp(lnA0), 1e-6, 1e4))
    B0 = float(np.clip(B0, 0.01, 1.0))
    lb = [1e-6, 0.01, 0.0]
    ub = [1e4, 1.0, 1e2]

    try:
        (A, B, C), _ = curve_fit(model, w, q, p0=[A0, B0, 0.5],
                                 bounds=(lb, ub), maxfev=10000)
    except Exception:
        A, B, C = A0, B0, 0.0            # 退化到纯幂律

    pred = model(w, A, B, C)
    ss_res = np.sum((q - pred) ** 2)
    ss_tot = np.sum((q - q.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return A, B, C, r2


def read_eigenray_cels(arrivals_file):
    """读 eigenray.arrivals.dat, 返回按透射系数从大到小排序的 cel 列表 (km/s)。

    列(以 # 开头的是注释, 数据为制表/空格分隔):
      0 incl  1 az  2 n_b  3 lat_0  4 lon_0  5 time  6 cel  7 turning_ht  8 incl  9 baz  10 trans  11 abs
    """
    rows = []
    if not os.path.isfile(arrivals_file):
        return []
    with open(arrivals_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 11:
                continue
            try:
                cel = float(parts[6])
                trans = float(parts[10])
            except ValueError:
                continue
            rows.append((trans, cel))
    rows.sort(key=lambda x: -x[0])          # 透射系数降序: 主导本征线在前
    return [c for _, c in rows]


def load_observed(csv_file):
    """读 data/picked_times.csv, 返回 {台站: (distance_km, tmin)}。"""
    obs = {}
    if not os.path.isfile(csv_file):
        return obs
    with open(csv_file, "r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sta = row.get("station", "").strip()
            if not sta:
                continue
            try:
                dist = float(row["distance_km"])
                tmin = float(row["tmin"])
            except (ValueError, KeyError):
                continue
            obs[sta] = (dist, tmin)
    return obs


def main():
    obs = load_observed(OBS_CSV)

    # 收集所有 (台站, 大气) 组合
    combos = []
    for station in sorted(os.listdir(SIM_ROOT)):
        station_dir = os.path.join(SIM_ROOT, station)
        if not os.path.isdir(station_dir):
            continue
        for atmo in sorted(os.listdir(station_dir)):
            picks = os.path.join(station_dir, atmo, "picked_times.csv")
            if os.path.isfile(picks):
                combos.append((station, atmo, picks))

    if not combos:
        print("simulate/ 下没有找到 picked_times.csv")
        return

    # 逐组合拟合, 先存进内存 (顺便统计最多几条本征线)
    rows = []           # 每项: [station, atmo, A, B, C, r2, n, cel_obs, [cel_pred...]]
    max_n = 0
    n_fit = 0
    for station, atmo, picks in combos:
        w, T = load_picks(picks)
        cels = read_eigenray_cels(os.path.join(EIG_ROOT, station, atmo, "eigenray.arrivals.dat"))
        max_n = max(max_n, len(cels))

        # cel_obs (观测视速度)
        if station in obs:
            dist, tmin = obs[station]
            cel_obs = dist / tmin
        else:
            cel_obs = ""

        # 拟合 T = A * W^B + C (至少 3 个点)
        if w.size >= 3:
            A, B, C, r2 = fit_power_offset(w, T)
            n_fit += 1
        else:
            A = B = C = r2 = ""

        rows.append([station, atmo, A, B, C, r2, w.size, cel_obs, cels])

    # 写 CSV: 列 = 固定列 + cel_pred_1..cel_pred_max_n
    fieldnames = ["station", "atmo", "coef_A", "coef_B", "coef_C", "coefs", "r2", "n_points", "cel_obs"]
    for k in range(1, max_n + 1):
        fieldnames.append("cel_pred_%d" % k)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(fieldnames)
        for station, atmo, A, B, C, r2, n, cel_obs, cels in rows:
            # 合并系数成一列字符串, 便于查看/复制
            if isinstance(A, str):
                coefs = ""                          # 拟合失败
            else:
                coefs = "A=%.6f,B=%.6f,C=%.6f" % (A, B, C)
            preds = cels + [""] * (max_n - len(cels))   # 不足的补空
            w_csv.writerow([station, atmo, A, B, C, coefs, r2, n, cel_obs] + preds)

    print("完成: 共 %d 个组合, 成功拟合 %d 个, 最多本征线 %d 条" % (len(combos), n_fit, max_n))
    print("输出: %s" % os.path.abspath(OUT_CSV))


if __name__ == "__main__":
    main()
