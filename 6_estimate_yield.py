#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :estimate_yield.py
# @Time      :2026/12/2
# @Author    :ZHANG Yun in Rocket Force of University
# @Description: 用观测波形周期 T_obs = t2 - t1 (data/picked_times.csv) 和
#               拟合系数 (simulate/fit_results.csv) 反解当量 W。
#               拟合函数: T = A * W^B + C, 反解:
#                   W = ((T_obs - C) / A)^(1/B)
#               观测周期不高于地板 C 时记 no_solution, 反解的 W 不在 [W_MIN,W_MAX] 内记 out_of_range。
# @input     : data/picked_times.csv  (t1, t2)
#              simulate/fit_results.csv  (coef_A, coef_B, coef_C, r2)
# @output    : result/Estimate_Yield.csv
import os
import csv
# N47A Q51A  S44A Y45B不搞了


HERE = os.path.dirname(os.path.abspath(__file__))
OBS_CSV = os.path.join(HERE, "data", "picked_times.csv")
FIT_CSV = os.path.join(HERE, "simulate", "fit_results.csv")
RESULT_DIR = os.path.join(HERE, "result")
OUT_CSV = os.path.join(RESULT_DIR, "Estimate_Yield.csv")

W_MIN = 1.0      # 当量有效下限 (吨), 允许略低于拟合下限 10t 的外推
W_MAX = 2000.0   # 当量有效上限 (吨)


def solve_yield(A, B, C, T_obs, wmin=W_MIN, wmax=W_MAX):
    """反解 T = A * W^B + C, 求 W(吨)。

    返回 (W_est, status):
      W_est  : ((T_obs - C)/A)^(1/B)
      status : 'ok' / 'no_solution' / 'out_of_range'
    """
    if T_obs <= C:
        return None, "no_solution"          # 观测周期不高于地板 C, 无解
    try:
        W = ((T_obs - C) / A) ** (1.0 / B)
    except (ValueError, ZeroDivisionError):
        return None, "no_solution"
    if wmin <= W <= wmax:
        return W, "ok"
    return None, "out_of_range"


def load_observed(csv_file):
    """读 data/picked_times.csv, 返回 {台站: T_obs = t2 - t1}。"""
    obs = {}
    with open(csv_file, "r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sta = row.get("station", "").strip()
            if not sta:
                continue
            try:
                t1 = float(row["t1"])
                t2 = float(row["t2"])
            except (ValueError, KeyError):
                continue
            obs[sta] = t2 - t1
    return obs


def main():
    obs = load_observed(OBS_CSV)
    if not obs:
        print("data/picked_times.csv 里没有 t1/t2 数据。")
        return

    with open(FIT_CSV, "r", newline="", encoding="utf-8-sig") as f:
        fit_rows = list(csv.DictReader(f))
    if not fit_rows:
        print("simulate/fit_results.csv 为空。")
        return

    os.makedirs(RESULT_DIR, exist_ok=True)
    n_ok = n_nosol = n_out = 0
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["station", "atmo", "T_obs", "W_est", "status", "r2", "cel_obs", "cel_pred"])
        for r in fit_rows:
            sta = r.get("station", "").strip()
            atmo = r.get("atmo", "").strip()
            if sta not in obs:
                continue
            try:
                A = float(r["coef_A"])
                B = float(r["coef_B"])
                C = float(r["coef_C"])
                r2 = r.get("r2", "")
            except (ValueError, KeyError):
                continue

            # 观测视速度 = cel_obs; 本征线视速度 = cel_pred_1 (主导本征线)
            cel_obs = r.get("cel_obs", "").strip()
            cel_pred = r.get("cel_pred_1", "").strip()
            try:
                cel_obs = "%.4f" % float(cel_obs) if cel_obs else ""
            except ValueError:
                cel_obs = ""
            try:
                cel_pred = "%.4f" % float(cel_pred) if cel_pred else ""
            except ValueError:
                cel_pred = ""

            T_obs = obs[sta]
            W_est, status = solve_yield(A, B, C, T_obs)
            if status == "ok":
                n_ok += 1
            elif status == "no_solution":
                n_nosol += 1
            else:
                n_out += 1

            w.writerow([sta, "\t" + atmo, "%.3f" % T_obs,
                        "" if W_est is None else "%.3f" % W_est,
                        status, r2, cel_obs, cel_pred])

    print("完成: 共 %d 行, ok=%d, no_solution=%d, out_of_range=%d"
          % (len(fit_rows), n_ok, n_nosol, n_out))
    print("输出: %s" % os.path.abspath(OUT_CSV))


if __name__ == "__main__":
    main()
