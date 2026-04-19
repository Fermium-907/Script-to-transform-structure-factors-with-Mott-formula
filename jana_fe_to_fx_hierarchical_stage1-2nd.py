#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

HKL = Tuple[int, int, int]


def parse_structure(path: Path) -> dict:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    result = {"cell": None, "space_group": None, "atoms": []}
    i = 0
    while i < len(lines):
        token = lines[i].upper()
        if token == "CELL":
            i += 1
            parts = lines[i].split()
            result["cell"] = tuple(float(x) for x in parts)
        elif token == "SPACE_GROUP":
            i += 1
            result["space_group"] = lines[i]
        elif token == "ATOMS":
            i += 1
            if i < len(lines) and lines[i].lower().startswith("element"):
                i += 1
            while i < len(lines) and lines[i].upper() not in {"CELL", "SPACE_GROUP", "ATOMS"}:
                result["atoms"].append(lines[i].split())
                i += 1
            continue
        i += 1
    if result["cell"] is None:
        raise ValueError("Missing CELL block.")
    if result["space_group"] is None:
        raise ValueError("Missing SPACE_GROUP block.")
    if not result["atoms"]:
        raise ValueError("Missing ATOMS block.")
    return result


def parse_fe_exp(path: Path):
    data, order = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        hkl = (int(p[0]), int(p[1]), int(p[2]))
        data[hkl] = (float(p[3]), float(p[4]))
        order.append(hkl)
    return data, order


def parse_ie_exp(path: Path):
    data, order = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        hkl = (int(p[0]), int(p[1]), int(p[2]))
        data[hkl] = (float(p[3]), float(p[4]))
        order.append(hkl)
    return data, order


def parse_complex_reflections(path: Path):
    data, order = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        hkl = (int(p[0]), int(p[1]), int(p[2]))
        data[hkl] = complex(float(p[3]), float(p[4]))
        order.append(hkl)
    return data, order


def reciprocal_metric_tensor(cell):
    a, b, c, alpha_deg, beta_deg, gamma_deg = cell
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    G = np.array([
        [a * a, a * b * cg, a * c * cb],
        [a * b * cg, b * b, b * c * ca],
        [a * c * cb, b * c * ca, c * c],
    ], dtype=float)
    if abs(float(np.linalg.det(G))) < 1e-20:
        raise ValueError("Cell metric tensor is singular.")
    return np.linalg.inv(G)


def subset_r(obs_abs, calc_abs, mask):
    o = obs_abs[mask]
    c = calc_abs[mask]
    den = np.sum(o)
    if den <= 0:
        return float("inf")
    return float(np.sum(np.abs(o - c)) / den)


def subset_wr(obs_abs, sig_abs, calc_abs, mask, sigma_floor):
    o = obs_abs[mask]
    s = np.maximum(sig_abs[mask], sigma_floor)
    c = calc_abs[mask]
    w = 1.0 / (s * s)
    den = np.sum(w * (o ** 2))
    if den <= 0:
        return float("inf")
    return float(math.sqrt(np.sum(w * (o - c) ** 2) / den))


def build_arrays(common, fe_exp, ie_exp, fe_th, fx_th, gstar, c_mb, sigma_floor):
    hkl_arr = np.array(common, dtype=int)
    Fexp = np.array([fe_exp[h][0] for h in common], dtype=float)
    sF = np.array([max(fe_exp[h][1], sigma_floor) for h in common], dtype=float)
    Ie = np.array([ie_exp[h][0] for h in common], dtype=float)
    sIe = np.array([ie_exp[h][1] for h in common], dtype=float)
    obs_mask = Ie > 3.0 * sIe

    Feth_c = np.array([fe_th[h] for h in common], dtype=complex)
    Fxth_c = np.array([fx_th[h] for h in common], dtype=complex)
    Feth = np.abs(Feth_c)
    Fxth = np.abs(Fxth_c)

    V = hkl_arr.astype(float)
    g2 = np.einsum("ni,ij,nj->n", V, gstar, V)
    phase_diff = np.angle(Feth_c) - np.angle(Fxth_c)
    S = -(g2 / c_mb) * np.cos(phase_diff)

    delta = Fexp - Feth
    P = S * delta
    Q = delta

    Robs_Fe = subset_r(Fexp, Feth, obs_mask)
    Rall_Fe = subset_r(Fexp, Feth, np.ones_like(obs_mask, dtype=bool))
    wRobs_Fe = subset_wr(Fexp, sF, Feth, obs_mask, sigma_floor)
    wRall_Fe = subset_wr(Fexp, sF, Feth, np.ones_like(obs_mask, dtype=bool), sigma_floor)

    return {
        "hkl_arr": hkl_arr,
        "Fexp": Fexp,
        "sF": sF,
        "Ie": Ie,
        "sIe": sIe,
        "obs_mask": obs_mask,
        "Feth": Feth,
        "Fxth": Fxth,
        "g2": g2,
        "S": S,
        "P": P,
        "Q": Q,
        "Robs_Fe": Robs_Fe,
        "Rall_Fe": Rall_Fe,
        "wRobs_Fe": wRobs_Fe,
        "wRall_Fe": wRall_Fe,
    }


def evaluate_ab(params, arrs, sigma_floor, weak_wr_weight):
    a = params[:, 0][:, None]
    b = params[:, 1][:, None]
    fx_stage1 = np.maximum(arrs["Fxth"][None, :] + a * arrs["P"][None, :] + b * arrs["Q"][None, :], sigma_floor)

    obs_mask = arrs["obs_mask"]
    all_mask = np.ones_like(obs_mask, dtype=bool)

    robs = np.array([subset_r(row, arrs["Fxth"], obs_mask) for row in fx_stage1])
    rall = np.array([subset_r(row, arrs["Fxth"], all_mask) for row in fx_stage1])

    fexp_row = arrs["Fexp"][None, :]
    sf_row = arrs["sF"][None, :]
    sigma_scaled = np.maximum(fx_stage1 * sf_row / np.maximum(fexp_row, sigma_floor), sigma_floor)
    sigma_base = np.where(fexp_row == 0.0, np.maximum(sf_row, sigma_floor), sigma_scaled)
    wrobs = np.array([subset_wr(fx_stage1[i], sigma_base[i], arrs["Fxth"], obs_mask, sigma_floor) for i in range(len(params))])
    wrall = np.array([subset_wr(fx_stage1[i], sigma_base[i], arrs["Fxth"], all_mask, sigma_floor) for i in range(len(params))])

    # Hierarchical objective:
    # primary: Robs/Rall
    # weak constraints: wRobs/wRall
    obj_primary = (
        ((robs - arrs["Robs_Fe"]) / max(arrs["Robs_Fe"], 1e-12)) ** 2
        + ((rall - arrs["Rall_Fe"]) / max(arrs["Rall_Fe"], 1e-12)) ** 2
    )
    obj_weak = (
        ((wrobs - arrs["wRobs_Fe"]) / max(arrs["wRobs_Fe"], 1e-12)) ** 2
        + ((wrall - arrs["wRall_Fe"]) / max(arrs["wRall_Fe"], 1e-12)) ** 2
    )
    obj = obj_primary + weak_wr_weight * obj_weak
    return obj, robs, rall, wrobs, wrall, fx_stage1, sigma_base


def optimize_ab(arrs, sigma_floor, seed, n_random, n_local, weak_wr_weight):
    rng = np.random.default_rng(seed)
    seed_params = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
    ], dtype=float)
    rand_params = np.column_stack([
        rng.uniform(-5.0, 5.0, size=n_random),
        rng.uniform(-20.0, 20.0, size=n_random),
    ])
    params = np.vstack([seed_params, rand_params])

    obj, robs, rall, wrobs, wrall, fx_stage1, sigma_base = evaluate_ab(params, arrs, sigma_floor, weak_wr_weight)
    idx = int(np.argmin(obj))
    best = params[idx].copy()
    best_val = float(obj[idx])
    best_metrics = (
        float(robs[idx]), float(rall[idx]),
        float(wrobs[idx]), float(wrall[idx]),
        fx_stage1[idx].copy(), sigma_base[idx].copy()
    )

    scales = [
        np.array([2.5, 4.0]),
        np.array([1.0, 1.5]),
        np.array([0.4, 0.6]),
        np.array([0.15, 0.25]),
        np.array([0.06, 0.10]),
    ]
    for scale in scales:
        local = best + rng.normal(0.0, 1.0, size=(n_local, 2)) * scale[None, :]
        obj, robs, rall, wrobs, wrall, fx_stage1, sigma_base = evaluate_ab(local, arrs, sigma_floor, weak_wr_weight)
        idx = int(np.argmin(obj))
        if float(obj[idx]) < best_val:
            best = local[idx].copy()
            best_val = float(obj[idx])
            best_metrics = (
                float(robs[idx]), float(rall[idx]),
                float(wrobs[idx]), float(wrall[idx]),
                fx_stage1[idx].copy(), sigma_base[idx].copy()
            )
    return best, best_val, best_metrics


def main():
    parser = argparse.ArgumentParser(description="Hierarchical fit: keep Robs/Rall close, use wRobs/wRall as weak constraints in Fx_stage1.")
    parser.add_argument("--structure", required=True)
    parser.add_argument("--fe-exp", required=True)
    parser.add_argument("--ie-exp", required=True)
    parser.add_argument("--fe-th", required=True)
    parser.add_argument("--fx-th", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cmb", type=float, default=0.0957347)
    parser.add_argument("--sigma-floor", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-random", type=int, default=20000)
    parser.add_argument("--n-local", type=int, default=8000)
    parser.add_argument("--weak-wr-weight", type=float, default=0.1)
    args = parser.parse_args()

    structure = parse_structure(Path(args.structure))
    gstar = reciprocal_metric_tensor(structure["cell"])

    fe_exp, _ = parse_fe_exp(Path(args.fe_exp))
    ie_exp, _ = parse_ie_exp(Path(args.ie_exp))
    fe_th, _ = parse_complex_reflections(Path(args.fe_th))
    fx_th, fx_order = parse_complex_reflections(Path(args.fx_th))

    common = [hkl for hkl in fx_order if hkl in fe_exp and hkl in ie_exp and hkl in fe_th]
    if not common:
        raise ValueError("No common reflections found among Fe_exp, Ie_exp, Fe_th, and Fx_th.")

    arrs = build_arrays(common, fe_exp, ie_exp, fe_th, fx_th, gstar, args.cmb, args.sigma_floor)
    best_ab, best_val, metrics = optimize_ab(
        arrs=arrs,
        sigma_floor=args.sigma_floor,
        seed=args.seed,
        n_random=args.n_random,
        n_local=args.n_local,
        weak_wr_weight=args.weak_wr_weight,
    )
    robs_fx, rall_fx, wrobs_fx, wrall_fx, fx_stage1, sigma_fx = metrics

    idx_map = {hkl: i for i, hkl in enumerate(common)}
    rows = []
    for hkl in fx_order:
        if hkl not in idx_map:
            continue
        i = idx_map[hkl]
        rows.append({
            "h": hkl[0], "k": hkl[1], "l": hkl[2],
            "Fx_obs_abs": fx_stage1[i],
            "Sigma_Fx": sigma_fx[i],
            "Fe_exp_abs": arrs["Fexp"][i],
            "Sigma_Fe": arrs["sF"][i],
            "Ie": arrs["Ie"][i],
            "Sigma_Ie": arrs["sIe"][i],
            "ObsFlag": int(arrs["obs_mask"][i]),
            "Fe_th_abs": arrs["Feth"][i],
            "Fx_th_abs": arrs["Fxth"][i],
            "g2": arrs["g2"][i],
            "S": arrs["S"][i],
            "P": arrs["P"][i],
            "Q": arrs["Q"][i],
        })

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    csv_path = out_path.with_suffix(".csv")
    report_path = out_path.with_suffix(out_path.suffix + ".report.txt")

    with out_path.open("w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            f.write(
                f"{int(r['h']):4d}{int(r['k']):4d}{int(r['l']):4d}"
                f"{r['Fx_obs_abs']:14.4f}{r['Sigma_Fx']:12.4f}"
                f"{r['Fe_exp_abs']:14.4f}{r['Sigma_Fe']:12.4f}"
                f"{r['Ie']:14.4f}{r['Sigma_Ie']:12.4f}{int(r['ObsFlag']):4d}\n"
            )
    df.to_csv(csv_path, index=False)

    with report_path.open("w", encoding="utf-8") as f:
        f.write("Single-stage hierarchical fit in Fx_stage1\n")
        f.write("Primary target: Robs/Rall\n")
        f.write("Weak constraints: wRobs/wRall\n")
        f.write("sigma(Fx) during objective and output = max(Fx_stage1 * sigma(Fe) / Fe, sigma_floor)\n")
        f.write(f"weak_wr_weight: {args.weak_wr_weight:.12f}\n")
        f.write(f"Common reflections (all): {len(common)}\n")
        f.write(f"Observed reflections (Ie > 3*sigmaIe): {int(arrs['obs_mask'].sum())}\n")
        f.write(f"a: {best_ab[0]:.12f}\n")
        f.write(f"b: {best_ab[1]:.12f}\n")
        f.write(f"Robs_Fe: {arrs['Robs_Fe']:.12f}\n")
        f.write(f"Rall_Fe: {arrs['Rall_Fe']:.12f}\n")
        f.write(f"Robs_Fx: {robs_fx:.12f}\n")
        f.write(f"Rall_Fx: {rall_fx:.12f}\n")
        f.write(f"|Robs_Fx-Robs_Fe|: {abs(robs_fx-arrs['Robs_Fe']):.12e}\n")
        f.write(f"|Rall_Fx-Rall_Fe|: {abs(rall_fx-arrs['Rall_Fe']):.12e}\n")
        f.write(f"wRobs_Fe: {arrs['wRobs_Fe']:.12f}\n")
        f.write(f"wRall_Fe: {arrs['wRall_Fe']:.12f}\n")
        f.write(f"wRobs_Fx: {wrobs_fx:.12f}\n")
        f.write(f"wRall_Fx: {wrall_fx:.12f}\n")
        f.write(f"|wRobs_Fx-wRobs_Fe|: {abs(wrobs_fx-arrs['wRobs_Fe']):.12e}\n")
        f.write(f"|wRall_Fx-wRall_Fe|: {abs(wrall_fx-arrs['wRall_Fe']):.12e}\n")
        f.write(f"Objective: {best_val:.12e}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"n_random: {args.n_random}\n")
        f.write(f"n_local: {args.n_local}\n")

    print(f"Wrote {out_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
