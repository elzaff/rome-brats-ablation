"""3-seed per-patient Dice aggregation and Wilcoxon signed-rank evaluation ([b]).

Averages each patient's Dice across seeds first, then runs paired Wilcoxon
signed-rank tests across the 61 test patients. Supports Week 7 mentor JSONs
(web/mentor/) and Week 8+ JSONs (web/week8/).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

METRICS = [
    ("t1n+t2w+t2f", "ET", "S2 ET"),
    ("t1n+t2w+t2f", "NCR", "S2 NCR"),
    ("t1n+t2w+t2f", "TC", "S2 TC"),
    ("t1n+t2w+t2f", "WT", "S2 WT"),
    ("t1n+t1c+t2w+t2f", "ET", "Full ET"),
]


def load_run(path: str, use_cal: bool = True) -> dict:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    rk = "results_cal" if (use_cal and "results_cal" in d) else "results"
    res = d[rk]
    if isinstance(res, list):
        return {r["subset"]: r for r in res}
    return res


def discover_groups(dirs: list[str], use_cal: bool = True) -> dict[str, list[tuple[str, dict]]]:
    """Group JSON files by canonical model+mode base name (stripping __seedK)."""
    groups: dict[str, list[tuple[str, dict]]] = {}
    seen: set[str] = set()  # same run in two dirs must count once
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            stem = Path(path).stem
            if stem == "examples3d" or stem.startswith("router_w8") or stem in seen:
                continue
            seen.add(stem)
            base = stem.split("__seed")[0]
            try:
                loaded = load_run(path, use_cal=use_cal)
            except Exception:
                continue
            if "t1n+t2w+t2f" not in loaded or "per_case" not in loaded["t1n+t2w+t2f"]:
                continue
            groups.setdefault(base, []).append((stem, loaded))
    return groups


def patient_seed_mean(runs: list[tuple[str, dict]], subset: str, metric: str) -> tuple[list[str], np.ndarray, list[float]]:
    """Return (prefixes, per_patient_mean_across_seeds, per_seed_overall_means)."""
    prefixes = [c["prefix"] for c in runs[0][1][subset]["per_case"]]
    seed_mat = []
    seed_means = []
    for _, r in runs:
        by_p = {c["prefix"]: c[metric] for c in r[subset]["per_case"]}
        vals = [float("nan") if by_p[p] is None else float(by_p[p]) for p in prefixes]
        seed_mat.append(vals)
        seed_means.append(float(np.nanmean(vals)))
    arr = np.asarray(seed_mat, dtype=float)
    with np.errstate(invalid="ignore"):
        p_mean = np.nanmean(arr, axis=0)
    return prefixes, p_mean, seed_means


def patient_no_t1c_mean(runs: list[tuple[str, dict]], metric: str = "ET") -> tuple[list[str], np.ndarray, list[float]]:
    """Per-patient mean over the 7 T1c-free subsets, averaged across seeds."""
    no_t1c_subs = [s for s in runs[0][1] if "t1c" not in s]
    prefixes = [c["prefix"] for c in runs[0][1][no_t1c_subs[0]]["per_case"]]
    seed_mat = []
    seed_means = []
    for _, r in runs:
        sub_vals = []
        for s in no_t1c_subs:
            by_p = {c["prefix"]: c[metric] for c in r[s]["per_case"]}
            sub_vals.append([float("nan") if by_p[p] is None else float(by_p[p]) for p in prefixes])
        per_p = np.nanmean(np.asarray(sub_vals, dtype=float), axis=0)
        seed_mat.append(per_p)
        seed_means.append(float(np.nanmean(per_p)))
    arr = np.asarray(seed_mat, dtype=float)
    with np.errstate(invalid="ignore"):
        p_mean = np.nanmean(arr, axis=0)
    return prefixes, p_mean, seed_means


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[int, int, int, float, float]:
    """Compare a vs b (a - b). Returns (wins, losses, ties, mean_diff_pct, p_value)."""
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    wins = int((diff > 1e-9).sum())
    losses = int((diff < -1e-9).sum())
    ties = int(len(diff) - wins - losses)
    mean_diff = float(diff.mean() * 100.0) if len(diff) else float("nan")
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return wins, losses, ties, mean_diff, 1.0
    stat = wilcoxon(nz, alternative="two-sided")
    return wins, losses, ties, mean_diff, float(stat.pvalue)


def load_router_json(path: str) -> dict[str, dict]:
    """Load strategies from a router_w8 JSON into {strategy_name: subset_dict}."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for strat, sub_map in d.get("strategies", {}).items():
        if "t1n+t2w+t2f" in sub_map and "per_case" in sub_map["t1n+t2w+t2f"]:
            out[strat] = sub_map
    return out


def format_p(p: float) -> str:
    if math.isnan(p):
        return "nan"
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dirs", nargs="+", default=["web/mentor", "web/week8"])
    parser.add_argument("--raw", action="store_true", help="Use uncalibrated 'results' instead of 'results_cal'")
    parser.add_argument("--router-json", nargs="*", default=[], help="Optional router_w8 JSON file(s) to compare")
    args = parser.parse_args()

    use_cal = not args.raw
    groups = discover_groups(args.dirs, use_cal=use_cal)

    print(f"=== 3-Seed Summary ({'results_cal' if use_cal else 'results'}) ===")
    print(f"{'Model':38s} | {'n':>2s} | {'S2 ET':>12s} | {'S2 NCR':>12s} | {'S2 TC':>12s} | {'S2 WT':>12s} | {'Full ET':>12s} | {'noT1c ET':>12s}")
    print("-" * 128)
    for name in sorted(groups):
        runs = groups[name]
        if "__reeval" in name:
            continue
        cells = []
        for sub, met, _ in METRICS:
            _, _, sm = patient_seed_mean(runs, sub, met)
            cells.append(f"{np.mean(sm)*100:5.2f}±{np.std(sm)*100:4.2f}")
        _, _, nm = patient_no_t1c_mean(runs, "ET")
        cells.append(f"{np.mean(nm)*100:5.2f}±{np.std(nm)*100:4.2f}")
        print(f"{name:38s} | {len(runs):2d} | " + " | ".join(f"{c:>12s}" for c in cells))

    # Standard paired comparisons (3-seed per-patient mean Wilcoxon)
    pairs = [
        ("m3ae__x_w2_kd_ds_ema_sf2", "m3ae__x_sf", "M3AE Final+SF vs Control+SF"),
        ("unet3d__x_w2_kd_ds_ema_sf", "unet3d__x_sf", "UNet3D Final+SF vs Control+SF"),
        ("rfnet3d__x_w2_kd_ds_ema_sf", "rfnet3d__x_sf", "RFNet Final+SF vs Control+SF"),
        ("rfnet3d__x_w2_kd_ds_ema_sf_n", "rfnet3d__x_sf", "RFNet+wNCR Final+SF vs Control+SF"),
        ("rfnet3d__x_w2_kd_ds_ema_sf_n", "rfnet3d__x_w2_kd_ds_ema_sf", "RFNet+wNCR vs RFNet (no wNCR)"),
        ("mednext3d__x_w2_kd_ds_ema_sf_n", "mednext3d__x_sf", "MedNeXt+wNCR Final+SF vs Control+SF"),
        ("mednext3d__x_w2_kd_ds_ema_sf_n", "m3ae__x_w2_kd_ds_ema_sf2", "MedNeXt+wNCR vs M3AE Final+SF"),
    ]
    print("\n=== Paired Per-Patient Wilcoxon (3-Seed Averaged Per Patient, [b]) ===")
    for a_name, b_name, label in pairs:
        if a_name not in groups or b_name not in groups:
            continue
        ra, rb = groups[a_name], groups[b_name]
        print(f"\n[{label}] (seeds: {len(ra)} vs {len(rb)})")
        for sub, met, title in [*METRICS, ("noT1c", "ET", "noT1c ET")]:
            if sub == "noT1c":
                _, pa, _ = patient_no_t1c_mean(ra, met)
                _, pb, _ = patient_no_t1c_mean(rb, met)
            else:
                _, pa, _ = patient_seed_mean(ra, sub, met)
                _, pb, _ = patient_seed_mean(rb, sub, met)
            w, l, t, diff, pv = paired_wilcoxon(pa, pb)
            print(f"  {title:10s}: A={np.nanmean(pa)*100:5.2f}% vs B={np.nanmean(pb)*100:5.2f}% | diff={diff:+5.2f} | +{w}/-{l}/={t} | p={format_p(pv)}")

    # Optional Router JSON evaluation
    for rpath in args.router_json:
        if not os.path.exists(rpath):
            continue
        strats = load_router_json(rpath)
        print(f"\n=== Router Benchmark: {rpath} ===")
        ref_key = "m3ae__x_w2_kd_ds_ema_sf2"
        ref_runs = groups.get(ref_key)
        for sname, smap in strats.items():
            fake_run = [(sname, smap)]
            _, p_et, _ = patient_seed_mean(fake_run, "t1n+t2w+t2f", "ET")
            _, p_ncr, _ = patient_seed_mean(fake_run, "t1n+t2w+t2f", "NCR")
            _, p_full, _ = patient_seed_mean(fake_run, "t1n+t1c+t2w+t2f", "ET")
            _, p_no, _ = patient_no_t1c_mean(fake_run, "ET")
            line = f"  {sname:32s}: S2_ET={np.nanmean(p_et)*100:5.2f}% S2_NCR={np.nanmean(p_ncr)*100:5.2f}% Full_ET={np.nanmean(p_full)*100:5.2f}% noT1c_ET={np.nanmean(p_no)*100:5.2f}%"
            if ref_runs is not None:
                _, r_et, _ = patient_seed_mean(ref_runs, "t1n+t2w+t2f", "ET")
                w, l, t, diff, pv = paired_wilcoxon(p_et, r_et)
                line += f" | vs M3AE_3s: {diff:+5.2f} (+{w}/-{l}, p={format_p(pv)})"
            print(line)


if __name__ == "__main__":
    main()
