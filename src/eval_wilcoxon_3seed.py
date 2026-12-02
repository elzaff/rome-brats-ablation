"""3-seed per-patient Dice aggregation and Wilcoxon signed-rank evaluation ([b]).

Averages each patient's Dice across seeds first, then runs paired Wilcoxon
signed-rank tests across the 61 test patients. Supports Week 7 mentor JSONs
(web/mentor/), Week 8 JSONs (web/week8/), Week 9 JSONs (web/week9/), and
Week 10 JSONs (web/week10/).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import warnings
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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p_mean = np.nanmean(arr, axis=0)
    return prefixes, p_mean, seed_means


def patient_subset_group_mean(
    runs: list[tuple[str, dict]], subsets: list[str], metric: str = "ET"
) -> tuple[list[str], np.ndarray, list[float]]:
    """Per-patient mean over a group of subsets, averaged across seeds."""
    prefixes = [c["prefix"] for c in runs[0][1][subsets[0]]["per_case"]]
    seed_mat = []
    seed_means = []
    for _, r in runs:
        sub_vals = []
        for s in subsets:
            by_p = {c["prefix"]: c[metric] for c in r[s]["per_case"]}
            sub_vals.append([float("nan") if by_p[p] is None else float(by_p[p]) for p in prefixes])
        per_p = np.nanmean(np.asarray(sub_vals, dtype=float), axis=0)
        seed_mat.append(per_p)
        seed_means.append(float(np.nanmean(per_p)))
    arr = np.asarray(seed_mat, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p_mean = np.nanmean(arr, axis=0)
    return prefixes, p_mean, seed_means


def patient_no_t1c_mean(runs: list[tuple[str, dict]], metric: str = "ET") -> tuple[list[str], np.ndarray, list[float]]:
    """Per-patient mean over the 7 T1c-free subsets, averaged across seeds."""
    no_t1c_subs = [s for s in runs[0][1] if "t1c" not in s]
    return patient_subset_group_mean(runs, no_t1c_subs, metric=metric)


def patient_all15_mean(runs: list[tuple[str, dict]], metric: str = "ET") -> tuple[list[str], np.ndarray, list[float]]:
    """Per-patient mean over all 15 non-empty modality subsets, averaged across seeds."""
    all_subs = list(runs[0][1].keys())
    return patient_subset_group_mean(runs, all_subs, metric=metric)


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
    parser.add_argument("--dirs", nargs="+", default=["web/mentor", "web/week8", "web/week9", "web/week10"])
    parser.add_argument("--raw", action="store_true", help="Use uncalibrated 'results' instead of 'results_cal'")
    parser.add_argument(
        "--router-json",
        nargs="*",
        default=None,
        help="Router JSON file(s) to compare (defaults to web/week8/router_w8__seed*_mrm.json if found)",
    )
    args = parser.parse_args()

    use_cal = not args.raw
    groups = discover_groups(args.dirs, use_cal=use_cal)

    print(f"=== 3-Seed Summary ({'results_cal' if use_cal else 'results'}) ===")
    print(
        f"{'Model':38s} | {'n':>2s} | {'S2 ET':>12s} | {'S2 NCR':>12s} | {'S2 TC':>12s} | "
        f"{'S2 WT':>12s} | {'Full ET':>12s} | {'noT1c ET':>12s} | {'All-15 ET':>12s}"
    )
    print("-" * 143)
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
        _, _, am = patient_all15_mean(runs, "ET")
        cells.append(f"{np.mean(am)*100:5.2f}±{np.std(am)*100:4.2f}")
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
        ("romebrats__V2", "m3ae__x_w2_kd_ds_ema_sf2", "Week 9 RoME-BraTS V2 vs M3AE Final+SF (W7)"),
        ("romebrats__V2", "rfnet3d__x_w2_kd_ds_ema_sf_n", "Week 9 RoME-BraTS V2 vs RFNet+wNCR (W8)"),
        ("romebrats__V2", "mednext3d__x_w2_kd_ds_ema_sf_n", "Week 9 RoME-BraTS V2 vs MedNeXt+wNCR (W8)"),
        ("romebrats__V25", "romebrats__V2", "Week 10 RoME-BraTS V2.5 (3-seed) vs Week 9 V2 (3-seed)"),
        ("romebrats__V25", "m3ae__x_w2_kd_ds_ema_sf2", "Week 10 RoME-BraTS V2.5 (3-seed) vs M3AE Final+SF (W7)"),
        ("romebrats__V25", "rfnet3d__x_w2_kd_ds_ema_sf_n", "Week 10 RoME-BraTS V2.5 (3-seed) vs RFNet+wNCR (W8)"),
        ("romebrats__V25", "m3ae__w10_16k", "Week 10 RoME-BraTS V2.5 (3-seed) vs M3AE-16k (Fair Scaled W10)"),
        ("romebrats__V25", "rfnet3d__w10_16k", "Week 10 RoME-BraTS V2.5 (3-seed) vs RFNet_n-16k (Fair Scaled W10)"),
        ("romebrats__V25_soup3", "romebrats__V2", "Week 10 V2.5 Model Soup (1x) vs Week 9 V2 (3-seed)"),
        ("romebrats__V25_soup3", "m3ae__w10_16k", "Week 10 V2.5 Model Soup (1x) vs M3AE-16k (1x)"),
        ("romebrats__V25_soup3", "rfnet3d__w10_16k", "Week 10 V2.5 Model Soup (1x) vs RFNet_n-16k (1x)"),
        ("romebrats__V25_evid_ens3", "romebrats__V25_soup3", "Week 10 V2.5 Evid Ensemble (3x) vs V2.5 Model Soup (1x)"),
    ]
    print("\n=== Paired Per-Patient Wilcoxon (3-Seed Averaged Per Patient, [b]) ===")
    for a_name, b_name, label in pairs:
        if a_name not in groups or b_name not in groups:
            continue
        ra, rb = groups[a_name], groups[b_name]
        print(f"\n[{label}] (seeds: {len(ra)} vs {len(rb)})")
        for sub, met, title in [*METRICS, ("noT1c", "ET", "noT1c ET"), ("all15", "ET", "All-15 ET")]:
            if sub == "noT1c":
                _, pa, _ = patient_no_t1c_mean(ra, met)
                _, pb, _ = patient_no_t1c_mean(rb, met)
            elif sub == "all15":
                _, pa, _ = patient_all15_mean(ra, met)
                _, pb, _ = patient_all15_mean(rb, met)
            else:
                _, pa, _ = patient_seed_mean(ra, sub, met)
                _, pb, _ = patient_seed_mean(rb, sub, met)
            w, l, t, diff, pv = paired_wilcoxon(pa, pb)
            print(f"  {title:10s}: A={np.nanmean(pa)*100:5.2f}% vs B={np.nanmean(pb)*100:5.2f}% | diff={diff:+5.2f} | +{w}/-{l}/={t} | p={format_p(pv)}")

    # Router JSON evaluation (auto-load Week 8 3-seed MRM routers if omitted)
    router_paths = args.router_json
    if router_paths is None:
        router_paths = sorted(glob.glob(os.path.join("web", "week8", "router_w8__seed*_mrm.json")))

    loaded_routers = [(p, load_router_json(p)) for p in router_paths if os.path.exists(p)]
    if loaded_routers:
        strat_runs: dict[str, list[tuple[str, dict]]] = {}
        for rpath, strats in loaded_routers:
            for sname, smap in strats.items():
                if sname.startswith("single_"):
                    continue
                strat_runs.setdefault(sname, []).append((Path(rpath).stem, smap))

        print(f"\n=== Week 8 Router 3-Seed Summary ({len(loaded_routers)} seed files) ===")
        m3ae_runs = groups.get("m3ae__x_w2_kd_ds_ema_sf2")
        rome_runs = groups.get("romebrats__V2")
        for sname, sruns in strat_runs.items():
            _, p_et, sm_et = patient_seed_mean(sruns, "t1n+t2w+t2f", "ET")
            _, p_ncr, sm_ncr = patient_seed_mean(sruns, "t1n+t2w+t2f", "NCR")
            _, p_full, sm_full = patient_seed_mean(sruns, "t1n+t1c+t2w+t2f", "ET")
            _, p_no, sm_no = patient_no_t1c_mean(sruns, "ET")
            _, p_all, sm_all = patient_all15_mean(sruns, "ET")
            line = (
                f"  {sname:28s}: S2_ET={np.mean(sm_et)*100:5.2f}±{np.std(sm_et)*100:4.2f}% "
                f"S2_NCR={np.mean(sm_ncr)*100:5.2f}±{np.std(sm_ncr)*100:4.2f}% "
                f"Full_ET={np.mean(sm_full)*100:5.2f}±{np.std(sm_full)*100:4.2f}% "
                f"All15={np.mean(sm_all)*100:5.2f}±{np.std(sm_all)*100:4.2f}%"
            )
            if m3ae_runs is not None:
                _, r_et, _ = patient_seed_mean(m3ae_runs, "t1n+t2w+t2f", "ET")
                w, l, _, diff, pv = paired_wilcoxon(p_et, r_et)
                line += f" | vs M3AE: {diff:+5.2f} (+{w}/-{l}, p={format_p(pv)})"
            print(line)

        for model_key, model_label in [
            ("romebrats__V2", "Week 9 RoME-BraTS V2 (1x)"),
            ("romebrats__V25", "Week 10 RoME-BraTS V2.5 (3-seed, 1x)"),
            ("romebrats__V25_soup3", "Week 10 V2.5 Model Soup (1x)"),
            ("romebrats__V25_evid_ens3", "Week 10 V2.5 Evid Ensemble (3x)"),
        ]:
            mruns = groups.get(model_key)
            if mruns is None:
                continue
            print(f"\n=== Paired Wilcoxon: {model_label} vs Week 8 3-Model Routers (3x) ===")
            _, v_et, _ = patient_seed_mean(mruns, "t1n+t2w+t2f", "ET")
            _, v_ncr, _ = patient_seed_mean(mruns, "t1n+t2w+t2f", "NCR")
            _, v_full, _ = patient_seed_mean(mruns, "t1n+t1c+t2w+t2f", "ET")
            _, v_no, _ = patient_no_t1c_mean(mruns, "ET")
            _, v_all, _ = patient_all15_mean(mruns, "ET")
            for sname in ("mma_lts_fusion", "evidential_qmf_simple", "spatial_s_router_5fold"):
                if sname not in strat_runs:
                    continue
                sruns = strat_runs[sname]
                print(f"\n[{model_label} vs {sname} (3x)]")
                for title, va, (sub, met) in [
                    ("S2 ET", v_et, ("t1n+t2w+t2f", "ET")),
                    ("S2 NCR", v_ncr, ("t1n+t2w+t2f", "NCR")),
                    ("Full ET", v_full, ("t1n+t1c+t2w+t2f", "ET")),
                    ("noT1c ET", v_no, ("noT1c", "ET")),
                    ("All-15 ET", v_all, ("all15", "ET")),
                ]:
                    if sub == "all15":
                        _, vb, _ = patient_all15_mean(sruns, met)
                    elif sub == "noT1c":
                        _, vb, _ = patient_no_t1c_mean(sruns, met)
                    else:
                        _, vb, _ = patient_seed_mean(sruns, sub, met)
                    w, l, t, diff, pv = paired_wilcoxon(va, vb)
                    print(f"  {title:10s}: A={np.nanmean(va)*100:5.2f}% vs Router={np.nanmean(vb)*100:5.2f}% | diff={diff:+5.2f} | +{w}/-{l}/={t} | p={format_p(pv)}")


if __name__ == "__main__":
    main()
