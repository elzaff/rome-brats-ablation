"""Week 8 Zero-Leakage Router, Model Soup & Oracle Benchmark on Modal (A100-40GB).

Evaluates 6 routing/merging strategies + Case & Voxel Oracles across all 15
modality subsets, fitting every parameter (temperatures, subset weights,
evidential exponent, SIMPLE outlier penalty, 5-fold spatial meta-router,
AutoMix thresholds, ET bias offset) strictly on the 56 validation patients.

Example:
  MODAL_PROFILE=arasayang modal run router_w8.py --runs m3ae__x_w2_kd_ds_ema_sf2,rfnet3d__x_w2_kd_ds_ema_sf_n,unet3d__x_w2_kd_ds_ema_sf --tag seed0_3arch --n-test 4 --subsets t1n+t2w+t2f
  MODAL_PROFILE=arasayang modal run --detach router_w8.py --runs m3ae__x_w2_kd_ds_ema_sf2,rfnet3d__x_w2_kd_ds_ema_sf_n,unet3d__x_w2_kd_ds_ema_sf --tag seed0_3arch
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import modal

MODS = ["t1n", "t1c", "t2w", "t2f"]
SUBSETS = sorted(
    (c for k in range(1, 5) for c in itertools.combinations(range(4), k)),
    key=lambda c: (-len(c), c),
)
# Order S2 first, then Full, then remaining 13 subsets so key results print immediately
ORDERED_SUBSETS = [(0, 2, 3), (0, 1, 2, 3)] + [s for s in SUBSETS if s not in ((0, 2, 3), (0, 1, 2, 3))]
SUBSET_NAMES = {s: "+".join(MODS[i] for i in s) for s in SUBSETS}

CROP = 96
GPU = "A100-40GB"
BIAS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)

app = modal.App("brats3d-router-w8")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=False, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "monai==1.4.0", "nibabel", "numpy<2.2", "pandas", "schedulefree")
    .add_local_file("brain_segmentation/dataset.csv", "/data/dataset.csv")
    .add_local_file("src/pipeline3d.py", "/root/pipeline3d.py")
)


def parse_run_spec(spec: str) -> tuple[str, list[str]]:
    """Parse 'name' or 'alias=run1+run2+run3' (for Model Soup).

    Examples:
      'm3ae__x_w2_kd_ds_ema_sf2' -> ('m3ae__x_w2_kd_ds_ema_sf2', ['m3ae__x_w2_kd_ds_ema_sf2'])
      'm3ae_soup=m3ae__...sf2+m3ae__...sf2__seed1+m3ae__...sf2__seed2' -> ('m3ae_soup', [...])
    """
    if "=" in spec:
        alias, rhs = spec.split("=", 1)
        return alias.strip(), [r.strip() for r in rhs.split("+") if r.strip()]
    return spec.strip(), [spec.strip()]


def load_ckpt_or_soup(run_list: list[str]):
    import sys
    sys.path.insert(0, "/root")
    import torch
    from pipeline3d import build_model, flags

    base = run_list[0]
    model_name, mode = base.split("__")[:2]
    fl = flags(mode)
    mc = "mc" in fl
    ds = "ds" in fl
    model = build_model(model_name, ds=ds, mc=mc).cuda().eval()

    if len(run_list) == 1:
        sd = torch.load(f"/out/ckpt/{base}.pt", map_location="cuda", weights_only=True)
    else:
        sds = [torch.load(f"/out/ckpt/{r}.pt", map_location="cpu", weights_only=True) for r in run_list]
        sd = {}
        for k in sds[0]:
            if sds[0][k].is_floating_point():
                sd[k] = sum(s[k].float() for s in sds) / len(sds)
            else:
                sd[k] = sds[0][k]
        sd = {k: v.to(dtype=sds[0][k].dtype, device="cuda") for k, v in sd.items()}
    model.load_state_dict(sd)
    return model, mc


def infer_logits(model, x_np, subset: tuple[int, ...], mc: bool):
    import torch
    from monai.inferers import sliding_window_inference

    keep = torch.zeros(1, 4, 1, 1, 1, device="cuda")
    keep[:, list(subset)] = 1
    xt = torch.from_numpy(x_np).cuda().float()[None] * keep
    pred = (
        (lambda t: model(torch.cat([t, keep.expand(len(t), -1, *t.shape[2:])], 1))[:, :4])
        if mc
        else (lambda t: model(t)[:, :4])
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg = sliding_window_inference(xt, (CROP,) * 3, 4, pred, overlap=0.25, mode="gaussian").float()
    return lg[0].half().cpu()  # (4, D, H, W) float16 CPU to save RAM


def score_from_logits(logit_cpu, y_np, bias: float = 0.0) -> dict[str, float]:
    """GPU-accelerated exact region_dice matching pipeline3d.region_dice."""
    import torch

    lg = logit_cpu.cuda().float()
    if bias != 0.0:
        lg = lg.clone()
        lg[3] += bias
    pred = lg.argmax(0)
    gt = torch.from_numpy(y_np).cuda()

    out = {}
    for k, labels in (("NCR", (1,)), ("ED", (2,)), ("ET", (3,)), ("TC", (1, 3)), ("WT", (1, 2, 3))):
        if len(labels) == 1:
            p, g = pred == labels[0], gt == labels[0]
        else:
            p = torch.isin(pred, torch.tensor(labels, device="cuda"))
            g = torch.isin(gt, torch.tensor(labels, device="cuda"))
        gs = g.sum().item()
        out[k] = float("nan") if gs == 0 else float(2.0 * (p & g).sum().item() / (p.sum().item() + gs))
    p, g = pred == 3, gt == 3
    tp, ps, gs = (p & g).sum().item(), p.sum().item(), g.sum().item()
    out["ET_rec"] = float(tp / gs) if gs else float("nan")
    out["ET_prec"] = float(tp / ps) if gs and ps else float("nan")
    out["ET_vol_pred"], out["ET_vol_gt"] = float(ps), float(gs)
    return out


def summarize_cases(cases: list[dict[str, float]], df) -> dict[str, object]:
    import numpy as np

    keys = list(cases[0])
    out = {
        "dice": {k: float(np.nanmean([c[k] for c in cases])) for k in keys},
        "per_category": {
            cat: {k: float(np.nanmean([c[k] for c, cc in zip(cases, df.category) if cc == cat])) for k in keys}
            for cat in sorted(df.category.unique())
        },
        "per_case": [{"prefix": p, **c} for p, c in zip(df.prefix, cases)],
    }
    return out


def fit_temperature_val(val_logits_m: list, val_ys: list) -> float:
    """Fit scalar temperature T > 0 on val brain/tumor voxels via 1D grid + golden refinement."""
    import torch
    import torch.nn.functional as F

    # Subsample brain voxels (keep all tumor + 1/16 brain) for fast exact NLL
    xs_sub, ys_sub = [], []
    for lg, y in zip(val_logits_m, val_ys):
        yt = torch.from_numpy(y).long()
        mask = yt > 0
        brain_bg = (~mask) & (lg.abs().amax(0) > 0)
        # downsample bg deterministically
        bg_idx = brain_bg.nonzero(as_tuple=False)[::32]
        fg_idx = mask.nonzero(as_tuple=False)[::4]
        idx = torch.cat([fg_idx, bg_idx], 0)
        if len(idx) == 0:
            continue
        xs_sub.append(lg[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.float())
        ys_sub.append(yt[idx[:, 0], idx[:, 1], idx[:, 2]])
    if not xs_sub:
        return 1.0
    X = torch.cat(xs_sub, 0).cuda()
    Y = torch.cat(ys_sub, 0).cuda()
    best_T, best_nll = 1.0, float("inf")
    for T in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5):
        nll = F.cross_entropy(X / T, Y).item()
        if nll < best_nll:
            best_nll, best_T = nll, T
    return float(best_T)


def pick_best_bias(logits_list: list, ys: list, is_t1c_present: bool) -> tuple[float, float]:
    """Fast GPU-accelerated val bias selection maximizing ET + 0.15 * NCR."""
    import torch

    if is_t1c_present:
        ets = []
        for lg, y in zip(logits_list, ys):
            yt = torch.from_numpy(y).cuda()
            g = yt == 3
            if g.any():
                p = lg.cuda().argmax(0) == 3
                ets.append((2.0 * (p & g).sum() / (p.sum() + g.sum() + 1e-8)).item())
        return 0.0, float(sum(ets) / max(len(ets), 1))

    scores = {b: [] for b in BIAS_GRID}
    for lg, y in zip(logits_list, ys):
        lg_g = lg.cuda().float()
        yt = torch.from_numpy(y).cuda()
        g_et, g_ncr = yt == 3, yt == 1
        has_et, has_ncr = g_et.any().item(), g_ncr.any().item()
        for b in BIAS_GRID:
            if b != 0.0:
                lg_b = lg_g.clone()
                lg_b[3] += b
                pred = lg_b.argmax(0)
            else:
                pred = lg_g.argmax(0)
            et = (2.0 * ((pred == 3) & g_et).sum() / ((pred == 3).sum() + g_et.sum() + 1e-8)).item() if has_et else float("nan")
            ncr = (2.0 * ((pred == 1) & g_ncr).sum() / ((pred == 1).sum() + g_ncr.sum() + 1e-8)).item() if has_ncr else float("nan")
            scores[b].append((et, ncr))

    best_b, best_obj = 0.0, -1.0
    for b in BIAS_GRID:
        ets = [e for e, _ in scores[b] if not math.isnan(e)]
        ncrs = [n for _, n in scores[b] if not math.isnan(n)]
        obj = (sum(ets) / max(len(ets), 1)) + 0.15 * (sum(ncrs) / max(len(ncrs), 1))
        if obj > best_obj:
            best_obj, best_b = obj, b
    return float(best_b), float(best_obj)


def simplex_candidates(M: int):
    """Generate regularized simplex weight vectors for M models."""
    import numpy as np

    cands = []
    if M == 2:
        for a in np.linspace(0.0, 1.0, 11):
            cands.append(np.array([a, 1.0 - a]))
    elif M == 3:
        for a in np.linspace(0.0, 1.0, 6):
            for b in np.linspace(0.0, 1.0 - a, max(1, int(round((1.0 - a) * 5)) + 1)):
                c = max(0.0, 1.0 - a - b)
                w = np.array([a, b, c])
                cands.append(w / w.sum())
    else:
        cands.append(np.ones(M) / M)
        for i in range(M):
            w = np.zeros(M); w[i] = 1.0; cands.append(w)
        rng = np.random.default_rng(42)
        for _ in range(25):
            cands.append(rng.dirichlet(np.ones(M) * 1.5))
    uniq = []
    for w in cands:
        if not any(np.allclose(w, u, atol=1e-3) for u in uniq):
            uniq.append(w)
    return uniq


def evidential_qmf_fuse(cal_logits_case: list, tau: float, alpha_out: float):
    """GPU-accelerated voxel-wise entropy-weighted fusion + SIMPLE outlier ET-volume filter."""
    import torch

    M = len(cal_logits_case)
    lg_stack = torch.stack([lg.cuda().float() for lg in cal_logits_case], 0)  # (M, 4, D, H, W)
    probs = torch.softmax(lg_stack, dim=1)
    et_vols = [(probs[m].argmax(0) == 3).sum().item() for m in range(M)]
    med_vol = sorted(et_vols)[M // 2]
    case_w = torch.ones(M, 1, 1, 1, device="cuda")
    if med_vol >= 200 and alpha_out < 1.0:
        for m, v in enumerate(et_vols):
            if v < 0.10 * med_vol:
                case_w[m] = alpha_out

    log4 = math.log(4.0)
    H = -(probs * probs.clamp(min=1e-7).log()).sum(1) / log4  # (M, D, H, W)
    w_stack = case_w * (1.0 - H).clamp(min=1e-4).pow(tau)
    w_norm = w_stack / (w_stack.sum(0, keepdim=True) + 1e-8)
    fused = (w_norm[:, None] * lg_stack).sum(0)
    return fused.half().cpu()


def train_and_eval_spatial_meta(val_cal_logits: list, val_ys: list, test_cal_logits: list, subset_vec: list[float]):
    """5-fold CV on the 56 validation patients for a tiny ~2k-param 3D Spatial Meta-Router."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    M = len(val_cal_logits)
    N_val = len(val_ys)
    N_test = len(test_cal_logits[0])
    in_ch = 4 * M + M + 1 + 4  # logits(4M) + entropies(M) + disagreement(1) + modality_mask(4)
    log4 = math.log(4.0)

    def make_gpu_feat(lgs_g: list):
        probs = [torch.softmax(l, 0) for l in lgs_g]
        ents = [-(p * p.clamp(min=1e-7).log()).sum(0, keepdim=True) / log4 for p in probs]
        disagree = torch.stack(probs, 0).var(0, unbiased=False).mean(0, keepdim=True)
        mvec = torch.tensor(subset_vec, dtype=torch.float32, device="cuda")[:, None, None, None].expand(4, *disagree.shape[1:])
        return torch.cat([*lgs_g, *ents, disagree, mvec], 0)[None], torch.stack(lgs_g, 0)[None]

    class TinyGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv3d(in_ch, 16, 3, padding=1),
                nn.GELU(),
                nn.Conv3d(16, M, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, feat, lgs_stack):
            # feat: (B, in_ch, ...), lgs_stack: (B, M, 4, ...)
            w = torch.softmax(self.net(feat), 1)
            return (w[:, :, None] * lgs_stack).sum(1)

    # Precompute foreground center voxels on val for fast 64^3 training crops
    val_fg = [np.argwhere(y > 0)[::15] for y in val_ys]
    rng = np.random.default_rng(123)
    fold_ids = np.arange(N_val) % 5
    val_oof = [None] * N_val
    test_accum = [torch.zeros_like(test_cal_logits[0][i], dtype=torch.float32) for i in range(N_test)]
    PATCH = 64

    # Keep padded val logits on CPU, move only 64^3 patch to GPU; move full volume only once per val/test eval
    for fold in range(5):
        tr_idx = [i for i in range(N_val) if fold_ids[i] != fold]
        va_idx = [i for i in range(N_val) if fold_ids[i] == fold]
        gate = TinyGate().cuda()
        opt = torch.optim.AdamW(gate.parameters(), lr=3e-3, weight_decay=1e-3)
        gate.train()
        for _ in range(100):
            i = tr_idx[int(rng.integers(len(tr_idx)))]
            y = val_ys[i]
            fg = val_fg[i]
            pad = [(0, max(0, PATCH - s)) for s in y.shape]
            lgs_i = [val_cal_logits[m][i] for m in range(M)]
            if any(p[1] for p in pad):
                y_p = np.pad(y, pad)
                lgs_i = [F.pad(l.float(), (pad[2][0], pad[2][1], pad[1][0], pad[1][1], pad[0][0], pad[0][1])) for l in lgs_i]
            else:
                y_p = y
            if len(fg) and rng.random() < 0.8:
                c = fg[int(rng.integers(len(fg)))]
                lo = [int(np.clip(c[a] - PATCH // 2, 0, y_p.shape[a] - PATCH)) for a in range(3)]
            else:
                lo = [int(rng.integers(y_p.shape[a] - PATCH + 1)) for a in range(3)]
            sl = tuple(slice(a, a + PATCH) for a in lo)
            lgs_patch = [l[(slice(None),) + sl].cuda().float() for l in lgs_i]
            feat, lstack = make_gpu_feat(lgs_patch)
            yb = torch.from_numpy(y_p[sl]).long().cuda()[None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = gate(feat, lstack).float()
            w_cls = torch.tensor([1.0, 1.2, 1.0, 1.5], device="cuda")
            ce = F.cross_entropy(out, yb, weight=w_cls)
            p = torch.softmax(out, 1)
            oh = F.one_hot(yb, 4).movedim(-1, 1).float()
            dice = 1.0 - (2 * (p * oh).sum((2, 3, 4)) + 1e-5) / ((p + oh).sum((2, 3, 4)) + 1e-5)
            loss = ce + (dice * w_cls).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        gate.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in va_idx:
                feat, lstack = make_gpu_feat([val_cal_logits[m][i].cuda().float() for m in range(M)])
                val_oof[i] = gate(feat, lstack)[0].half().cpu()
            for i in range(N_test):
                feat, lstack = make_gpu_feat([test_cal_logits[m][i].cuda().float() for m in range(M)])
                test_accum[i] += gate(feat, lstack)[0].float().cpu() / 5.0

    test_out = [t.half() for t in test_accum]
    return val_oof, test_out


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, volumes={"/out": vol}, timeout=6 * 3600)
def run_router(runs: str, tag: str, n_test: int = 0, subsets: str = ""):
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from pipeline3d import load_split

    specs = [parse_run_spec(s) for s in runs.split(",") if s.strip()]
    aliases = [sp[0] for sp in specs]
    M = len(specs)
    assert M >= 2, "Need at least 2 models for routing"

    models = []
    for alias, rlist in specs:
        mdl, mc = load_ckpt_or_soup(rlist)
        models.append((alias, mdl, mc))
        print(f"Loaded {alias} (from {len(rlist)} ckpt(s), mc={mc})", flush=True)

    xv, yv, df_val = load_split("val", n_test)
    xt, yt, df_test = load_split("test", n_test)

    if subsets:
        wanted = set(subsets.split(","))
        sub_list = [s for s in ORDERED_SUBSETS if SUBSET_NAMES[s] in wanted]
    else:
        sub_list = ORDERED_SUBSETS

    strategy_names = [
        *[f"single_{a}" for a in aliases],
        "mma_lts_fusion",
        "g_router_subset",
        "evidential_qmf_simple",
        "spatial_s_router_5fold",
        "oracle_case",
        "oracle_voxel",
    ]
    strategies_test = {k: {} for k in strategy_names}
    val_summary = {}
    pareto_s2 = []

    t0 = time.time()
    for s in sub_list:
        sname = SUBSET_NAMES[s]
        has_t1c = 1 in s
        sub_vec = [1.0 if i in s else 0.0 for i in range(4)]

        # 1) Infer raw logits for val (56) and test (61) for all M models
        val_raw = []
        test_raw = []
        for alias, mdl, mc in models:
            val_raw.append([infer_logits(mdl, x, s, mc) for x in xv])
            test_raw.append([infer_logits(mdl, x, s, mc) for x in xt])

        # 2) Fit MMA-LTS scalar temperature per model strictly on val
        temps = [fit_temperature_val(val_raw[m], yv) for m in range(M)]
        val_cal = [[lg / temps[m] for lg in val_raw[m]] for m in range(M)]
        test_cal = [[lg / temps[m] for lg in test_raw[m]] for m in range(M)]

        # 3) Single-model baselines (val-chosen ET bias)
        single_test_cases = {}
        for m, alias in enumerate(aliases):
            b_m, _ = pick_best_bias(val_raw[m], yv, has_t1c)
            t_cases = [score_from_logits(lg, y, b_m) for lg, y in zip(test_raw[m], yt)]
            single_test_cases[alias] = t_cases
            strategies_test[f"single_{alias}"][sname] = {
                "subset": sname, "n_mods": len(s), "b_star": b_m,
                **summarize_cases(t_cases, df_test),
            }

        # 4) MMA-LTS Calibrated Fusion (equal-weight calibrated + val ET bias, plus global weighted)
        eq_val = [sum(val_cal[m][i].float() for m in range(M)).half() / M for i in range(len(yv))]
        b_eq, val_eq_obj = pick_best_bias(eq_val, yv, has_t1c)
        eq_test = [sum(test_cal[m][i].float() for m in range(M)).half() / M for i in range(len(yt))]
        eq_cases = [score_from_logits(lg, y, b_eq) for lg, y in zip(eq_test, yt)]
        strategies_test["mma_lts_fusion"][sname] = {
            "subset": sname, "n_mods": len(s), "temps": temps, "b_star": b_eq,
            **summarize_cases(eq_cases, df_test),
        }

        # 5) Subset-Aware G-Router (regularized simplex weights fitted on val)
        cands = simplex_candidates(M)
        lam = 0.15
        best_w, best_bg, best_g_obj = np.ones(M) / M, 0.0, -1.0
        for w in cands:
            w_reg = (1.0 - lam) * w + lam / M
            bl_val = [sum(float(w_reg[m]) * val_cal[m][i].float() for m in range(M)).half() for i in range(len(yv))]
            bw, obj = pick_best_bias(bl_val, yv, has_t1c)
            if obj > best_g_obj:
                best_g_obj, best_w, best_bg = obj, w_reg, bw
        g_test = [sum(float(best_w[m]) * test_cal[m][i].float() for m in range(M)).half() for i in range(len(yt))]
        g_cases = [score_from_logits(lg, y, best_bg) for lg, y in zip(g_test, yt)]
        strategies_test["g_router_subset"][sname] = {
            "subset": sname, "n_mods": len(s), "weights": [float(x) for x in best_w], "b_star": best_bg,
            **summarize_cases(g_cases, df_test),
        }

        # 6) Voxel-Wise Evidential / QMF Router + SIMPLE outlier filter (fitted on val)
        best_tau, best_alpha, best_be, best_e_obj = 1.0, 0.5, 0.0, -1.0
        for tau in (0.0, 0.5, 1.0, 2.0):
            for alpha_out in (0.25, 1.0):
                ev_val = [evidential_qmf_fuse([val_cal[m][i] for m in range(M)], tau, alpha_out) for i in range(len(yv))]
                be, obj = pick_best_bias(ev_val, yv, has_t1c)
                if obj > best_e_obj:
                    best_e_obj, best_tau, best_alpha, best_be = obj, tau, alpha_out, be
        ev_test = [evidential_qmf_fuse([test_cal[m][i] for m in range(M)], best_tau, best_alpha) for i in range(len(yt))]
        ev_cases = [score_from_logits(lg, y, best_be) for lg, y in zip(ev_test, yt)]
        strategies_test["evidential_qmf_simple"][sname] = {
            "subset": sname, "n_mods": len(s), "tau": best_tau, "alpha_out": best_alpha, "b_star": best_be,
            **summarize_cases(ev_cases, df_test),
        }

        # 7) Lightweight 3D Spatial Meta-Router (5-fold CV on val)
        oof_val, s_test = train_and_eval_spatial_meta(val_cal, yv, test_cal, sub_vec)
        bs_star, val_s_obj = pick_best_bias(oof_val, yv, has_t1c)
        s_cases = [score_from_logits(lg, y, bs_star) for lg, y in zip(s_test, yt)]
        strategies_test["spatial_s_router_5fold"][sname] = {
            "subset": sname, "n_mods": len(s), "b_star": bs_star,
            **summarize_cases(s_cases, df_test),
        }

        # 8) AutoMix Cascade Pareto curve on S2 (first model vs escalate to Evidential QMF)
        if s == (0, 2, 3):
            log4 = math.log(4.0)
            def mean_tumor_entropy(lg_cpu):
                p = torch.softmax(lg_cpu.float(), 0)
                H = -(p * p.clamp(min=1e-7).log()).sum(0) / log4
                tum = p.argmax(0) > 0
                return float(H[tum].mean().item()) if tum.any() else float(H.mean().item())

            val_ent = [mean_tumor_entropy(lg) for lg in val_cal[0]]
            test_ent = [mean_tumor_entropy(lg) for lg in test_cal[0]]
            base_cases_t = single_test_cases[aliases[0]]
            for q in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
                thr = float(np.quantile(val_ent, q)) if 0.0 < q < 1.0 else (1e9 if q == 1.0 else -1.0)
                casc = [ev_cases[i] if test_ent[i] > thr else base_cases_t[i] for i in range(len(yt))]
                esc_rate = float(np.mean([test_ent[i] > thr for i in range(len(yt))]))
                pareto_s2.append({
                    "quantile": q, "entropy_thr": thr, "escalation_rate": esc_rate,
                    "avg_models_called": 1.0 + esc_rate * (M - 1),
                    "S2_ET": float(np.nanmean([c["ET"] for c in casc])),
                    "S2_NCR": float(np.nanmean([c["NCR"] for c in casc])),
                    "S2_TC": float(np.nanmean([c["TC"] for c in casc])),
                })

        # 9) Case-Level Oracle & Voxel-Level Oracle (upper bounds only)
        case_or = []
        vox_or = []
        for i in range(len(yt)):
            best_a = max(aliases, key=lambda a: -1.0 if math.isnan(single_test_cases[a][i]["ET"]) else single_test_cases[a][i]["ET"])
            case_or.append(single_test_cases[best_a][i])
            # Voxel oracle: pick pixel prediction matching GT if ANY model matches GT
            preds_i = [test_raw[m][i].float().argmax(0) for m in range(M)]
            y_t = torch.from_numpy(yt[i]).long()
            oracle_pred = preds_i[0].clone()
            for p_m in preds_i[1:]:
                hit = p_m == y_t
                oracle_pred[hit] = y_t[hit]
            from pipeline3d import region_dice
            vox_or.append(region_dice(oracle_pred.numpy(), yt[i]))
        strategies_test["oracle_case"][sname] = {"subset": sname, "n_mods": len(s), **summarize_cases(case_or, df_test)}
        strategies_test["oracle_voxel"][sname] = {"subset": sname, "n_mods": len(s), **summarize_cases(vox_or, df_test)}

        val_summary[sname] = {
            "temps": temps,
            "g_weights": [float(x) for x in best_w],
            "evidential": {"tau": best_tau, "alpha_out": best_alpha, "b_star": best_be, "val_obj": best_e_obj},
            "spatial_val_obj": val_s_obj,
        }
        print(
            f"[{sname}] "
            + " | ".join(
                f"{k}={strategies_test[k][sname]['dice']['ET']*100:.2f}"
                for k in ("mma_lts_fusion", "g_router_subset", "evidential_qmf_simple", "spatial_s_router_5fold", "oracle_case", "oracle_voxel")
            ),
            flush=True,
        )

    out = {
        "tag": tag,
        "runs": runs,
        "aliases": aliases,
        "n_test": n_test,
        "elapsed_sec": time.time() - t0,
        "val_summary": val_summary,
        "pareto_s2": pareto_s2,
        "strategies": strategies_test,
    }
    os.makedirs("/out/runs", exist_ok=True)
    out_path = f"/out/runs/router_w8__{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    vol.commit()
    print(f"Saved {out_path} in {out['elapsed_sec']:.1f}s", flush=True)
    return {"out_path": out_path, "elapsed_sec": out["elapsed_sec"], "pareto_s2": pareto_s2}


@app.local_entrypoint()
def main(runs: str, tag: str, n_test: int = 0, subsets: str = "", spawn: bool = False):
    if spawn:
        print("spawned", run_router.spawn(runs, tag, n_test, subsets).object_id)
        return
    res = run_router.remote(runs, tag, n_test, subsets)
    print(json.dumps(res, indent=2))
