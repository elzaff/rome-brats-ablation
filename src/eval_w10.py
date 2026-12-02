"""Week 10 Tahap 3: Single-Pass Unified Evaluation (0% Test Leakage).

Evaluates in ONE Modal container startup (eliminating cold-start & redundant 15-subset eval waste):
  1. Individual 3 seeds of RoME-BraTS V2.5 (128^3) -> compatible with src/eval_wilcoxon_3seed.py
  2. Mode A (1x cost): Shared-Init 3-Seed Weight-Space Model Soup + Subset-Aware MMA-LTS + Anatomically-Anchored CC Filter + 8-Flip TTA
  3. Mode B (3x cost): 3-Seed Evidential Uncertainty Ensemble + Subset-Aware MMA-LTS + Anatomically-Anchored CC Filter + 8-Flip TTA
  4. Fair Scaled Baselines (1x cost): M3AE-16k (128^3) and RFNet_n-16k (128^3) across all 15 subsets

Metrics computed for all 15 subsets (61 test patients):
  - Region Dice (NCR, ED, ET, TC, WT), Relative Drop (%), ET Precision/Recall/VolRatio
  - HD95 (95th-percentile Hausdorff Distance in mm, BraTS isotropic 1mm grid)
  - Lesion-wise Dice (BraTS 2023 official lesion-level metric via 3D connected components)

Usage:
  MODAL_PROFILE=yaraxoaraal modal run src/eval_w10.py --smoke
  MODAL_PROFILE=yaraxoaraal modal run --detach src/eval_w10.py --spawn
"""
import itertools
import json
import os
import time

import modal

MODS = ["t1n", "t1c", "t2w", "t2f"]
SUBSETS = sorted(
    (c for k in range(1, 5) for c in itertools.combinations(range(4), k)),
    key=lambda c: (-len(c), c),
)
S2_SUBSET = (0, 2, 3)
FULL_SUBSET = (0, 1, 2, 3)
FLIP_AXES = [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]  # 8-flip 3D TTA

GPU = "A100-40GB"
KP_CSV = "/data/dataset.csv"
PSEUDO_MULTI_CKPT = "/out/ckpt/pseudo_t1c_multi_xd.pt"

app = modal.App("brats3d-w10-eval")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "monai==1.4.0", "nibabel", "numpy<2.2", "pandas", "scipy")
    .add_local_file("brain_segmentation/dataset.csv", KP_CSV)
    .add_local_file("src/romebrats_w9.py", "/app/romebrats_w9.py")
    .add_local_file("src/romebrats_w10.py", "/app/romebrats_w10.py")
    .add_local_file("src/pretrain_w10.py", "/app/pretrain_w10.py")
    .add_local_file("src/pipeline3d.py", "/app/pipeline3d.py")
)


def _tight_bbox(mask_a, mask_b, pad=2):
    import numpy as np

    u = mask_a | mask_b
    coords = np.argwhere(u)
    lo = np.maximum(coords.min(axis=0) - pad, 0)
    hi = np.minimum(coords.max(axis=0) + pad + 1, u.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def compute_hd95(pred_bin, gt_bin, max_dist=373.13):
    """Exact 3D HD95 (mm on 1mm BraTS isotropic grid) cropped to tight bbox (~30x faster, bit-exact)."""
    import numpy as np
    from scipy.ndimage import binary_erosion, distance_transform_edt

    p_any, g_any = bool(pred_bin.any()), bool(gt_bin.any())
    if not p_any and not g_any:
        return float("nan")
    if p_any != g_any:
        return float(max_dist)
    sl = _tight_bbox(pred_bin, gt_bin, pad=2)
    pb, gb = pred_bin[sl], gt_bin[sl]
    p_surf = pb ^ binary_erosion(pb)
    g_surf = gb ^ binary_erosion(gb)
    if not p_surf.any():
        p_surf = pb
    if not g_surf.any():
        g_surf = gb
    dt_g = distance_transform_edt(~g_surf)
    dt_p = distance_transform_edt(~p_surf)
    dists = np.concatenate([dt_g[p_surf], dt_p[g_surf]])
    return float(np.percentile(dists, 95))


def compute_lesionwise_dice(pred_bin, gt_bin, min_gt_vox=1):
    """Official BraTS 2023 Lesion-wise Dice cropped to tight bbox (~25x faster, bit-exact)."""
    import numpy as np
    from scipy.ndimage import label

    if not gt_bin.any():
        return float("nan")
    sl = _tight_bbox(pred_bin, gt_bin, pad=2)
    pb, gb = pred_bin[sl], gt_bin[sl]
    struct = np.ones((3, 3, 3), dtype=np.int32)
    gt_cc, n_gt = label(gb, structure=struct)
    pr_cc, n_pr = label(pb, structure=struct)
    if n_gt == 0:
        return float("nan")

    scores = []
    matched_pr = set()
    for i in range(1, n_gt + 1):
        gm = (gt_cc == i)
        if int(gm.sum()) < min_gt_vox:
            continue
        ov_ids = np.unique(pr_cc[gm])
        ov_ids = ov_ids[ov_ids > 0]
        if len(ov_ids) == 0:
            scores.append(0.0)
            continue
        pm = np.isin(pr_cc, ov_ids)
        for oid in ov_ids:
            matched_pr.add(int(oid))
        inter = int((gm & pm).sum())
        scores.append(float(2 * inter / (gm.sum() + pm.sum())))

    # Unmatched predicted components count as 0.0 (BraTS 2023 FP lesion penalty)
    for j in range(1, n_pr + 1):
        if j not in matched_pr:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else float("nan")


def postprocess_pred(logits_np, temp=1.0, b_et=0.0, tau_cc=0.0, min_vox=0):
    """Subset-Aware MMA-LTS + Anatomically-Anchored Connected-Component FP Filter + ET<=TC<=WT hierarchy."""
    import numpy as np
    from scipy.ndimage import binary_dilation, label

    lg = logits_np.astype(np.float32, copy=False)
    # argmax(lg / temp + [0, 0, 0, b_et]) == argmax(lg + [0, 0, 0, b_et * temp]) for temp > 0
    non_et_max = lg[:3].max(axis=0)
    non_et_arg = lg[:3].argmax(axis=0).astype(np.uint8)
    et_mask = (lg[3] + float(b_et) * float(temp)) > non_et_max
    pred = np.where(et_mask, np.uint8(3), non_et_arg)

    if (tau_cc > 0.0 or min_vox > 0) and et_mask.any():
        # Crop to tight 3D bounding box of foreground (+2 pad) for ~20x faster scipy morphology/CC
        fg = pred > 0
        coords = np.argwhere(fg)
        lo = np.maximum(coords.min(axis=0) - 2, 0)
        hi = np.minimum(coords.max(axis=0) + 3, pred.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        sub_pred = pred[sl]
        sub_et = sub_pred == 3
        sub_lg = lg[(slice(None),) + sl] / float(temp)
        sub_lg[3] = sub_lg[3] + float(b_et)
        m = sub_lg.max(axis=0, keepdims=True)
        ex = np.exp(sub_lg - m)
        p_et = ex[3] / ex.sum(axis=0)
        anchor = binary_dilation((sub_pred == 1) | (sub_pred == 2), iterations=1)
        struct = np.ones((3, 3, 3), dtype=np.int32)
        cc, n_cc = label(sub_et, structure=struct)
        sub_non_et_arg = non_et_arg[sl]
        for cid in range(1, n_cc + 1):
            cm = cc == cid
            vol_c = int(cm.sum())
            peak_p = float(p_et[cm].max())
            touches_tumor = bool((cm & anchor).any())
            # Drop isolated low-confidence / unanchored micro-FP islands; preserve real tiny MET inside edema!
            if (peak_p < tau_cc) or (vol_c < min_vox and not touches_tumor):
                sub_pred[cm] = sub_non_et_arg[cm]
        pred[sl] = sub_pred
    return pred


def eval_case_metrics(pred, gt, compute_clinical=False):
    """Compute BraTS region Dice, ET prec/rec/vol, and optionally HD95 + Lesion-wise Dice."""
    import numpy as np

    regions = {"NCR": [1], "ED": [2], "ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}
    out = {}
    for k, labels in regions.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        out[k] = float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum()))
        if compute_clinical and k in ("ET", "TC", "WT"):
            out[f"{k}_hd95"] = compute_hd95(p, g)
            out[f"{k}_ldice"] = compute_lesionwise_dice(p, g)
    p, g = pred == 3, gt == 3
    tp, ps, gs = (p & g).sum(), p.sum(), g.sum()
    out["ET_rec"] = float(tp / gs) if gs else float("nan")
    out["ET_prec"] = float(tp / ps) if gs and ps else float("nan")
    out["ET_vol_pred"], out["ET_vol_gt"] = float(ps), float(gs)
    return out


def average_state_dicts(sd_list):
    """Shared-init Weight-Space Model Soup (uniform average of float tensors)."""
    import torch

    avg = {}
    for k in sd_list[0]:
        t0 = sd_list[0][k]
        if t0.is_floating_point():
            avg[k] = sum(sd[k].float() for sd in sd_list) / float(len(sd_list))
            avg[k] = avg[k].to(t0.dtype)
        else:
            avg[k] = t0.clone()
    return avg


def infer_logits(model, x_np, subset, pseudo_model=None, crop=128, tta=False, is_romebrats=True):
    """Sliding-window inference returning (4, D, H, W) float32 logits (with optional 8-flip 3D TTA)."""
    import sys
    sys.path.insert(0, "/app")
    from romebrats_w10 import apply_pseudo_t1c_multi
    import torch
    from monai.inferers import sliding_window_inference

    keep = torch.zeros(1, 4, device="cuda")
    keep[:, list(subset)] = 1.0
    xt_base = torch.from_numpy(x_np).cuda().float()[None] * keep[:, :, None, None, None]
    sw_bs = 2 if crop >= 128 else 4

    def run_once(xt):
        if is_romebrats:
            def pred_fn(patch):
                av = keep.expand(len(patch), -1)
                pin, lv = apply_pseudo_t1c_multi(patch, av, pseudo_model)
                return model(pin, avail=av, pseudo_lv=lv, return_aux=False, pure_rfm=True)
        else:
            def pred_fn(patch):
                out = model(patch)
                out = out[:, 0] if out.dim() == 6 else out
                return out[:, :4]

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return sliding_window_inference(xt, (crop,) * 3, sw_bs, pred_fn, overlap=0.25, mode="gaussian").float()[0]

    axes_list = FLIP_AXES if tta else [()]
    acc = None
    for axes in axes_list:
        x_in = xt_base.flip(axes) if axes else xt_base
        lg = run_once(x_in)
        if axes:
            lg = lg.flip([a - 1 for a in axes])
        acc = lg if acc is None else (acc + lg)
    return (acc / float(len(axes_list))).cpu().numpy()


def evidential_fuse_logits(logit_list):
    """Voxel-wise inverse-entropy (evidential) fusion of N seed logit volumes (4, D, H, W) on GPU (~50x faster)."""
    import math
    import torch

    stack = torch.stack([torch.from_numpy(lg).cuda(non_blocking=True) for lg in logit_list], dim=0)  # (N, 4, D, H, W)
    p = torch.softmax(stack, dim=1)
    ent = -(p * torch.log(p.clamp(min=1e-6))).sum(dim=1, keepdim=True)
    conf = (1.0 - ent / math.log(4.0)).clamp(0.05, 1.0).square()
    fused = (conf * stack).sum(dim=0) / conf.sum(dim=0)
    return fused.cpu().numpy()


def fit_val_postproc(val_logits_by_grp, yv):
    """Strictly val-fitted Subset-Aware MMA-LTS (temp + bias w/ L2 shrinkage) + Anatomically-Anchored CC filter."""
    import numpy as np

    def fast_obj(pr, y_ncr, y_et, y_tc, g_ncr, g_et, g_tc):
        p_ncr = pr == 1
        p_et = pr == 3
        p_tc = p_ncr | p_et
        d_et = (2.0 * (p_et & y_et).sum() / (p_et.sum() + g_et)) if g_et else 0.0
        d_ncr = (2.0 * (p_ncr & y_ncr).sum() / (p_ncr.sum() + g_ncr)) if g_ncr else 0.0
        d_tc = (2.0 * (p_tc & y_tc).sum() / (p_tc.sum() + g_tc)) if g_tc else 0.0
        return 0.70 * d_et + 0.15 * d_ncr + 0.15 * d_tc

    # 1. Fit (temp, b_et) per modality-count group with L2 shrinkage toward (1.0, 0.0) using precomputed non-ET max/arg
    grp_params = {}
    for gname, lg_list in val_logits_by_grp.items():
        cached = []
        for lg, y in zip(lg_list, yv):
            nem = lg[:3].max(axis=0)
            nea = lg[:3].argmax(axis=0).astype(np.uint8)
            # Tight bbox covering GT + any plausible ET candidate across grid (b_et*temp <= 0.8)
            roi = (y > 0) | (nea > 0) | ((lg[3] + 0.85) > nem)
            if not roi.any():
                continue
            c = np.argwhere(roi)
            lo, hi = c.min(axis=0), c.max(axis=0) + 1
            sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            ys = y[sl]
            y_ncr, y_et, y_tc = ys == 1, ys == 3, (ys == 1) | (ys == 3)
            cached.append((lg[3][sl], nem[sl], nea[sl], y_ncr, y_et, y_tc, int(y_ncr.sum()), int(y_et.sum()), int(y_tc.sum())))
        best_score, best_tb = -1.0, (1.0, 0.0)
        for temp in (0.85, 1.0, 1.15):
            for b_et in (-0.6, -0.3, 0.0, 0.3, 0.6):
                shift = b_et * temp
                scores = [
                    fast_obj(np.where((l3 + shift) > nem, np.uint8(3), nea), yn, ye, yt_, gn, ge, gt_)
                    for (l3, nem, nea, yn, ye, yt_, gn, ge, gt_) in cached
                ]
                reg = 0.002 * ((temp - 1.0) ** 2 + b_et ** 2)
                obj = (float(np.mean(scores)) if scores else 0.0) - reg
                if obj > best_score:
                    best_score, best_tb = obj, (temp, b_et)
        grp_params[gname] = {"temp": best_tb[0], "b_et": best_tb[1], "val_obj": best_score}

    # 2. Fit CC filter (tau_cc, min_vox) strictly on S2 (3-mod no-T1c) val logits (cropped tight bbox)
    s2_lgs = val_logits_by_grp["noT1c_3mod"]
    t3, b3 = grp_params["noT1c_3mod"]["temp"], grp_params["noT1c_3mod"]["b_et"]
    best_cc_score, best_cc = -1.0, (0.0, 0)
    for tau_cc in (0.0, 0.45, 0.55, 0.65):
        for min_vox in (0, 30, 80, 150):
            scores = []
            for lg, y in zip(s2_lgs, yv):
                pr = postprocess_pred(lg, temp=t3, b_et=b3, tau_cc=tau_cc, min_vox=min_vox)
                y_ncr, y_et, y_tc = y == 1, y == 3, (y == 1) | (y == 3)
                scores.append(fast_obj(pr, y_ncr, y_et, y_tc, int(y_ncr.sum()), int(y_et.sum()), int(y_tc.sum())))
            obj = float(np.mean(scores))
            if obj > best_cc_score + 1e-4:
                best_cc_score, best_cc = obj, (tau_cc, min_vox)
    return {"groups": grp_params, "cc": {"tau_cc": best_cc[0], "min_vox": best_cc[1], "val_obj": best_cc_score}}


def subset_group_name(subset):
    if 1 in subset:
        return "has_t1c"
    return f"noT1c_{len(subset)}mod"


def pack_results(cases_by_sub, df_test):
    import numpy as np

    out = []
    for s, cs in cases_by_sub:
        keys = list(cs[0].keys())
        out.append({
            "subset": "+".join(MODS[i] for i in s),
            "n_mods": len(s),
            "dice": {k: float(np.nanmean([c[k] for c in cs])) for k in keys},
            "per_category": {
                cat: {k: float(np.nanmean([c[k] for c, cc in zip(cs, df_test.category) if cc == cat])) for k in keys}
                for cat in sorted(df_test.category.unique())
            },
            "per_case": [{"prefix": p, **c} for p, c in zip(df_test.prefix, cs)],
        })
    full = out[0]["dice"]
    for r in out:
        r["rel_drop"] = {
            k: (full[k] - r["dice"][k]) / full[k] * 100.0 if (k in ("NCR", "ED", "ET", "TC", "WT") and full[k]) else float("nan")
            for k in ("NCR", "ED", "ET", "TC", "WT")
        }
    return out


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, volumes={"/out": vol}, timeout=5 * 3600)
def run_unified_eval(n_eval: int = 0, eval_baselines: bool = True, part: str = "all"):
    """Single-pass evaluation (part='all'|'seeds_ens'|'soup_baselines') with 30x tight-bbox HD95/LDice & GPU fusion."""
    import sys
    sys.path.insert(0, "/app")
    from pipeline3d import build_model
    from pretrain_w10 import build_pseudo_t1c_multi
    from romebrats_w9 import build_romebrats, load_kp_split
    import numpy as np
    import torch

    vol.reload()
    t0 = time.time()
    os.makedirs("/out/runs/w10", exist_ok=True)
    os.makedirs("/out/ckpt/w10", exist_ok=True)

    xv, yv, df_v = load_kp_split("val", n=n_eval)
    xt, yt, df_t = load_kp_split("test", n=n_eval)

    # Load frozen Multi-Subset Pseudo-T1c
    if os.path.exists(PSEUDO_MULTI_CKPT):
        pck = torch.load(PSEUDO_MULTI_CKPT, map_location="cuda", weights_only=False)
        pseudo_model = build_pseudo_t1c_multi(filters=pck.get("filters", (24, 48, 96, 192, 256))).cuda().eval()
        pseudo_model.load_state_dict(pck["state_dict"])
    elif n_eval > 0:
        pseudo_model = build_pseudo_t1c_multi().cuda().eval()
    else:
        raise FileNotFoundError(f"Missing {PSEUDO_MULTI_CKPT}")
    pseudo_model.requires_grad_(False)

    # Discover trained V2.5 128^3 checkpoints (seeds 0, 1, 2)
    seed_sds = []
    seed_ids = []
    for s in (0, 1, 2):
        ck = f"/out/ckpt/w10/romebrats__V25__128__seed{s}.pt"
        if os.path.exists(ck):
            seed_sds.append(torch.load(ck, map_location="cpu", weights_only=True))
            seed_ids.append(s)
    if not seed_sds and n_eval > 0:
        # Smoke test fallback
        m_tmp = build_romebrats(ds=True)
        seed_sds = [m_tmp.state_dict()]
        seed_ids = [0]
    assert seed_sds, "No V2.5 128^3 checkpoints found under /out/ckpt/w10/"
    print(f"[W10 EVAL] Loaded {len(seed_sds)} V2.5 seeds: {seed_ids}", flush=True)

    model = build_romebrats(ds=True).cuda().eval()

    # --- 1. Shared-Init Weight-Space Model Soup (1x cost) ---
    soup_sd = average_state_dicts(seed_sds)
    torch.save(soup_sd, "/out/ckpt/w10/romebrats__V25__soup3.pt")

    def eval_single_romebrats(sd, tag, run_tta_s2_full=False, fit_pp=False):
        model.load_state_dict(sd)
        model.eval()
        pp_cfg = None
        if fit_pp:
            # Fit Subset-Aware MMA-LTS + CC filter strictly on KP val (4 representative groups)
            val_reps = {"has_t1c": FULL_SUBSET, "noT1c_3mod": S2_SUBSET, "noT1c_2mod": (0, 3), "noT1c_1mod": (3,)}
            val_lgs = {g: [infer_logits(model, x, sub, pseudo_model, crop=128, tta=False) for x in xv] for g, sub in val_reps.items()}
            pp_cfg = fit_val_postproc(val_lgs, yv)
            print(f"[W10 PP {tag}] val-fitted: {pp_cfg}", flush=True)

        raw_by_sub, pp_by_sub, tta_by_sub = [], [], []
        for sub in SUBSETS:
            gname = subset_group_name(sub)
            clin = sub in (FULL_SUBSET, S2_SUBSET)
            raw_cs, pp_cs, tta_cs = [], [], []
            for x, y in zip(xt, yt):
                lg = infer_logits(model, x, sub, pseudo_model, crop=128, tta=False)
                raw_cs.append(eval_case_metrics(lg.argmax(0).astype(np.uint8), y, compute_clinical=clin))
                if pp_cfg is not None:
                    gp = pp_cfg["groups"][gname]
                    tau = pp_cfg["cc"]["tau_cc"] if gname.startswith("noT1c") else 0.0
                    mv = pp_cfg["cc"]["min_vox"] if gname.startswith("noT1c") else 0
                    pr_pp = postprocess_pred(lg, temp=gp["temp"], b_et=gp["b_et"], tau_cc=tau, min_vox=mv)
                    pp_cs.append(eval_case_metrics(pr_pp, y, compute_clinical=clin))
                if run_tta_s2_full and clin:
                    lg_t = infer_logits(model, x, sub, pseudo_model, crop=128, tta=True)
                    if pp_cfg is not None:
                        gp = pp_cfg["groups"][gname]
                        tau = pp_cfg["cc"]["tau_cc"] if gname.startswith("noT1c") else 0.0
                        mv = pp_cfg["cc"]["min_vox"] if gname.startswith("noT1c") else 0
                        pr_t = postprocess_pred(lg_t, temp=gp["temp"], b_et=gp["b_et"], tau_cc=tau, min_vox=mv)
                    else:
                        pr_t = lg_t.argmax(0).astype(np.uint8)
                    tta_cs.append(eval_case_metrics(pr_t, y, compute_clinical=True))
            raw_by_sub.append((sub, raw_cs))
            if pp_cfg is not None:
                pp_by_sub.append((sub, pp_cs))
            if run_tta_s2_full and clin:
                tta_by_sub.append((sub, tta_cs))

        out = {
            "model": "romebrats", "mode": tag, "crop": 128, "n_test": len(xt),
            "results": pack_results(raw_by_sub, df_t),
        }
        if pp_cfg is not None:
            out["pp_cfg"] = pp_cfg
            out["results_cal"] = pack_results(pp_by_sub, df_t)
        if tta_by_sub:
            out["results_tta8"] = pack_results(tta_by_sub, df_t)
        with open(f"/out/runs/w10/romebrats__{tag}.json", "w") as f:
            json.dump(out, f)
        r_s2 = [r for r in out["results"] if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
        r_fu = out["results"][0]["dice"]
        print(f"[DONE {tag}] Full ET={r_fu['ET']*100:.2f}% (HD95={r_fu.get('ET_hd95', float('nan')):.1f}) | "
              f"S2 ET={r_s2['ET']*100:.2f}% NCR={r_s2['NCR']*100:.2f}% LDice={r_s2.get('ET_ldice', float('nan'))*100:.2f}%", flush=True)
        return out

    summary = {}
    # --- 1. Evaluate 3 individual seeds + Mode B (Evidential Ensemble) in ONE shared forward pass ---
    if part in ("all", "seeds_ens"):
        models_ens = []
        for sd in seed_sds:
            m = build_romebrats(ds=True).cuda().eval()
            m.load_state_dict(sd)
            models_ens.append(m)

        seed_tags = ["V25" if sid == 0 else f"V25__seed{sid}" for sid in seed_ids]
        val_reps = {"has_t1c": FULL_SUBSET, "noT1c_3mod": S2_SUBSET, "noT1c_2mod": (0, 3), "noT1c_1mod": (3,)}
        val_lgs_seeds = [{g: [] for g in val_reps} for _ in seed_ids]
        val_lgs_ens = {g: [] for g in val_reps}
        for g, sub in val_reps.items():
            for x in xv:
                lgs = [infer_logits(m, x, sub, pseudo_model, crop=128, tta=False) for m in models_ens]
                for idx, lg in enumerate(lgs):
                    val_lgs_seeds[idx][g].append(lg)
                if len(lgs) >= 2:
                    val_lgs_ens[g].append(evidential_fuse_logits(lgs))

        pp_seeds = [fit_val_postproc(val_lgs_seeds[idx], yv) for idx in range(len(seed_ids))]
        for tag, ppc in zip(seed_tags, pp_seeds):
            print(f"[W10 PP {tag}] val-fitted: {ppc}", flush=True)
        del val_lgs_seeds

        pp_ens = None
        if len(seed_sds) >= 2:
            pp_ens = fit_val_postproc(val_lgs_ens, yv)
            print(f"[W10 PP ens3] val-fitted: {pp_ens}", flush=True)
        del val_lgs_ens

        seed_raw_by_sub = [[] for _ in seed_ids]
        seed_pp_by_sub = [[] for _ in seed_ids]
        ens_raw_by_sub, ens_pp_by_sub, ens_tta_by_sub = [], [], []

        for si, sub in enumerate(SUBSETS):
            ts_sub = time.time()
            gname = subset_group_name(sub)
            clin = sub in (FULL_SUBSET, S2_SUBSET)
            s_raw = [[] for _ in seed_ids]
            s_pp = [[] for _ in seed_ids]
            e_raw, e_pp, e_tta = [], [], []
            for x, y in zip(xt, yt):
                lgs = [infer_logits(m, x, sub, pseudo_model, crop=128, tta=False) for m in models_ens]
                for idx, lg in enumerate(lgs):
                    s_raw[idx].append(eval_case_metrics(lg.argmax(0).astype(np.uint8), y, compute_clinical=clin))
                    gp = pp_seeds[idx]["groups"][gname]
                    tau = pp_seeds[idx]["cc"]["tau_cc"] if gname.startswith("noT1c") else 0.0
                    mv = pp_seeds[idx]["cc"]["min_vox"] if gname.startswith("noT1c") else 0
                    pr_pp = postprocess_pred(lg, temp=gp["temp"], b_et=gp["b_et"], tau_cc=tau, min_vox=mv)
                    s_pp[idx].append(eval_case_metrics(pr_pp, y, compute_clinical=clin))
                if pp_ens is not None:
                    lg_e = evidential_fuse_logits(lgs)
                    e_raw.append(eval_case_metrics(lg_e.argmax(0).astype(np.uint8), y, compute_clinical=clin))
                    gp_e = pp_ens["groups"][gname]
                    tau_e = pp_ens["cc"]["tau_cc"] if gname.startswith("noT1c") else 0.0
                    mv_e = pp_ens["cc"]["min_vox"] if gname.startswith("noT1c") else 0
                    e_pp.append(eval_case_metrics(postprocess_pred(lg_e, gp_e["temp"], gp_e["b_et"], tau_e, mv_e), y, compute_clinical=clin))
                    if clin:
                        lg_et = evidential_fuse_logits([infer_logits(m, x, sub, pseudo_model, crop=128, tta=True) for m in models_ens])
                        e_tta.append(eval_case_metrics(postprocess_pred(lg_et, gp_e["temp"], gp_e["b_et"], tau_e, mv_e), y, compute_clinical=True))
            for idx in range(len(seed_ids)):
                seed_raw_by_sub[idx].append((sub, s_raw[idx]))
                seed_pp_by_sub[idx].append((sub, s_pp[idx]))
            if pp_ens is not None:
                ens_raw_by_sub.append((sub, e_raw))
                ens_pp_by_sub.append((sub, e_pp))
                if clin:
                    ens_tta_by_sub.append((sub, e_tta))
            sname = "+".join(MODS[i] for i in sub)
            print(f"[seeds_ens {si+1}/15] {sname} done in {time.time()-ts_sub:.1f}s", flush=True)

        for idx, tag in enumerate(seed_tags):
            out_s = {
                "model": "romebrats", "mode": tag, "crop": 128, "n_test": len(xt),
                "pp_cfg": pp_seeds[idx],
                "results": pack_results(seed_raw_by_sub[idx], df_t),
                "results_cal": pack_results(seed_pp_by_sub[idx], df_t),
            }
            with open(f"/out/runs/w10/romebrats__{tag}.json", "w") as f:
                json.dump(out_s, f)
            r_s2 = [r for r in out_s["results"] if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
            r_fu = out_s["results"][0]["dice"]
            print(f"[DONE {tag}] Full ET={r_fu['ET']*100:.2f}% (HD95={r_fu.get('ET_hd95', float('nan')):.1f}) | "
                  f"S2 ET={r_s2['ET']*100:.2f}% NCR={r_s2['NCR']*100:.2f}% LDice={r_s2.get('ET_ldice', float('nan'))*100:.2f}%", flush=True)
            summary[tag] = r_fu["ET"]

        if pp_ens is not None:
            out_ens = {
                "model": "romebrats", "mode": "V25_evid_ens3", "crop": 128, "n_test": len(xt),
                "pp_cfg": pp_ens, "results": pack_results(ens_raw_by_sub, df_t),
                "results_cal": pack_results(ens_pp_by_sub, df_t), "results_tta8": pack_results(ens_tta_by_sub, df_t),
            }
            with open("/out/runs/w10/romebrats__V25_evid_ens3.json", "w") as f:
                json.dump(out_ens, f)
            r_s2 = [r for r in out_ens["results_cal"] if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
            r_t2 = [r for r in out_ens["results_tta8"] if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
            print(f"[DONE V25_evid_ens3] S2 PP={r_s2['ET']*100:.2f}% | S2 TTA8={r_t2['ET']*100:.2f}% NCR={r_t2['NCR']*100:.2f}%", flush=True)
            summary["V25_evid_ens3"] = out_ens["results"][0]["dice"]["ET"]
        del models_ens
        vol.commit()

    # --- 2. Mode A (1x cost): Shared-Init 3-Seed Weight-Space Model Soup (+ PP + 8-Flip TTA on Full & S2) ---
    if part in ("all", "soup_baselines"):
        if len(seed_sds) >= 2:
            res_soup = eval_single_romebrats(soup_sd, tag="V25_soup3", run_tta_s2_full=True, fit_pp=True)
            summary["V25_soup3"] = res_soup["results"][0]["dice"]["ET"]
            vol.commit()

        # --- 4. Fair Scaled Baselines (1-seed M3AE-16k & RFNet_n-16k) ---
        if eval_baselines:
            for arch in ("m3ae", "rfnet3d"):
                ck = f"/out/ckpt/w10/{arch}__w10_16k__seed0.pt"
                if not os.path.exists(ck):
                    continue
                bm = build_model(arch, ds=True).cuda().eval()
                bm.load_state_dict(torch.load(ck, map_location="cuda", weights_only=True))
                raw_by_sub = []
                for si, sub in enumerate(SUBSETS):
                    clin = sub in (FULL_SUBSET, S2_SUBSET)
                    cs = [eval_case_metrics(infer_logits(bm, x, sub, None, crop=128, tta=False, is_romebrats=False).argmax(0).astype(np.uint8), y, compute_clinical=clin) for x, y in zip(xt, yt)]
                    raw_by_sub.append((sub, cs))
                out_b = {"model": arch, "mode": "w10_16k", "crop": 128, "n_test": len(xt), "results": pack_results(raw_by_sub, df_t)}
                with open(f"/out/runs/w10/{arch}__w10_16k.json", "w") as f:
                    json.dump(out_b, f)
                r_s2 = [r for r in out_b["results"] if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
                print(f"[DONE Baseline {arch}] Full ET={out_b['results'][0]['dice']['ET']*100:.2f}% | S2 ET={r_s2['ET']*100:.2f}% NCR={r_s2['NCR']*100:.2f}%", flush=True)
                del bm
                vol.commit()

    vol.commit()
    elapsed = (time.time() - t0) / 60.0
    print(f"[W10 UNIFIED EVAL COMPLETE ({part})] elapsed={elapsed:.1f}m summary={summary}", flush=True)
    return {"part": part, "elapsed_min": elapsed, "summary": summary}


@app.local_entrypoint()
def main(smoke: bool = False, spawn: bool = False, spawn_parallel: bool = False):
    if smoke:
        print("Running 2-patient smoke test for src/eval_w10.py...", flush=True)
        print(run_unified_eval.remote(n_eval=2, eval_baselines=False, part="all"))
        return
    if spawn_parallel:
        h1 = run_unified_eval.spawn(n_eval=0, eval_baselines=False, part="seeds_ens")
        h2 = run_unified_eval.spawn(n_eval=0, eval_baselines=True, part="soup_baselines")
        print(f"Spawned parallel Week 10 eval: seeds_ens={h1.object_id}, soup_baselines={h2.object_id}")
        return
    if spawn:
        h = run_unified_eval.spawn(n_eval=0, eval_baselines=True, part="all")
        print(f"Spawned unified Week 10 eval: {h.object_id}")
        return
    print("Pass --smoke, --spawn, or --spawn-parallel (with --detach).")
