"""Week 10 Tahap 1 pretraining on clean dataset_xd.csv (2,320 train patients, 0% val/test overlap).

Designed to run in parallel on Modal profile `arasayang` (holds 2,403 prepped xd volumes; ~$2.58 total):
  W10.1a  pseudo_t1c_multi_xd  : Multi-subset heteroscedastic Pseudo-T1c (6ch: 3 MRI + 3 avail mask -> mu, log_var)
                                 trained across all 7 non-empty subsets of (T1n, T2w, T2f)
  W10.1b  mae_romebrats_xd     : Clean Shared-Init Dual-Branch MAE Pretraining of RoMEBraTSNet backbone
                                 (enables linear-mode-connected 3-seed Weight-Space Model Soup at 1x cost)
  W10.1t  teacher_4seq_128_xd  : Resume existing Week 9 teacher_4seq_xd.pt (+4k iters at 128^3; saves ~$1.1 vs scratch)

Usage:
  MODAL_PROFILE=arasayang modal run src/pretrain_w10.py --smoke
  MODAL_PROFILE=arasayang modal run --detach src/pretrain_w10.py --spawn
"""
import json
import os
import time

import modal

MODS = ["t1n", "t1c", "t2w", "t2f"]
NO_T1C_SUBSETS = [
    (0, 2, 3),  # S2 (3-mod)
    (0, 2), (0, 3), (2, 3),  # 2-mod
    (0,), (2,), (3,),  # 1-mod
]
# Weighted sampling: 40% S2, 40% 2-mod (~13.3% each), 20% 1-mod (~6.7% each)
NO_T1C_PROBS = [0.40, 0.1333, 0.1333, 0.1334, 0.0667, 0.0667, 0.0666]

XD_CSV = "/data/dataset_xd.csv"
KP_CSV = "/data/dataset.csv"
XD_MEM = 81920
GPU = "A100-40GB"
CAT_WEIGHTS = {"GLI": 0.30, "MEN": 0.30, "MET": 0.40}

app = modal.App("brats3d-w10-pretrain")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "monai==1.4.0", "nibabel", "numpy<2.2", "pandas", "schedulefree")
    .add_local_file("brain_segmentation/dataset.csv", KP_CSV)
    .add_local_file("data/dataset_xd.csv", XD_CSV)
    .add_local_file("src/romebrats_w9.py", "/app/romebrats_w9.py")
)


def build_pseudo_t1c_multi(filters=(24, 48, 96, 192, 256)):
    """Multi-subset 3D DynUNet: 6ch (T1n, T2w, T2f + 3 avail masks) -> 2ch (mu_T1c, log_var_T1c)."""
    from monai.networks.nets import DynUNet

    return DynUNet(
        spatial_dims=3,
        in_channels=6,
        out_channels=2,
        kernel_size=[3] * 5,
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2] * 4,
        filters=list(filters),
        norm_name="instance",
        res_block=True,
        deep_supervision=False,
    )


def build_super_teacher(ds=True):
    from monai.networks.nets import DynUNet

    return DynUNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        kernel_size=[3] * 5,
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2] * 4,
        filters=[32, 64, 128, 256, 320],
        norm_name="instance",
        res_block=True,
        deep_supervision=ds,
        deep_supr_num=2,
    )


def load_clean_xd_train(n=0):
    """Load clean dataset_xd train volumes with strict 0% KP val/test subject-level overlap assertion."""
    import numpy as np
    import pandas as pd

    df_kp = pd.read_csv(KP_CSV)
    forbidden = set(df_kp[df_kp.split.isin(["val", "test"])].prefix)
    forbidden_subj = {"-".join(p.split("-")[:3]) for p in forbidden}

    df = pd.read_csv(XD_CSV)
    df = df[df.split == "train"].reset_index(drop=True)
    subjs = df.prefix.map(lambda p: "-".join(p.split("-")[:3]))
    leaked = df.prefix.isin(forbidden) | subjs.isin(forbidden_subj)
    if leaked.any():
        df = df[~leaked].reset_index(drop=True)

    ok = [os.path.exists(f"/out/prep/{p}.npz") for p in df.prefix]
    df = df[ok].reset_index(drop=True)
    if n:
        parts = [df[df.category == c].head(max(1, n // 3)) for c in ("GLI", "MEN", "MET")]
        df = pd.concat(parts, ignore_index=True)

    xs, ys = [], []
    for p in df.prefix:
        d = np.load(f"/out/prep/{p}.npz")
        xs.append(d["x"])
        ys.append(d["y"])

    counts = df.category.value_counts().to_dict()
    w = df.category.map(lambda c: CAT_WEIGHTS[c] / counts[c]).to_numpy(dtype=np.float64)
    p_vol = w / w.sum()
    print(f"Loaded {len(xs)} clean xd train volumes: {counts} | weights={CAT_WEIGHTS}", flush=True)
    return xs, ys, df, p_vol


def load_kp_split(split, n=0):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(KP_CSV)
    df = df[df.split == split].reset_index(drop=True)
    if n:
        df = df.head(n)
    xs, ys = [], []
    for p in df.prefix:
        d = np.load(f"/out/prep/{p}.npz")
        xs.append(d["x"])
        ys.append(d["y"])
    return xs, ys, df


def load_balanced_kp_train(n=0):
    import numpy as np

    xs, ys, df = load_kp_split("train", n=n)
    counts = df.category.value_counts().to_dict()
    w = df.category.map(lambda c: CAT_WEIGHTS[c] / counts[c]).to_numpy(dtype=np.float64)
    p_vol = w / w.sum()
    print(f"Loaded {len(xs)} KP train volumes: {counts} | weights={CAT_WEIGHTS}", flush=True)
    return xs, ys, df, p_vol


def sample_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol, crop=96, batch_size=2):
    import numpy as np

    xb, yb = [], []
    for _ in range(batch_size):
        i = int(rng.choice(len(xs), p=p_vol))
        x, y = xs[i], ys[i]
        pad = [(0, max(0, crop - s)) for s in y.shape]
        if any(p[1] for p in pad):
            x, y = np.pad(x, [(0, 0)] + pad), np.pad(y, pad)
        u = rng.random()
        fg = et_list[i] if (u < 0.25 and len(et_list[i])) else (wt_list[i] if (u < 0.60 and len(wt_list[i])) else None)
        if fg is not None and len(fg):
            c = fg[int(rng.integers(len(fg)))]
            lo = [int(np.clip(c[a] - crop // 2, 0, y.shape[a] - crop)) for a in range(3)]
        else:
            lo = [int(rng.integers(y.shape[a] - crop + 1)) for a in range(3)]
        sl = tuple(slice(a, a + crop) for a in lo)
        xb.append(x[(slice(None),) + sl])
        yb.append(y[sl])
    return np.stack(xb), np.stack(yb)


def grad3d_l1(pred, target, weight):
    loss = 0.0
    for dim in (2, 3, 4):
        dp = pred.narrow(dim, 1, pred.shape[dim] - 1) - pred.narrow(dim, 0, pred.shape[dim] - 1)
        dt = target.narrow(dim, 1, target.shape[dim] - 1) - target.narrow(dim, 0, target.shape[dim] - 1)
        w = weight.narrow(dim, 1, weight.shape[dim] - 1)
        loss = loss + (w * (dp - dt).abs()).sum() / w.sum().clamp(min=1.0)
    return loss / 3.0


def region_dice(pred, gt):
    import numpy as np

    regions = {"NCR": [1], "ED": [2], "ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}
    out = {}
    for k, labels in regions.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        out[k] = float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum()))
    return out


@app.function(image=image, gpu=GPU, cpu=4, memory=XD_MEM, volumes={"/out": vol}, timeout=4 * 3600)
def train_pseudo_t1c_multi(iters: int = 10000, n_train: int = 0, n_val: int = 0, seed: int = 0):
    """W10.1a: Multi-subset heteroscedastic Pseudo-T1c synthesizer across all 7 non-T1c subsets."""
    import numpy as np
    import schedulefree
    import torch
    from monai.inferers import sliding_window_inference

    crop, bs = 96, 2
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, _, p_vol = load_clean_xd_train(n=n_train)
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]
    et_list = [np.argwhere(y == 3)[::10] for y in ys]

    model = build_pseudo_t1c_multi().cuda()
    # Warm-start from Week 9 pseudo_t1c_xd if available (copy 3 MRI input conv weights, zero-init 3 mask channels)
    w9_ckpt = "/out/ckpt/pseudo_t1c_xd.pt"
    if os.path.exists(w9_ckpt) and n_train == 0:
        sd9 = torch.load(w9_ckpt, map_location="cuda", weights_only=False)["state_dict"]
        sd10 = model.state_dict()
        loaded = 0
        for k, v in sd9.items():
            if k in sd10 and sd10[k].shape == v.shape:
                sd10[k] = v
                loaded += 1
            elif k in sd10 and v.dim() == 5 and v.shape[1] == 3 and sd10[k].shape[1] == 6:
                sd10[k][:, :3] = v
                sd10[k][:, 3:] = 0.0
                loaded += 1
        model.load_state_dict(sd10)
        print(f"[W10.1a] Warm-started {loaded} tensors from Week 9 pseudo_t1c_xd.pt", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=8e-4, warmup_steps=max(1, int(0.05 * iters)), weight_decay=1e-4)
    opt.train()

    idx_map = {0: 0, 2: 1, 3: 2}
    history = []
    t0 = time.time()
    t_fit = t0
    for it in range(iters):
        xb_np, yb_np = sample_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol, crop=crop, batch_size=bs)
        xb = torch.from_numpy(xb_np).cuda().float()
        yb = torch.from_numpy(yb_np).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)

        brain = (xb.abs().amax(1, keepdim=True) > 0).float()
        x_non = xb[:, [0, 2, 3]]
        # Sample non-T1c modality subset per item
        mask3 = torch.zeros(bs, 3, device="cuda")
        for b in range(bs):
            sub = NO_T1C_SUBSETS[int(rng.choice(len(NO_T1C_SUBSETS), p=NO_T1C_PROBS))]
            for m in sub:
                mask3[b, idx_map[m]] = 1.0
        jitter = 1.0 + 0.08 * torch.randn(bs, 3, 1, 1, 1, device="cuda")
        m_map = mask3[:, :, None, None, None].expand(-1, -1, crop, crop, crop)
        x_masked = (x_non * jitter) * m_map * brain
        x_in = torch.cat([x_masked, m_map * brain], dim=1)  # (B, 6, D, H, W)
        t1c = xb[:, 1:2]

        w = torch.full_like(t1c, 0.05)
        w = torch.where(brain > 0, torch.ones_like(w), w)
        w = torch.where(yb[:, None] > 0, torch.full_like(w, 5.0), w)
        w = torch.where(yb[:, None] == 3, torch.full_like(w, 10.0), w)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x_in)
        mu = out[:, 0:1].float() * brain
        lv = out[:, 1:2].float().clamp(-4.0, 4.0)

        l1 = (w * (t1c - mu).abs()).sum() / w.sum().clamp(min=1.0)
        nll = 0.5 * (w * (torch.exp(-lv) * (t1c - mu) ** 2 + lv)).sum() / w.sum().clamp(min=1.0)
        g_loss = grad3d_l1(mu, t1c, w)
        loss = l1 + 0.25 * nll + 0.5 * g_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == 4 and iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 250 == 0 or it + 1 == iters:
            rec = {"iter": it + 1, "loss": float(loss.detach()), "l1": float(l1.detach()), "nll": float(nll.detach())}
            history.append(rec)
            print("[W10.1a]", rec, flush=True)

    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(iters - 5 if iters > 5 else iters, 1)
    opt.eval()
    model.eval()
    del xs, ys, wt_list, et_list

    # Evaluate on KP val across 3 representative subsets: S2 (3-mod), T2w+T2f (2-mod), T2f (1-mod)
    t_eval = time.time()
    xv, yv, df_v = load_kp_split("val", n=n_val)
    eval_subs = {"t1n+t2w+t2f": (0, 2, 3), "t2w+t2f": (2, 3), "t1n+t2f": (0, 3), "t2f": (3,)}
    val_by_sub = {}
    for sname, sub in eval_subs.items():
        m3 = torch.zeros(1, 3, device="cuda")
        for m in sub:
            m3[0, idx_map[m]] = 1.0
        rows = []
        for x, y in zip(xv, yv):
            xt = torch.from_numpy(x).cuda().float()[None]
            brain = (xt.abs().amax(1, keepdim=True) > 0).float()
            mm = m3[:, :, None, None, None].expand(-1, -1, xt.shape[2], xt.shape[3], xt.shape[4])
            xin = torch.cat([xt[:, [0, 2, 3]] * mm, mm * brain], dim=1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred = sliding_window_inference(xin, (crop,) * 3, 4, model, overlap=0.25, mode="gaussian").float()
            mu = (pred[0, 0] * brain[0, 0]).cpu().numpy()
            sig = np.exp(0.5 * pred[0, 1].clamp(-4.0, 4.0).cpu().numpy())
            gt = x[1].astype(np.float32)
            bm = brain[0, 0].cpu().numpy() > 0
            et = y == 3
            err = np.abs(mu - gt)
            corr = float(np.corrcoef(sig[bm].ravel(), err[bm].ravel())[0, 1]) if bm.sum() > 10 else float("nan")
            rows.append({
                "mae_brain": float(err[bm].mean()),
                "mae_et": float(err[et].mean()) if et.any() else float("nan"),
                "sig_et": float(sig[et].mean()) if et.any() else float("nan"),
                "sig_err_corr": corr,
            })
        val_by_sub[sname] = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}

    suffix = f"_smoke{iters}" if n_train else ""
    ckpt_path = f"/out/ckpt/pseudo_t1c_multi_xd{suffix}.pt"
    run_path = f"/out/runs/pseudo_t1c_multi_xd{suffix}.json"
    os.makedirs("/out/ckpt", exist_ok=True)
    os.makedirs("/out/runs", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "filters": [24, 48, 96, 192, 256], "in_channels": 6,
                "iters": iters, "seed": seed, "val_by_sub": val_by_sub}, ckpt_path)
    out = {
        "job": "pseudo_t1c_multi_xd", "iters": iters, "seed": seed, "n_params": n_params,
        "sec_per_it": sec_per_it, "train_sec": train_sec, "eval_sec": time.time() - t_eval,
        "val_by_sub": val_by_sub, "history": history, "ckpt_path": ckpt_path,
    }
    with open(run_path, "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[W10.1a DONE] train={train_sec/60:.1f}m s/it={sec_per_it:.3f} val={val_by_sub}", flush=True)
    return {k: v for k, v in out.items() if k != "history"}


@app.function(image=image, gpu=GPU, cpu=4, memory=XD_MEM, volumes={"/out": vol}, timeout=4 * 3600)
def train_mae_shared_init(iters: int = 10000, n_train: int = 0, seed: int = 0):
    """W10.1b: Clean Shared-Init Dual-Branch MAE Pretraining of RoMEBraTSNet on 2,320 xd volumes."""
    import sys
    sys.path.insert(0, "/app")
    from romebrats_w9 import build_romebrats
    import numpy as np
    import schedulefree
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    crop, bs = 96, 2
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, _, p_vol = load_clean_xd_train(n=n_train)
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]
    et_list = [np.argwhere(y == 3)[::10] for y in ys]

    backbone = build_romebrats(ds=False).cuda()
    # Lightweight reconstruction heads (discarded after pretraining; backbone stays untouched!)
    recon_rfm = nn.Conv3d(16, 4, 1).cuda()
    recon_uni = nn.Conv3d(24, 4, 1).cuda()

    # Hook decoder outputs y_rfm & y_uni without altering RoMEBraTSNet definition
    feats = {}
    h1 = backbone.rfm_head.register_forward_pre_hook(lambda m, inp: feats.__setitem__("rfm", inp[0]))
    h2 = backbone.uni_head.register_forward_pre_hook(lambda m, inp: feats.__setitem__("uni", inp[0]))

    params = list(backbone.parameters()) + list(recon_rfm.parameters()) + list(recon_uni.parameters())
    n_params = sum(p.numel() for p in backbone.parameters())
    opt = schedulefree.AdamWScheduleFree(params, lr=1e-3, warmup_steps=max(1, int(0.05 * iters)), weight_decay=1e-4)
    opt.train()

    history = []
    t0 = time.time()
    t_fit = t0
    for it in range(iters):
        xb_np, yb_np = sample_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol, crop=crop, batch_size=bs)
        xb = torch.from_numpy(xb_np).cuda().float()
        yb = torch.from_numpy(yb_np).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)

        brain = (xb.abs().amax(1, keepdim=True) > 0).float()
        # Random modality dropout (keep 1..3 modalities, always dropping >=1 so cross-modal reconstruction is forced)
        avail = torch.zeros(bs, 4, device="cuda")
        for b in range(bs):
            k_keep = int(rng.choice([1, 2, 3], p=[0.20, 0.35, 0.45]))
            keep_idx = rng.choice(4, size=k_keep, replace=False)
            avail[b, keep_idx] = 1.0
        # Plus 3D 16^3 block spatial masking (40% masked) on present modalities (M3AE-style)
        grid = (torch.rand(bs, 1, crop // 16, crop // 16, crop // 16, device="cuda") > 0.40).float()
        sp_mask = F.interpolate(grid, size=(crop, crop, crop), mode="nearest")
        x_masked = xb * avail[:, :, None, None, None] * sp_mask

        # Tumor-aware reconstruction weighting so encoder focuses capacity on lesion morphology
        w = torch.where(brain > 0, torch.ones_like(brain), torch.full_like(brain, 0.05))
        w = torch.where(yb[:, None] > 0, torch.full_like(w, 4.0), w)
        w = torch.where(yb[:, None] == 3, torch.full_like(w, 8.0), w)
        w4 = w.expand(-1, 4, -1, -1, -1)

        opt.zero_grad(set_to_none=True)
        feats.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = backbone(x_masked, avail=avail, return_aux=False, pure_rfm=True)
            pred_rfm = recon_rfm(feats["rfm"]).float() * brain
            pred_uni = recon_uni(feats["uni"]).float() * brain

        l_rfm = (w4 * (pred_rfm - xb).abs()).sum() / w4.sum().clamp(min=1.0)
        l_uni = (w4 * (pred_uni - xb).abs()).sum() / w4.sum().clamp(min=1.0)
        loss = l_rfm + l_uni
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 12.0)
        opt.step()

        if it == 4 and iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 250 == 0 or it + 1 == iters:
            rec = {"iter": it + 1, "loss": float(loss.detach()), "rfm": float(l_rfm.detach()), "uni": float(l_uni.detach())}
            history.append(rec)
            print("[W10.1b MAE]", rec, flush=True)

    h1.remove()
    h2.remove()
    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(iters - 5 if iters > 5 else iters, 1)
    opt.eval()
    backbone.eval()

    # Export ONLY encoder/decoder/fusion backbone weights (exclude task seg heads & routers so fine-tuning starts clean)
    skip_prefixes = ("rfm_head.", "uni_head.", "rfm_ds.", "uni_ds.", "g_router.", "s_router.", "proj_bot.", "proj_dec.")
    shared_sd = {k: v.cpu() for k, v in backbone.state_dict().items() if not k.startswith(skip_prefixes)}

    suffix = f"_smoke{iters}" if n_train else ""
    ckpt_path = f"/out/ckpt/mae_romebrats_xd{suffix}.pt"
    run_path = f"/out/runs/mae_romebrats_xd{suffix}.json"
    os.makedirs("/out/ckpt", exist_ok=True)
    os.makedirs("/out/runs", exist_ok=True)
    torch.save({"state_dict": shared_sd, "iters": iters, "seed": seed, "n_tensors": len(shared_sd)}, ckpt_path)
    out = {
        "job": "mae_romebrats_xd", "iters": iters, "seed": seed, "n_params": n_params,
        "n_shared_tensors": len(shared_sd), "sec_per_it": sec_per_it, "train_sec": train_sec,
        "final_loss": history[-1]["loss"] if history else float("nan"), "history": history, "ckpt_path": ckpt_path,
    }
    with open(run_path, "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[W10.1b DONE] train={train_sec/60:.1f}m s/it={sec_per_it:.3f} tensors={len(shared_sd)} loss={out['final_loss']:.4f}", flush=True)
    return {k: v for k, v in out.items() if k != "history"}


@app.function(image=image, gpu=GPU, cpu=4, memory=XD_MEM, volumes={"/out": vol}, timeout=4 * 3600)
def finetune_teacher_128(extra_iters: int = 4000, n_train: int = 0, n_eval: int = 0, seed: int = 0):
    """W10.1t: Resume Week 9 teacher_4seq_xd.pt (12k @96^3) for +4k iters at 128^3 resolution."""
    import numpy as np
    import schedulefree
    import torch
    import torch.nn.functional as F
    from monai.inferers import sliding_window_inference

    crop, bs = 128, 2
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, _, p_vol = load_clean_xd_train(n=n_train)
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]
    et_list = [np.argwhere(y == 3)[::10] for y in ys]

    model = build_super_teacher(ds=True).cuda()
    base_ckpt = "/out/ckpt/teacher_4seq_xd.pt"
    if os.path.exists(base_ckpt):
        model.load_state_dict(torch.load(base_ckpt, map_location="cuda", weights_only=True))
        print(f"[W10.1t] Loaded base Week 9 teacher from {base_ckpt}", flush=True)
    elif n_train > 0:
        print("[W10.1t SMOKE] Base teacher not found, using random init for smoke test", flush=True)
    else:
        raise FileNotFoundError(f"Missing {base_ckpt}")

    opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=3e-4, warmup_steps=max(1, int(0.05 * extra_iters)), weight_decay=1e-4)
    opt.train()
    cls_w = torch.tensor([1.0, 1.5, 1.0, 1.5], device="cuda")

    def seg_loss(logits, yb):
        t = F.one_hot(yb, 4).movedim(-1, 1).float()
        p = logits.softmax(1)
        vw = cls_w[yb]
        ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1)
        dice = 1.0 - (2.0 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
        return (ce + (dice * cls_w[None]).sum(1) / cls_w.sum()).mean()

    history = []
    t0 = time.time()
    t_fit = t0
    for it in range(extra_iters):
        xb_np, yb_np = sample_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol, crop=crop, batch_size=bs)
        xb = torch.from_numpy(xb_np).cuda().float()
        yb = torch.from_numpy(yb_np).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)
        xb = xb * (1.0 + 0.1 * torch.randn(bs, 4, 1, 1, 1, device="cuda"))

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb.contiguous())
        logits = out[:, 0].float()
        loss = seg_loss(logits, yb)
        if out.dim() == 6:
            loss = (loss + sum(0.5 ** h * seg_loss(out[:, h].float(), yb) for h in range(1, out.shape[1]))) / sum(
                0.5 ** h for h in range(out.shape[1])
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == 4 and extra_iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 200 == 0 or it + 1 == extra_iters:
            rec = {"iter": it + 1, "loss": float(loss.detach())}
            history.append(rec)
            print("[W10.1t]", rec, flush=True)

    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(extra_iters - 5 if extra_iters > 5 else extra_iters, 1)
    opt.eval()
    model.eval()
    del xs, ys, wt_list, et_list

    t_eval = time.time()

    def eval_split(split_name):
        xe, ye, dfe = load_kp_split(split_name, n=n_eval)
        cases = []
        for x, y, prefix, cat in zip(xe, ye, dfe.prefix, dfe.category):
            xt = torch.from_numpy(x).cuda().float()[None]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = sliding_window_inference(xt, (crop,) * 3, 2, model, overlap=0.25, mode="gaussian").float()
            pred = lg[0].argmax(0).cpu().numpy()
            cases.append({"prefix": prefix, "category": cat, **region_dice(pred, y)})
        keys = ["NCR", "ED", "ET", "TC", "WT"]
        return {
            "overall": {k: float(np.nanmean([c[k] for c in cases])) for k in keys},
            "per_category": {cat: {k: float(np.nanmean([c[k] for c in cases if c["category"] == cat])) for k in keys} for cat in sorted(dfe.category.unique())},
        }

    val_res, test_res = eval_split("val"), eval_split("test")
    suffix = f"_smoke{extra_iters}" if n_train else ""
    ckpt_path = f"/out/ckpt/teacher_4seq_128_xd{suffix}.pt"
    run_path = f"/out/runs/teacher_4seq_128_xd{suffix}.json"
    torch.save(model.state_dict(), ckpt_path)
    out = {
        "job": "teacher_4seq_128_xd", "extra_iters": extra_iters, "crop": crop, "seed": seed,
        "sec_per_it": sec_per_it, "train_sec": train_sec, "eval_sec": time.time() - t_eval,
        "val": val_res, "test": test_res, "history": history, "ckpt_path": ckpt_path,
    }
    with open(run_path, "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[W10.1t DONE] train={train_sec/60:.1f}m val={val_res['overall']} test={test_res['overall']}", flush=True)
    return {k: v for k, v in out.items() if k != "history"}


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=3 * 3600)
def train_mae_shared_init_kp(iters: int = 6000, seed: int = 0):
    """W10.1b (KP fallback): Shared-Init Dual-Branch MAE Pretraining on 270 KP train volumes (0% val/test overlap)."""
    import sys
    sys.path.insert(0, "/app")
    from romebrats_w9 import build_romebrats
    import numpy as np
    import schedulefree
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    vol.reload()
    crop, bs = 96, 2
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, _, p_vol = load_balanced_kp_train()
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]
    et_list = [np.argwhere(y == 3)[::10] for y in ys]

    backbone = build_romebrats(ds=False).cuda()
    recon_rfm = nn.Conv3d(16, 4, 1).cuda()
    recon_uni = nn.Conv3d(24, 4, 1).cuda()
    feats = {}
    h1 = backbone.rfm_head.register_forward_pre_hook(lambda m, inp: feats.__setitem__("rfm", inp[0]))
    h2 = backbone.uni_head.register_forward_pre_hook(lambda m, inp: feats.__setitem__("uni", inp[0]))

    params = list(backbone.parameters()) + list(recon_rfm.parameters()) + list(recon_uni.parameters())
    n_params = sum(p.numel() for p in backbone.parameters())
    opt = schedulefree.AdamWScheduleFree(params, lr=1e-3, warmup_steps=max(1, int(0.05 * iters)), weight_decay=1e-4)
    opt.train()

    history = []
    t0 = time.time()
    t_fit = t0
    for it in range(iters):
        xb_np, yb_np = sample_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol, crop=crop, batch_size=bs)
        xb = torch.from_numpy(xb_np).cuda().float()
        yb = torch.from_numpy(yb_np).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)
        brain = (xb.abs().amax(1, keepdim=True) > 0).float()
        avail = torch.zeros(bs, 4, device="cuda")
        for b in range(bs):
            k_keep = int(rng.choice([1, 2, 3], p=[0.20, 0.35, 0.45]))
            keep_idx = rng.choice(4, size=k_keep, replace=False)
            avail[b, keep_idx] = 1.0
        grid = (torch.rand(bs, 1, crop // 16, crop // 16, crop // 16, device="cuda") > 0.40).float()
        sp_mask = F.interpolate(grid, size=(crop, crop, crop), mode="nearest")
        x_masked = xb * avail[:, :, None, None, None] * sp_mask

        w = torch.where(brain > 0, torch.ones_like(brain), torch.full_like(brain, 0.05))
        w = torch.where(yb[:, None] > 0, torch.full_like(w, 4.0), w)
        w = torch.where(yb[:, None] == 3, torch.full_like(w, 8.0), w)
        w4 = w.expand(-1, 4, -1, -1, -1)

        opt.zero_grad(set_to_none=True)
        feats.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = backbone(x_masked, avail=avail, return_aux=False, pure_rfm=True)
            pred_rfm = recon_rfm(feats["rfm"]).float() * brain
            pred_uni = recon_uni(feats["uni"]).float() * brain

        l_rfm = (w4 * (pred_rfm - xb).abs()).sum() / w4.sum().clamp(min=1.0)
        l_uni = (w4 * (pred_uni - xb).abs()).sum() / w4.sum().clamp(min=1.0)
        loss = l_rfm + l_uni
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 12.0)
        opt.step()

        if it == 4 and iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 250 == 0 or it + 1 == iters:
            rec = {"iter": it + 1, "loss": float(loss.detach()), "rfm": float(l_rfm.detach()), "uni": float(l_uni.detach())}
            history.append(rec)
            print("[W10.1b-KP MAE]", rec, flush=True)

    h1.remove()
    h2.remove()
    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(iters - 5, 1)
    opt.eval()
    backbone.eval()

    skip_prefixes = ("rfm_head.", "uni_head.", "rfm_ds.", "uni_ds.", "g_router.", "s_router.", "proj_bot.", "proj_dec.")
    shared_sd = {k: v.cpu() for k, v in backbone.state_dict().items() if not k.startswith(skip_prefixes)}
    os.makedirs("/out/ckpt", exist_ok=True)
    os.makedirs("/out/runs", exist_ok=True)
    ckpt_path = "/out/ckpt/mae_romebrats_xd.pt"
    run_path = "/out/runs/mae_romebrats_kp.json"
    torch.save({"state_dict": shared_sd, "iters": iters, "seed": seed, "n_tensors": len(shared_sd), "source": "kp_train_270"}, ckpt_path)
    out = {
        "job": "mae_romebrats_kp", "source": "kp_train_270", "iters": iters, "seed": seed, "n_params": n_params,
        "n_shared_tensors": len(shared_sd), "sec_per_it": sec_per_it, "train_sec": train_sec,
        "final_loss": history[-1]["loss"] if history else float("nan"), "history": history, "ckpt_path": ckpt_path,
    }
    with open(run_path, "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[W10.1b-KP DONE] train={train_sec/60:.1f}m s/it={sec_per_it:.3f} tensors={len(shared_sd)} loss={out['final_loss']:.4f}", flush=True)
    return {k: v for k, v in out.items() if k != "history"}


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=2 * 3600)
def finetune_teacher_128_kp(extra_iters: int = 1500, seed: int = 0):
    """W10.1t (KP val-guarded): Resume teacher_4seq_xd.pt at 128^3 on KP train; keep ONLY if KP val ET improves."""
    import numpy as np
    import schedulefree
    import torch
    import torch.nn.functional as F
    from monai.inferers import sliding_window_inference

    vol.reload()
    crop, bs = 128, 2
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, _, p_vol = load_balanced_kp_train()
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]
    et_list = [np.argwhere(y == 3)[::10] for y in ys]

    model = build_super_teacher(ds=True).cuda()
    base_ckpt = "/out/ckpt/teacher_4seq_xd.pt"
    assert os.path.exists(base_ckpt), f"Missing {base_ckpt}"
    model.load_state_dict(torch.load(base_ckpt, map_location="cuda", weights_only=True))

    def eval_split(split_name):
        xe, ye, dfe = load_kp_split(split_name)
        cases = []
        for x, y, prefix, cat in zip(xe, ye, dfe.prefix, dfe.category):
            xt = torch.from_numpy(x).cuda().float()[None]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = sliding_window_inference(xt, (crop,) * 3, 2, model, overlap=0.25, mode="gaussian").float()
            pred = lg[0].argmax(0).cpu().numpy()
            cases.append({"prefix": prefix, "category": cat, **region_dice(pred, y)})
        keys = ["NCR", "ED", "ET", "TC", "WT"]
        return {
            "overall": {k: float(np.nanmean([c[k] for c in cases])) for k in keys},
            "per_category": {cat: {k: float(np.nanmean([c[k] for c in cases if c["category"] == cat])) for k in keys} for cat in sorted(dfe.category.unique())},
        }

    model.eval()
    base_val = eval_split("val")
    print(f"[W10.1t-KP] Base teacher_4seq_xd @128^3 KP val: {base_val['overall']}", flush=True)

    opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=2e-4, warmup_steps=max(1, int(0.05 * extra_iters)), weight_decay=1e-4)
    opt.train()
    cls_w = torch.tensor([1.0, 1.5, 1.0, 1.5], device="cuda")

    def seg_loss(logits, yb):
        t = F.one_hot(yb, 4).movedim(-1, 1).float()
        p = logits.softmax(1)
        vw = cls_w[yb]
        ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1)
        dice = 1.0 - (2.0 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
        return (ce + (dice * cls_w[None]).sum(1) / cls_w.sum()).mean()

    t0 = time.time()
    history = []
    for it in range(extra_iters):
        model.train()
        xb_np, yb_np = sample_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol, crop=crop, batch_size=bs)
        xb = torch.from_numpy(xb_np).cuda().float()
        yb = torch.from_numpy(yb_np).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)
        xb = xb * (1.0 + 0.1 * torch.randn(bs, 4, 1, 1, 1, device="cuda"))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb.contiguous())
        logits = out[:, 0].float()
        loss = seg_loss(logits, yb)
        if out.dim() == 6:
            loss = (loss + sum(0.5 ** h * seg_loss(out[:, h].float(), yb) for h in range(1, out.shape[1]))) / sum(
                0.5 ** h for h in range(out.shape[1])
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()
        if (it + 1) % 250 == 0 or it + 1 == extra_iters:
            rec = {"iter": it + 1, "loss": float(loss.detach())}
            history.append(rec)
            print("[W10.1t-KP]", rec, flush=True)

    train_sec = time.time() - t0
    opt.eval()
    model.eval()
    new_val = eval_split("val")
    kept = bool(new_val["overall"]["ET"] >= base_val["overall"]["ET"])
    ckpt_path = "/out/ckpt/teacher_4seq_128_xd.pt"
    if kept:
        torch.save(model.state_dict(), ckpt_path)
    out = {
        "job": "teacher_4seq_128_kp", "extra_iters": extra_iters, "crop": crop, "seed": seed,
        "train_sec": train_sec, "base_val": base_val, "new_val": new_val, "kept_128": kept,
        "ckpt_path": ckpt_path if kept else base_ckpt, "history": history,
    }
    with open("/out/runs/teacher_4seq_128_kp.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[W10.1t-KP DONE] train={train_sec/60:.1f}m base_ET={base_val['overall']['ET']*100:.2f}% "
          f"new_ET={new_val['overall']['ET']*100:.2f}% kept_128={kept}", flush=True)
    return {k: v for k, v in out.items() if k != "history"}


@app.local_entrypoint()
def main(
    smoke: bool = False,
    spawn: bool = False,
    spawn_kp: bool = False,
    pseudo_iters: int = 10000,
    mae_iters: int = 10000,
    teacher_iters: int = 4000,
    seed: int = 0,
):
    if smoke:
        print("Running 20-iter smoke test for W10.1a + W10.1b + W10.1t in parallel...", flush=True)
        h1 = train_pseudo_t1c_multi.spawn(iters=20, n_train=6, n_val=3, seed=seed)
        h2 = train_mae_shared_init.spawn(iters=20, n_train=6, seed=seed)
        h3 = finetune_teacher_128.spawn(extra_iters=20, n_train=6, n_eval=3, seed=seed)
        print("W10.1a:", h1.get())
        print("W10.1b:", h2.get())
        print("W10.1t:", h3.get())
        return
    if spawn:
        h1 = train_pseudo_t1c_multi.spawn(iters=pseudo_iters, seed=seed)
        h2 = train_mae_shared_init.spawn(iters=mae_iters, seed=seed)
        h3 = finetune_teacher_128.spawn(extra_iters=teacher_iters, seed=seed)
        print(f"Spawned W10.1a={h1.object_id}, W10.1b={h2.object_id}, W10.1t={h3.object_id}")
        return
    if spawn_kp:
        h2 = train_mae_shared_init_kp.spawn(iters=6000, seed=seed)
        h3 = finetune_teacher_128_kp.spawn(extra_iters=1500, seed=seed)
        print(f"Spawned KP W10.1b={h2.object_id}, W10.1t={h3.object_id}")
        return
    print("Pass --smoke, --spawn, or --spawn-kp (with --detach).")
