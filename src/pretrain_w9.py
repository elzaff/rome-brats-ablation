"""Week 9 Tahap 1 pretraining on clean dataset_xd.csv (2,320 train patients, 0% val/test overlap).

Jobs (designed to run in parallel on Modal profile `arasayang` which holds the 2,403 prepped xd volumes):
  W9.1a  pseudo_t1c_xd    : Tumor-weighted heteroscedastic Pseudo-T1c synthesizer (T1n,T2w,T2f -> mu_T1c, log_var_T1c)
  W9.1b  teacher_4seq_xd  : Frozen 4-sequence Super-Teacher (DynUNet 32..320) for Logit + ET/NCR Prototype KD

Usage:
  MODAL_PROFILE=arasayang modal run src/pretrain_w9.py --smoke
  MODAL_PROFILE=arasayang modal run --detach src/pretrain_w9.py --spawn
"""
import json
import os
import time

import modal

MODS = ["t1n", "t1c", "t2w", "t2f"]
CROP, BS = 96, 2
XD_CSV = "/data/dataset_xd.csv"
KP_CSV = "/data/dataset.csv"
XD_MEM = 81920  # 80 GiB RAM fits ~64 GiB float16 xd volumes + PyTorch overhead safely
GPU = "A100-40GB"
CAT_WEIGHTS = {"GLI": 0.30, "MEN": 0.30, "MET": 0.40}

app = modal.App("brats3d-w9-pretrain")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "monai==1.4.0", "nibabel", "numpy<2.2", "pandas", "schedulefree")
    .add_local_file("brain_segmentation/dataset.csv", KP_CSV)
    .add_local_file("data/dataset_xd.csv", XD_CSV)
)


def build_pseudo_t1c(filters=(24, 48, 96, 192, 256)):
    """Lightweight 3D DynUNet: 3ch (T1n, T2w, T2f) -> 2ch (mu_T1c, log_var_T1c)."""
    from monai.networks.nets import DynUNet

    return DynUNet(
        spatial_dims=3,
        in_channels=3,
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
    """4-sequence-only DynUNet matching pipeline3d unet3d/m3ae backbone scale."""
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
    """Load clean dataset_xd train volumes with strict 0% KP val/test overlap assertion."""
    import numpy as np
    import pandas as pd

    df_kp = pd.read_csv(KP_CSV)
    forbidden = set(df_kp[df_kp.split.isin(["val", "test"])].prefix)
    # Also forbid patient-ID (subject) overlap across timepoints (BraTS-XXX-YYYYY)
    forbidden_subj = {"-".join(p.split("-")[:3]) for p in forbidden}

    df = pd.read_csv(XD_CSV)
    df = df[df.split == "train"].reset_index(drop=True)
    subjs = df.prefix.map(lambda p: "-".join(p.split("-")[:3]))
    leaked = df.prefix.isin(forbidden) | subjs.isin(forbidden_subj)
    if leaked.any():
        print(f"WARNING: dropping {int(leaked.sum())} leaked subjects from dataset_xd", flush=True)
        df = df[~leaked].reset_index(drop=True)

    ok = [os.path.exists(f"/out/prep/{p}.npz") for p in df.prefix]
    skipped = len(ok) - sum(ok)
    if skipped:
        print(f"train xd: {skipped} volumes without prep skipped", flush=True)
    df = df[ok].reset_index(drop=True)
    if n:
        # Stratified subset for smoke test so all 3 categories appear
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
    print(f"Loaded {len(xs)} clean xd train volumes: {counts} | target weights={CAT_WEIGHTS}", flush=True)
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


def build_fg_indices(ys):
    """Precompute subsampled tumor (y>0) and ET (y==3) coordinates for 25% ET / 35% WT / 40% random crops."""
    import numpy as np

    wt_list = [np.argwhere(y > 0)[::50] for y in ys]
    et_list = [np.argwhere(y == 3)[::10] for y in ys]
    return wt_list, et_list


def sample_et_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol, batch_size=BS):
    """Category-balanced sampling + 25% ET-centered, 35% WT-centered, 40% random 96^3 crop."""
    import numpy as np

    xb, yb = [], []
    for _ in range(batch_size):
        i = int(rng.choice(len(xs), p=p_vol))
        x, y = xs[i], ys[i]
        pad = [(0, max(0, CROP - s)) for s in y.shape]
        if any(p[1] for p in pad):
            x, y = np.pad(x, [(0, 0)] + pad), np.pad(y, pad)
        u = rng.random()
        fg = et_list[i] if (u < 0.25 and len(et_list[i])) else (wt_list[i] if (u < 0.60 and len(wt_list[i])) else None)
        if fg is not None and len(fg):
            c = fg[int(rng.integers(len(fg)))]
            lo = [int(np.clip(c[a] - CROP // 2, 0, y.shape[a] - CROP)) for a in range(3)]
        else:
            lo = [int(rng.integers(y.shape[a] - CROP + 1)) for a in range(3)]
        sl = tuple(slice(a, a + CROP) for a in lo)
        xb.append(x[(slice(None),) + sl])
        yb.append(y[sl])
    return np.stack(xb), np.stack(yb)


def grad3d_l1(pred, target, weight):
    """Weighted 3D finite-difference gradient L1 loss to preserve sharp enhancing-rim edges."""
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
def train_pseudo_t1c(iters: int = 8000, n_train: int = 0, n_val: int = 0, seed: int = 0):
    """W9.1a: Tumor-weighted heteroscedastic Pseudo-T1c synthesizer on 2,320 clean xd patients."""
    import numpy as np
    import schedulefree
    import torch
    from monai.inferers import sliding_window_inference

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, df_tr, p_vol = load_clean_xd_train(n=n_train)
    wt_list, et_list = build_fg_indices(ys)

    model = build_pseudo_t1c().cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[W9.1a pseudo_t1c] params={n_params/1e6:.2f}M iters={iters}", flush=True)

    opt = schedulefree.AdamWScheduleFree(
        model.parameters(), lr=1e-3, warmup_steps=max(1, int(0.05 * iters)), weight_decay=1e-4
    )
    opt.train()

    history = []
    t0 = time.time()
    t_fit = t0
    for it in range(iters):
        xb_np, yb_np = sample_et_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol)
        xb = torch.from_numpy(xb_np).cuda().float()
        yb = torch.from_numpy(yb_np).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)

        # Input: T1n (0), T2w (2), T2f (3); Target: canonical z-scored T1c (1)
        x_in = xb[:, [0, 2, 3]]
        brain = (xb.abs().amax(1, keepdim=True) > 0).float()
        # Mild input-only contrast jitter on present non-T1c modalities
        jitter = 1.0 + 0.08 * torch.randn(BS, 3, 1, 1, 1, device="cuda")
        x_in = (x_in * jitter) * brain
        t1c = xb[:, 1:2]

        # Tumor-weighted map: 0.05 bg, 1.0 brain, 5.0 WT, 10.0 ET
        w = torch.full_like(t1c, 0.05)
        w = torch.where(brain > 0, torch.ones_like(w), w)
        w = torch.where(yb[:, None] > 0, torch.full_like(w, 5.0), w)
        w = torch.where(yb[:, None] == 3, torch.full_like(w, 10.0), w)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x_in)
        mu = out[:, 0:1].float() * brain
        lv = out[:, 1:2].float().clamp(-4.0, 4.0)

        err = (t1c - mu).abs()
        l1 = (w * err).sum() / w.sum().clamp(min=1.0)
        nll = 0.5 * (w * (torch.exp(-lv) * (t1c - mu) ** 2 + lv)).sum() / w.sum().clamp(min=1.0)
        g_loss = grad3d_l1(mu, t1c, w)
        loss = l1 + 0.25 * nll + 0.5 * g_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == 4 and iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 200 == 0 or it + 1 == iters:
            rec = {"iter": it + 1, "loss": float(loss.detach()), "l1": float(l1.detach()),
                   "nll": float(nll.detach()), "grad": float(g_loss.detach())}
            history.append(rec)
            print("[W9.1a]", rec, flush=True)

    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(iters - 5 if iters > 5 else iters, 1)
    opt.eval()
    model.eval()
    del xs, ys, wt_list, et_list

    # Evaluate on KP val (56 patients)
    t_eval = time.time()
    xv, yv, df_v = load_kp_split("val", n=n_val)
    per_case = []
    for x, y, prefix, cat in zip(xv, yv, df_v.prefix, df_v.category):
        xt = torch.from_numpy(x).cuda().float()[None]
        brain = (xt.abs().amax(1, keepdim=True) > 0).float()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = sliding_window_inference(xt[:, [0, 2, 3]], (CROP,) * 3, 4, model, overlap=0.25, mode="gaussian").float()
        mu = (pred[0, 0] * brain[0, 0]).cpu().numpy()
        sig = np.exp(0.5 * pred[0, 1].clamp(-4.0, 4.0).cpu().numpy())
        gt = x[1].astype(np.float32)
        bm = brain[0, 0].cpu().numpy() > 0
        wt = y > 0
        et = y == 3
        err = np.abs(mu - gt)
        corr = float(np.corrcoef(sig[bm].ravel(), err[bm].ravel())[0, 1]) if bm.sum() > 10 else float("nan")
        per_case.append({
            "prefix": prefix,
            "category": cat,
            "mae_brain": float(err[bm].mean()) if bm.any() else float("nan"),
            "mae_wt": float(err[wt].mean()) if wt.any() else float("nan"),
            "mae_et": float(err[et].mean()) if et.any() else float("nan"),
            "sig_et": float(sig[et].mean()) if et.any() else float("nan"),
            "sig_err_corr": corr,
        })

    def mean_key(rows, k):
        vals = [r[k] for r in rows if not np.isnan(r[k])]
        return float(np.mean(vals)) if vals else float("nan")

    val_summary = {
        k: mean_key(per_case, k)
        for k in ("mae_brain", "mae_wt", "mae_et", "sig_et", "sig_err_corr")
    }
    val_per_cat = {
        c: {k: mean_key([r for r in per_case if r["category"] == c], k) for k in ("mae_brain", "mae_wt", "mae_et")}
        for c in sorted(df_v.category.unique())
    }

    suffix = f"_smoke{iters}" if n_train else ""
    ckpt_path = f"/out/ckpt/pseudo_t1c_xd{suffix}.pt"
    run_path = f"/out/runs/pseudo_t1c_xd{suffix}.json"
    os.makedirs("/out/ckpt", exist_ok=True)
    os.makedirs("/out/runs", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "filters": [24, 48, 96, 192, 256],
                "iters": iters, "seed": seed, "val_summary": val_summary}, ckpt_path)
    out = {
        "job": "pseudo_t1c_xd", "iters": iters, "seed": seed, "n_params": n_params,
        "sec_per_it": sec_per_it, "train_sec": train_sec, "eval_sec": time.time() - t_eval,
        "val_summary": val_summary, "val_per_cat": val_per_cat, "per_case": per_case,
        "history": history, "ckpt_path": ckpt_path,
    }
    with open(run_path, "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[W9.1a DONE] train={train_sec/60:.1f}m s/it={sec_per_it:.3f} val={val_summary} per_cat={val_per_cat}", flush=True)
    return {k: v for k, v in out.items() if k not in ("per_case", "history")}


@app.function(image=image, gpu=GPU, cpu=4, memory=XD_MEM, volumes={"/out": vol}, timeout=4 * 3600)
def train_super_teacher(iters: int = 12000, n_train: int = 0, n_eval: int = 0, seed: int = 0):
    """W9.1b: Frozen 4-sequence Super-Teacher on 2,320 clean xd patients (balanced 30/30/40)."""
    import numpy as np
    import schedulefree
    import torch
    import torch.nn.functional as F
    from monai.inferers import sliding_window_inference

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, df_tr, p_vol = load_clean_xd_train(n=n_train)
    wt_list, et_list = build_fg_indices(ys)

    model = build_super_teacher(ds=True).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[W9.1b teacher_4seq_xd] params={n_params/1e6:.2f}M iters={iters}", flush=True)

    opt = schedulefree.AdamWScheduleFree(
        model.parameters(), lr=1e-3, warmup_steps=max(1, int(0.05 * iters)), weight_decay=1e-4
    )
    opt.train()
    cls_w = torch.tensor([1.0, 1.5, 1.0, 1.5], device="cuda")  # protect NCR & ET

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
    for it in range(iters):
        xb_np, yb_np = sample_et_balanced_batch(xs, ys, wt_list, et_list, rng, p_vol)
        xb = torch.from_numpy(xb_np).cuda().float()
        yb = torch.from_numpy(yb_np).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)
        xb = xb * (1.0 + 0.1 * torch.randn(BS, 4, 1, 1, 1, device="cuda"))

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

        if it == 4 and iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 200 == 0 or it + 1 == iters:
            rec = {"iter": it + 1, "loss": float(loss.detach())}
            history.append(rec)
            print("[W9.1b]", rec, flush=True)

    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(iters - 5 if iters > 5 else iters, 1)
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
                lg = sliding_window_inference(xt, (CROP,) * 3, 4, model, overlap=0.25, mode="gaussian").float()
            pred = lg[0].argmax(0).cpu().numpy()
            cases.append({"prefix": prefix, "category": cat, **region_dice(pred, y)})
        keys = ["NCR", "ED", "ET", "TC", "WT"]
        overall = {k: float(np.nanmean([c[k] for c in cases])) for k in keys}
        per_cat = {
            cat: {k: float(np.nanmean([c[k] for c in cases if c["category"] == cat])) for k in keys}
            for cat in sorted(dfe.category.unique())
        }
        return {"overall": overall, "per_category": per_cat, "per_case": cases}

    val_res = eval_split("val")
    test_res = eval_split("test")

    suffix = f"_smoke{iters}" if n_train else ""
    ckpt_path = f"/out/ckpt/teacher_4seq_xd{suffix}.pt"
    run_path = f"/out/runs/teacher_4seq_xd{suffix}.json"
    os.makedirs("/out/ckpt", exist_ok=True)
    os.makedirs("/out/runs", exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    out = {
        "job": "teacher_4seq_xd", "iters": iters, "seed": seed, "n_params": n_params,
        "sec_per_it": sec_per_it, "train_sec": train_sec, "eval_sec": time.time() - t_eval,
        "val": {k: v for k, v in val_res.items() if k != "per_case"},
        "test": {k: v for k, v in test_res.items() if k != "per_case"},
        "val_per_case": val_res["per_case"],
        "test_per_case": test_res["per_case"],
        "history": history, "ckpt_path": ckpt_path,
    }
    with open(run_path, "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[W9.1b DONE] train={train_sec/60:.1f}m s/it={sec_per_it:.3f} val_4seq={val_res['overall']} test_4seq={test_res['overall']}", flush=True)
    return {k: v for k, v in out.items() if k not in ("val_per_case", "test_per_case", "history")}


@app.local_entrypoint()
def main(
    smoke: bool = False,
    spawn: bool = False,
    pseudo_iters: int = 8000,
    teacher_iters: int = 12000,
    seed: int = 0,
):
    if smoke:
        print("Running 30-iter smoke test for W9.1a + W9.1b in parallel...", flush=True)
        h1 = train_pseudo_t1c.spawn(iters=30, n_train=18, n_val=3, seed=seed)
        h2 = train_super_teacher.spawn(iters=30, n_train=18, n_eval=3, seed=seed)
        print("W9.1a smoke:", h1.get(), flush=True)
        print("W9.1b smoke:", h2.get(), flush=True)
        return
    if spawn:
        h1 = train_pseudo_t1c.spawn(iters=pseudo_iters, seed=seed)
        h2 = train_super_teacher.spawn(iters=teacher_iters, seed=seed)
        print(f"Spawned W9.1a ({pseudo_iters}it): {h1.object_id}", flush=True)
        print(f"Spawned W9.1b ({teacher_iters}it): {h2.object_id}", flush=True)
        return
    h1 = train_pseudo_t1c.spawn(iters=pseudo_iters, seed=seed)
    h2 = train_super_teacher.spawn(iters=teacher_iters, seed=seed)
    print("W9.1a:", h1.get(), flush=True)
    print("W9.1b:", h2.get(), flush=True)
