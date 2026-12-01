"""M3AE (compact version from pipeline3d.py) with and without a scenario curriculum, for Kaggle T4.

Usage:  python train.py <mode> [iters] [n_test]
  mode  uniform     control: modality dropout as in pipeline3d (p_full 0.3, uniform over 15 subsets) all along
        curriculum  same, but the subsets allowed during fine-tune grow with the scenario table (CURRICULUM)
Data:   prep/split.csv + prep/<prefix>.npz from the kp-uafaimm-prep kernel output (same 387 patients and
        preprocessing as pipeline3d.prep). Output: $OUT/runs/m3ae__<mode>.json (results3d.json schema) + ckpt.

Differences from pipeline3d on Modal A100: fp16 autocast + GradScaler (T4 has no fast bf16). Everything else
(model, crop, batch, aug, loss, LR schedule, iterations, eval) is unchanged.
"""
import csv
import gc
import glob
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import DynUNet

MODS = ["t1n", "t1c", "t2w", "t2f"]
SUBSETS = sorted(  # all 15 non-empty subsets, full set first
    (c for k in range(1, 5) for c in itertools.combinations(range(4), k)),
    key=lambda c: (-len(c), c),
)
CROP, BS, P_FULL = 96, 2, 0.3
# Curriculum over the fine-tune iterations (mentor: T1c missing = hardest level), same as pipeline3d.CURRICULUM:
# (start fraction, fewest modalities kept if T1c is kept, fewest if T1c is dropped; 5 = never)
CURRICULUM = [
    (0.00, 4, 5),  # Baseline: all 4 sequences, learn the tumour first
    (0.10, 1, 5),  # + every subset that keeps T1c: S1 (no T2f), S3 (T1n+T1c), ...
    (0.30, 1, 3),  # + S2 (T1n+T2w+T2f), the only 3-sequence subset without T1c
    (0.50, 1, 1),  # + S4 (T1n+T2f), S5 (T1n), ...: all 15 subsets, same as uniform for the last 50%
]
OUT = os.environ.get("OUT", "/kaggle/working")
DEV = "cuda"
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def allowed(mode, frac):
    """Subsets modality dropout may pick at this point of training (T1c is channel 1)."""
    if mode == "uniform":
        return SUBSETS
    _, with_t1c, without_t1c = [c for c in CURRICULUM if frac >= c[0]][-1]
    return [s for s in SUBSETS if len(s) >= (with_t1c if 1 in s else without_t1c)]


def load_split(split, n=0):
    hits = glob.glob(os.environ.get("PREP_GLOB", "/kaggle/input/**/prep/split.csv"), recursive=True)
    assert hits, "prep/split.csv not found: Add Input -> Notebooks -> kp-uafaimm-prep (its output)"
    root = os.path.dirname(hits[0])
    rows = [r for r in csv.DictReader(open(f"{root}/split.csv")) if r["split"] == split]
    rows = rows[:n] if n else rows
    xs, ys = [], []
    for r in rows:
        d = np.load(f"{root}/{r['prefix']}.npz")
        xs.append(d["x"])
        ys.append(d["y"])
    return xs, ys, rows


def sample_batch(xs, ys, fgs, rng):
    """BS random CROP^3 patches; half centred on a tumour voxel (nnU-Net style foreground oversampling)."""
    xb, yb = [], []
    for _ in range(BS):
        i = int(rng.integers(len(xs)))
        x, y, fg = xs[i], ys[i], fgs[i]
        pad = [(0, max(0, CROP - s)) for s in y.shape]
        if any(p[1] for p in pad):
            x, y = np.pad(x, [(0, 0)] + pad), np.pad(y, pad)
        if len(fg) and rng.random() < 0.5:
            c = fg[int(rng.integers(len(fg)))]
            lo = [int(np.clip(c[a] - CROP // 2, 0, y.shape[a] - CROP)) for a in range(3)]
        else:
            lo = [int(rng.integers(y.shape[a] - CROP + 1)) for a in range(3)]
        sl = tuple(slice(a, a + CROP) for a in lo)
        xb.append(x[(slice(None),) + sl])
        yb.append(y[sl])
    return np.stack(xb), np.stack(yb)


def build_model():
    # nnU-Net-like residual 3D U-Net; 4 seg channels + 4 reconstruction channels (M3AE stage 1)
    return DynUNet(spatial_dims=3, in_channels=4, out_channels=8, kernel_size=[3] * 5, strides=[1, 2, 2, 2, 2],
                   upsample_kernel_size=[2] * 4, filters=[32, 64, 128, 256, 320], norm_name="instance",
                   res_block=True)


def region_dice(pred, gt):
    """Dice per region for one case. NaN when region absent in GT (excluded from mean)."""
    regions = {"NCR": [1], "ED": [2], "ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}
    out = {}
    for k, labels in regions.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        out[k] = float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum()))
    return out


def evaluate(model, n_test):
    """Sliding-window inference on every test volume for all 15 subsets (missing channels zeroed)."""
    xs, ys, rows = load_split("test", n_test)
    cats = [r["category"] for r in rows]
    results = []
    for s in SUBSETS:
        keep = torch.zeros(1, 4, 1, 1, 1, device=DEV)
        keep[:, list(s)] = 1
        cases = []
        for x, y in zip(xs, ys):
            xt = torch.from_numpy(x).to(DEV).float()[None] * keep
            with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16):
                logit = sliding_window_inference(xt, (CROP,) * 3, 4, lambda t: model(t)[:, :4], overlap=0.25,
                                                 mode="gaussian")
            cases.append(region_dice(logit.argmax(1)[0].cpu().numpy(), y))
        keys = list(cases[0])
        results.append({
            "subset": "+".join(MODS[i] for i in s), "n_mods": len(s),
            "dice": {k: float(np.nanmean([c[k] for c in cases])) for k in keys},
            "per_category": {cat: {k: float(np.nanmean([c[k] for c, cc in zip(cases, cats) if cc == cat]))
                                   for k in keys} for cat in sorted(set(cats))},
            "per_case": [{"prefix": r["prefix"], **c} for r, c in zip(rows, cases)],
        })
        log("eval", results[-1]["subset"], {k: round(v, 3) for k, v in results[-1]["dice"].items()})
    full = results[0]["dice"]
    for r in results:
        r["rel_drop"] = {k: (full[k] - r["dice"][k]) / full[k] * 100 if full[k] else float("nan") for k in full}
    return results


def main(mode, iters=8000, n_test=0, seed=0):
    assert mode in ("uniform", "curriculum"), mode
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)
    xs, ys, _ = load_split("train", 8 if n_test else 0)  # n_test > 0 = smoke run, keep RAM small too
    fgs = [np.argwhere(y > 0)[::50] for y in ys]  # subsampled tumour voxels for patch centring
    log(mode, "train volumes", len(xs), "gpu", torch.cuda.get_device_name())
    model = build_model().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)

    def batch():
        xb, yb = sample_batch(xs, ys, fgs, rng)
        xb, yb = torch.from_numpy(xb).to(DEV).float(), torch.from_numpy(yb).to(DEV).long()
        for a in (2, 3, 4):
            if torch.rand(1) < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)
        return xb * (1 + 0.1 * torch.randn(BS, 4, 1, 1, 1, device=DEV)), yb  # per-channel intensity scale

    def drop(xb, p_full, pool=SUBSETS):
        """Modality dropout: keep all with prob p_full, else a uniform random subset from `pool`."""
        keep = torch.ones(BS, 4, device=DEV)
        for j in range(BS):
            if torch.rand(1) > p_full:
                keep[j] = 0
                keep[j, list(pool[int(torch.randint(0, len(pool), (1,)))])] = 1
        return xb * keep[:, :, None, None, None]

    def step(loss):
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
        scaler.step(opt)
        scaler.update()

    history = []
    # stage 1: masked multimodal autoencoder (random modalities + 16^3 patches masked), same for both modes
    for it in range(max(1, iters // 4)):
        xb, _ = batch()
        patch = (torch.rand(BS, 1, *(CROP // 16,) * 3, device=DEV) > 0.5).float()
        xin = drop(xb, 0) * F.interpolate(patch, scale_factor=16, mode="nearest")
        with torch.autocast(DEV, dtype=torch.float16):
            rec = model(xin)[:, 4:].float()
        loss = F.mse_loss(rec, xb)
        step(loss)
        if (it + 1) % 200 == 0:
            log(mode, "pretrain", it + 1, round(float(loss), 4))
    t_pre = time.time()

    # stage 2: segmentation + self-distillation (same model on full input, no grad), curriculum on the dropout
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=iters)
    t_fit, stage = time.time(), None
    for it in range(iters):
        model.train()
        pool = allowed(mode, it / iters)
        if len(pool) != stage:
            stage = len(pool)
            log(mode, f"iter {it}: {stage} subsets allowed", ["+".join(MODS[i] for i in s) for s in pool])
        x_full, yb = batch()
        xb = drop(x_full, P_FULL, pool)
        with torch.autocast(DEV, dtype=torch.float16):
            logits = model(xb.contiguous())[:, :4].float()
        loss = loss_fn(logits, yb[:, None])
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16):
            t_logp = torch.log_softmax(model(x_full.contiguous())[:, :4].float() / 2, 1)
        s_logp = torch.log_softmax(logits / 2, 1)
        loss = loss + (t_logp.exp() * (t_logp - s_logp)).sum(1).mean() * 4  # per-voxel KL at T=2, weight T^2
        step(loss)
        sched.step()
        if it == 4:
            t_fit = time.time()  # skip cudnn warm-up when timing
        if (it + 1) % 200 == 0 or it + 1 == iters:
            history.append({"iter": it + 1, "loss": float(loss), "n_subsets": stage})
            spi = (time.time() - t_fit) / max(1, it - 4)
            log(mode, history[-1], f"{spi:.3f}s/it, ETA train {spi * (iters - it - 1) / 60:.0f} min")
    sec_per_it = (time.time() - t_fit) / max(1, iters - 5)
    train_sec = time.time() - T0

    del xs, ys, fgs
    gc.collect()
    model.eval()
    os.makedirs(f"{OUT}/ckpt", exist_ok=True)
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    torch.save(model.state_dict(), f"{OUT}/ckpt/m3ae__{mode}.pt")
    t_eval = time.time()
    results = evaluate(model, n_test)
    out = {"model": "m3ae", "mode": mode, "iters": iters, "n_test": n_test, "crop": CROP,
           "gpu": torch.cuda.get_device_name(), "pretrain_sec": t_pre - T0, "sec_per_it": sec_per_it,
           "train_sec": train_sec, "eval_sec": time.time() - t_eval,
           "curriculum": CURRICULUM if mode == "curriculum" else None, "history": history, "results": results}
    with open(f"{OUT}/runs/m3ae__{mode}.json", "w") as f:
        f.write(json.dumps(out).replace("NaN", "null"))  # ponytail: no string field contains "NaN"
    log(mode, "done", {k: round(v, 3) for k, v in results[0]["dice"].items()})


if __name__ == "__main__":
    assert [len(allowed("curriculum", f)) for f in (0, 0.1, 0.3, 0.5, 0.99)] == [1, 8, 9, 15, 15]
    assert (0, 2, 3) not in allowed("curriculum", 0.29) and (0, 2, 3) in allowed("curriculum", 0.3)  # S2 at 30%
    assert allowed("uniform", 0) == SUBSETS
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 8000, int(a[2]) if len(a) > 2 else 0)
