"""Missing-modality ablation for 2D BraTS 2023 segmentation, on Modal.

Run:   modal run pipeline.py                                   # 5 models x baseline/adaptive
       modal run pipeline.py --models unet_r34 --modes kd      # needs unet_r34__baseline first
       modal run pipeline.py --models unet_r34,segformer_b2,unet_convnext --modes v2,v2p50 --seeds 0,1,2 --ensemble
       modal run pipeline.py --no-train                        # rebuild web/results.json from the volume
Web:   modal volume get brats-ablation vis web --force         # then rename '+' -> '_' in old files

Recipes
  baseline / adaptive / kd : 4-class softmax, PNG/255, batch-level flips, argmax (the original study).
  v2 / v2p50               : z-score per modality, per-sample flip+affine+elastic aug, region-based
                             sigmoid loss (WT/TC/ET), flip TTA, small-ET post-processing tuned on val,
                             modality dropout with p_full 0.3 (v2) or 0.5 (v2p50).
"""
import itertools
import json
import os

import modal

MODS = ["t1n", "t1c", "t2w", "t2f"]
MODELS = ["unet_r34", "segformer_b2", "swinunetr_v2", "hemis2d", "mmformer2d", "unet_convnext", "ensemble"]
MODES = ["baseline", "adaptive", "kd", "v2", "v2p50"]  # kd = adaptive student distilled from the model's own baseline
# all 15 non-empty subsets, full set first
SUBSETS = sorted(
    (c for k in range(1, 5) for c in itertools.combinations(range(4), k)),
    key=lambda c: (-len(c), c),
)
N_VIS = 8  # test cases whose predictions are saved for the website
ENSEMBLE = ["unet_r34", "segformer_b2"]  # members of the v2 ensemble

app = modal.App("brats-modality-ablation")
vol = modal.Volume.from_name("brats-ablation", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1", "segmentation-models-pytorch==0.5.0", "monai==1.4.0",
        "timm", "einops", "pillow", "numpy<2.2", "pandas",
    )
    .add_local_dir("brain_segmentation", "/data", ignore=["*.ipynb", "*.zip"])
)


def run_id(model, mode, seed):
    return f"{model}__{mode}" + (f"__s{seed}" if seed else "")


def build_model(name, classes=4):
    import segmentation_models_pytorch as smp

    if name == "unet_r34":
        return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=4, classes=classes)
    if name == "segformer_b2":
        return smp.Segformer("mit_b2", encoder_weights="imagenet", in_channels=4, classes=classes)
    if name == "unet_convnext":
        return smp.Unet("tu-convnext_tiny", encoder_weights="imagenet", in_channels=4, classes=classes)
    if name == "swinunetr_v2":
        from monai.networks.nets import SwinUNETR

        return SwinUNETR(img_size=(256, 256), in_channels=4, out_channels=classes,
                         feature_size=48, spatial_dims=2, use_v2=True)
    if name in ("hemis2d", "mmformer2d"):
        return multi_encoder_net(name[:-2], classes=classes)
    raise ValueError(name)


def multi_encoder_net(fusion, ch=(16, 32, 64, 128, 256), classes=4):
    """One small CNN encoder per modality; features of the available modalities are fused per scale.

    fusion="hemis":    concat(mean, variance) over available modalities (HeMIS, Havaei et al. 2016).
    fusion="mmformer": bottleneck tokens of available modalities pass a masked transformer with modality
                       embeddings, then masked mean (mmFormer-style, Zhang et al. 2022, shrunk to 2D).
    A modality counts as missing when its input channel is all zeros, so callers keep zero-filling.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def block(i, o):
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.InstanceNorm2d(o, affine=True), nn.LeakyReLU(0.01, True),
            nn.Conv2d(o, o, 3, padding=1), nn.InstanceNorm2d(o, affine=True), nn.LeakyReLU(0.01, True))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            k = 2 if fusion == "hemis" else 1  # hemis skips carry mean + variance
            self.enc = nn.ModuleList(nn.ModuleList(block(i, o) for i, o in zip((1,) + ch[:-1], ch)) for _ in range(4))
            self.up = nn.ModuleList(nn.ConvTranspose2d(ch[i + 1] * (k if i + 2 == len(ch) else 1), ch[i], 2, stride=2)
                                    for i in range(len(ch) - 1))
            self.dec = nn.ModuleList(block(ch[i] * (1 + k), ch[i]) for i in range(len(ch) - 1))
            self.head = nn.Conv2d(ch[0], classes, 1)
            if fusion == "mmformer":
                d, hw = ch[-1], (256 // 2 ** (len(ch) - 1)) ** 2
                self.mod_emb = nn.Parameter(torch.zeros(4, d))
                self.pos = nn.Parameter(torch.zeros(1, 1, hw, d))
                layer = nn.TransformerEncoderLayer(d, 8, 2 * d, batch_first=True, norm_first=True)
                self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

        def forward(self, x):
            avail = x.flatten(2).abs().amax(-1) > 0  # (B, 4)
            w = avail[:, :, None, None, None].float()
            n = w.sum(1).clamp(min=1)
            h, skips = [x[:, m:m + 1] for m in range(4)], []
            for lvl in range(len(ch)):
                if lvl:
                    h = [F.max_pool2d(t, 2) for t in h]
                h = [self.enc[m][lvl](h[m]) for m in range(4)]
                S = torch.stack(h, 1)  # (B, 4, C, H, W)
                if fusion == "mmformer" and lvl == len(ch) - 1:
                    B, M, C, H, W = S.shape
                    t = S.flatten(3).transpose(2, 3) + self.pos + self.mod_emb[None, :, None]
                    t = self.tf(t.reshape(B, M * H * W, C), src_key_padding_mask=(~avail).repeat_interleave(H * W, 1))
                    S = t.reshape(B, M, H * W, C).transpose(2, 3).reshape(B, M, C, H, W)
                mean = (S * w).sum(1) / n
                if fusion == "hemis":
                    mean = torch.cat([mean, ((S - mean[:, None]) ** 2 * w).sum(1) / n], 1)
                skips.append(mean)
            y = skips[-1]
            for i in reversed(range(len(ch) - 1)):
                y = self.dec[i](torch.cat([self.up[i](y), skips[i]], 1))
            return self.head(y)

    return Net()


def load_split(split, zscore=False):
    import numpy as np
    import pandas as pd
    from PIL import Image

    df = pd.read_csv("/data/dataset.csv")
    df = df[df.split == split].reset_index(drop=True)
    x = np.stack([[np.array(Image.open(f"/data/{r[m + '_path']}")) for m in MODS] for _, r in df.iterrows()])
    y = np.stack([np.array(Image.open(f"/data/{r.mask_path}")) for _, r in df.iterrows()])
    x = x.astype("float32") / 255.0
    if zscore:  # per image & modality over the brain (union of non-zero pixels); background stays 0
        brain = x.max(1, keepdims=True) > 0
        n = brain.sum((2, 3), keepdims=True).clip(min=1)
        mu = (x * brain).sum((2, 3), keepdims=True) / n
        sd = np.sqrt((((x - mu) ** 2) * brain).sum((2, 3), keepdims=True) / n) + 1e-6
        x = np.where(brain, (x - mu) / sd, 0).astype("float32")
    x = np.pad(x, ((0, 0), (0, 0), (8, 8), (8, 8)))  # 240 -> 256
    y = np.pad(y.astype("int64"), ((0, 0), (8, 8), (8, 8)))
    return x, y, df


def region_dice(pred, gt):
    """Dice per region for one case. NaN when region absent in GT (excluded from mean)."""
    import numpy as np

    regions = {"NCR": [1], "ED": [2], "ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}
    out = {}
    for k, labels in regions.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        out[k] = float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum()))
    return out


def predict(models, x, subset, v2=False, et_min=0, bs=16):
    """Label map (B, H, W). v2: sigmoid WT/TC/ET averaged over models and 4 flips, small ET -> NCR."""
    import torch

    keep = torch.zeros(1, 4, 1, 1, device="cuda")
    keep[:, list(subset)] = 1
    flips = [(), (-1,), (-2,), (-2, -1)] if v2 else [()]
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), bs):
            xb = x[i:i + bs] * keep
            p = 0
            for m in models:
                for f in flips:
                    o = m(xb.flip(f) if f else xb).float()
                    o = torch.sigmoid(o) if v2 else torch.softmax(o, 1)
                    p = p + (o.flip(f) if f else o)
            if not v2:
                preds.append(p.argmax(1))
                continue
            p = p / (len(models) * len(flips))
            lab = torch.zeros_like(p[:, 0], dtype=torch.long)
            lab[p[:, 0] > 0.5] = 2  # WT
            lab[p[:, 1] > 0.5] = 1  # TC
            et = p[:, 2] > 0.5
            et &= (et.flatten(1).sum(1) >= et_min)[:, None, None]  # BraTS trick: tiny ET is usually wrong
            lab[et] = 3
            lab[(p[:, 2] > 0.5) & ~et] = 1
            preds.append(lab)
    return torch.cat(preds)


def mean_dice(models, x, y_np, subsets, v2=False, et_min=0, keys=("WT", "TC", "ET")):
    import numpy as np

    scores = []
    for s in subsets:
        p = predict(models, x, s, v2, et_min).cpu().numpy()
        d = [region_dice(p[i], y_np[i]) for i in range(len(p))]
        scores.append(np.nanmean([[c[k] for k in keys] for c in d]))
    return float(np.mean(scores))


def evaluate_and_save(models, model_name, mode, seed, v2, extra):
    """Tune small-ET threshold on val (v2), test on all 15 subsets, write run json + vis to the volume."""
    import numpy as np
    import torch
    from PIL import Image

    xva, yva, _ = load_split("val", zscore=v2)
    xte, yte, dte = load_split("test", zscore=v2)
    xva_t, xte_t = torch.tensor(xva, device="cuda"), torch.tensor(xte, device="cuda")
    et_min = 0
    if v2:
        scores = {t: mean_dice(models, xva_t, yva, SUBSETS, True, t, keys=("ET",)) for t in (0, 10, 25, 50, 100)}
        et_min = max(scores, key=scores.get)
    run = run_id(model_name, mode, seed)
    vis_dir = f"/out/vis/{run}"
    for d in (vis_dir, "/out/runs"):
        os.makedirs(d, exist_ok=True)
    results = []
    for s in SUBSETS:
        name = "+".join(MODS[i] for i in s)
        p = predict(models, xte_t, s, v2, et_min).cpu().numpy()[:, 8:-8, 8:-8]
        cases = [region_dice(p[i], yte[i, 8:-8, 8:-8]) for i in range(len(p))]
        agg = {k: float(np.nanmean([c[k] for c in cases])) for k in cases[0]}
        per_cat = {
            cat: {k: float(np.nanmean([c[k] for c, cc in zip(cases, dte.category) if cc == cat])) for k in cases[0]}
            for cat in sorted(dte.category.unique())
        }
        results.append({"subset": name, "n_mods": len(s), "dice": agg, "per_category": per_cat,
                        "per_case": [{"prefix": pr, **c} for pr, c in zip(dte.prefix, cases)]})
        if seed == 0:
            for i in range(N_VIS):
                Image.fromarray(p[i].astype("uint8")).save(f"{vis_dir}/{dte.prefix[i]}__{name.replace('+', '_')}.png")
    out = {"model": model_name, "mode": mode, "seed": seed, "et_min": et_min, "results": results, **extra}
    with open(f"/out/runs/{run}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return out


def augment_v2(xb, yb):
    """Per-sample flips, rotation +-15 deg, scale +-15%, mild elastic warp, brain-only intensity jitter."""
    import math

    import torch
    import torch.nn.functional as F

    B, dev = len(xb), xb.device
    for dim in (-1, -2):
        f = torch.rand(B, device=dev) < 0.5
        xb, yb = torch.where(f[:, None, None, None], xb.flip(dim), xb), torch.where(f[:, None, None], yb.flip(dim), yb)
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.pi / 12
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.15
    theta = torch.stack([torch.stack([ang.cos() / sc, -ang.sin() / sc, torch.zeros_like(sc)], 1),
                         torch.stack([ang.sin() / sc, ang.cos() / sc, torch.zeros_like(sc)], 1)], 1)
    grid = F.affine_grid(theta, list(xb.shape), align_corners=False)
    grid = grid + F.interpolate(torch.randn(B, 2, 8, 8, device=dev) * 0.02, size=xb.shape[-2:],
                                mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    yb = F.grid_sample(yb[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()
    brain = (xb != 0).float()
    xb = xb * (1 + 0.1 * torch.randn(B, 4, 1, 1, device=dev)) + 0.1 * torch.randn(B, 4, 1, 1, device=dev) * brain
    return xb, yb


@app.function(image=image, gpu="L4", volumes={"/out": vol}, timeout=4 * 3600)
def train_eval(model_name: str, mode: str, epochs: int = 150, seed: int = 0):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from monai.losses import DiceCELoss

    v2 = mode.startswith("v2")
    p_full = 0.5 if mode == "v2p50" else 0.3
    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr, ytr, _ = load_split("train", zscore=v2)
    xva, yva, _ = load_split("val", zscore=v2)
    xtr_t, ytr_t = torch.tensor(xtr, device="cuda"), torch.tensor(ytr, device="cuda")
    xva_t = torch.tensor(xva, device="cuda")

    model = build_model(model_name, classes=3 if v2 else 4).cuda()
    steps_per_ep = (len(xtr) + 15) // 16
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=epochs * steps_per_ep)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    teacher = None
    if mode == "kd":  # teacher = this architecture's baseline run, sees all 4 modalities
        teacher = build_model(model_name).cuda().eval()
        teacher.load_state_dict(torch.load(f"/out/ckpt/{model_name}__baseline.pt", map_location="cuda"))
        teacher.requires_grad_(False)
    # baseline selects on full set; everything else selects on the average over all subsets
    val_subsets = SUBSETS[:1] if mode == "baseline" else SUBSETS
    best, best_state, history = -1.0, None, []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr_t), device="cuda")
        tot = 0.0
        for i in range(0, len(perm), 16):
            idx = perm[i:i + 16]
            xb, yb = xtr_t[idx], ytr_t[idx]
            if v2:
                xb, yb = augment_v2(xb, yb)
            else:
                # ponytail: batch-level flips/rot90 kept as-is so the original runs stay reproducible
                if torch.rand(1) < 0.5:
                    xb, yb = xb.flip(-1), yb.flip(-1)
                if torch.rand(1) < 0.5:
                    xb, yb = xb.flip(-2), yb.flip(-2)
                k = int(torch.randint(0, 4, (1,)))
                xb, yb = torch.rot90(xb, k, (-2, -1)), torch.rot90(yb, k, (-2, -1))
                xb = xb * (1 + 0.1 * torch.randn(len(xb), 4, 1, 1, device="cuda"))  # per-channel intensity scale
            x_full = xb
            if mode != "baseline":
                # modality dropout: keep all with prob p_full, else a uniform random non-empty subset
                keep = torch.ones(len(xb), 4, device="cuda")
                for j in range(len(xb)):
                    if torch.rand(1) > p_full:
                        keep[j] = 0
                        keep[j, list(SUBSETS[int(torch.randint(0, 15, (1,)))])] = 1
                xb = xb * keep[:, :, None, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb.contiguous()).float()
            if v2:
                # region-based: WT / TC / ET as overlapping sigmoid channels, BCE + batch soft-Dice
                t = torch.stack([yb > 0, (yb == 1) | (yb == 3), yb == 3], 1).float()
                p = torch.sigmoid(logits)
                dice = (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
                loss = F.binary_cross_entropy_with_logits(logits, t) + (1 - dice).mean()
            else:
                loss = loss_fn(logits, yb[:, None])
            if teacher is not None:
                # per-pixel KL(teacher || student) at temperature T=2, weight 1
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_logp = torch.log_softmax(teacher(x_full.contiguous()).float() / 2, 1)
                s_logp = torch.log_softmax(logits / 2, 1)
                loss = loss + (t_logp.exp() * (t_logp - s_logp)).sum(1).mean() * 4
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        entry = {"epoch": ep + 1, "loss": tot / len(xtr_t)}
        if (ep + 1) % 5 == 0 or ep + 1 == epochs:
            model.eval()
            entry["val_dice"] = mean_dice([model], xva_t, yva, val_subsets, v2)
            if entry["val_dice"] > best:
                best = entry["val_dice"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(entry)
        print(run_id(model_name, mode, seed), entry, flush=True)

    model.load_state_dict(best_state)
    model.eval()
    os.makedirs("/out/ckpt", exist_ok=True)
    torch.save(best_state, f"/out/ckpt/{run_id(model_name, mode, seed)}.pt")
    return evaluate_and_save([model], model_name, mode, seed, v2,
                             {"epochs": epochs, "best_val": best, "history": history})


@app.function(image=image, gpu="L4", volumes={"/out": vol}, timeout=3600)
def ensemble_eval(mode: str, seed: int = 0):
    """Average the v2 checkpoints of ENSEMBLE members (same mode & seed) with flip TTA."""
    import torch

    models = []
    for m in ENSEMBLE:
        net = build_model(m, classes=3).cuda().eval()
        net.load_state_dict(torch.load(f"/out/ckpt/{run_id(m, mode, seed)}.pt", map_location="cuda"))
        models.append(net)
    return evaluate_and_save(models, "ensemble", mode, seed, True, {"epochs": 0, "best_val": None, "history": []})


@app.function(image=image, volumes={"/out": vol}, timeout=1800)
def export_samples():
    """Copy input modalities + GT for the visualised test cases into the volume."""
    import shutil

    import pandas as pd

    df = pd.read_csv("/data/dataset.csv")
    df = df[df.split == "test"].reset_index(drop=True).head(N_VIS)
    for _, r in df.iterrows():
        d = f"/out/samples/{r.prefix}"
        os.makedirs(d, exist_ok=True)
        for f in MODS + ["mask", "mask_vis"]:
            shutil.copy(f"/data/test/{r.prefix}/{f}.png", f"{d}/{f}.png")
    vol.commit()
    return df[["prefix", "category", "labels_present", "n_tumor_pixels"]].to_dict("records")


@app.function(image=image, volumes={"/out": vol})
def collect_runs():
    """All finished runs on the volume; seeds of one (model, mode) are averaged into one record (+ std)."""
    import glob
    from collections import defaultdict

    import numpy as np

    groups = defaultdict(list)
    for f in sorted(glob.glob("/out/runs/*.json")):
        r = json.load(open(f))
        groups[(r["model"], r["mode"])].append(r)
    runs = []
    for rs in groups.values():
        rs.sort(key=lambda r: r.get("seed", 0))
        base = rs[0]  # seed 0 keeps per-case scores + vis for the viewer
        base["n_seeds"] = len(rs)
        if len(rs) > 1:
            for i, res in enumerate(base["results"]):
                vals = {k: [r["results"][i]["dice"][k] for r in rs] for k in res["dice"]}
                res["dice"] = {k: float(np.nanmean(v)) for k, v in vals.items()}
                res["dice_std"] = {k: float(np.nanstd(v)) for k, v in vals.items()}
        runs.append(base)
    order = {(m, md): i for i, (m, md) in enumerate(itertools.product(MODELS, MODES))}
    return sorted(runs, key=lambda r: order.get((r["model"], r["mode"]), 99))


def summary_json(samples, runs):
    keys = ("model", "mode", "epochs", "best_val", "history", "results", "n_seeds", "et_min")
    summary = {
        "modalities": MODS,
        "subsets": ["+".join(MODS[i] for i in s) for s in SUBSETS],
        "samples": samples,
        "runs": [{k: r.get(k) for k in keys} for r in runs],
    }
    return json.dumps(summary).replace("NaN", "null")  # ponytail: no string field contains "NaN"


@app.function(image=image, volumes={"/out": vol}, timeout=12 * 3600)
def orchestrate(models: str, modes: str, seeds: str, epochs: int, ensemble: bool, wait_min: int = 0):
    """Whole experiment server-side, so the laptop can be switched off after `spawn`.

    Skips runs already on the volume with the same epoch count; writes /out/web/results.json at the end.
    Deploy + launch:  modal deploy pipeline.py
                      python -c "import modal; modal.Function.from_name('brats-modality-ablation', 'orchestrate').spawn(...)"
    Fetch later:      modal volume get brats-ablation web/results.json web/ --force
    """
    import time

    time.sleep(wait_min * 60)  # lets an already-running client-side launch finish first; its runs are then skipped
    vol.reload()
    jobs = []
    for m, md, s in itertools.product(models.split(","), modes.split(","), map(int, seeds.split(","))):
        f = f"/out/runs/{run_id(m, md, s)}.json"
        if not (os.path.exists(f) and json.load(open(f)).get("epochs") == epochs):
            jobs.append((m, md, epochs, s))
    print("training", len(jobs), "runs:", jobs, flush=True)
    list(train_eval.starmap(jobs))
    if ensemble:
        list(ensemble_eval.starmap([(md, int(s)) for md in modes.split(",") for s in seeds.split(",")]))
    vol.reload()
    os.makedirs("/out/web", exist_ok=True)
    with open("/out/web/results.json", "w") as f:
        f.write(summary_json(export_samples.local(), collect_runs.local()))
    vol.commit()
    print("wrote /out/web/results.json", flush=True)


@app.local_entrypoint()
def main(epochs: int = 150, models: str = ",".join(MODELS[:5]), modes: str = "baseline,adaptive",
         seeds: str = "0", train: bool = True, ensemble: bool = False):
    jobs = [(m, md, epochs, int(s)) for m in models.split(",") for md in modes.split(",") for s in seeds.split(",")]
    samples = export_samples.remote()
    if train:
        list(train_eval.starmap(jobs))
    if ensemble:
        list(ensemble_eval.starmap([(md, int(s)) for md in modes.split(",") for s in seeds.split(",")]))
    runs = collect_runs.remote()
    os.makedirs("web", exist_ok=True)
    with open("web/results.json", "w") as f:
        f.write(summary_json(samples, runs))
    for r in runs:
        full = r["results"][0]["dice"]
        print(f"{r['model']:14s} {r['mode']:9s} x{r['n_seeds']} full: " + " ".join(f"{k}={v:.3f}" for k, v in full.items()))
    print("wrote web/results.json")
