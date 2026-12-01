"""Missing-modality ablation for 3D BraTS 2023 segmentation (Topic 1 in 3D), on Modal.

Run:   MODAL_PROFILE=endercreeper7590 modal run pipeline3d.py --iters 30 --n-test 2   # smoke test, prints s/it + cost
       MODAL_PROFILE=endercreeper7590 modal run --detach pipeline3d.py                 # full "hemat" run (8k iters)
Fetch: MODAL_PROFILE=endercreeper7590 modal volume get brats3d-ablation web/results3d.json web/ --force
Curriculum only (control + curriculum, ~$2):
       MODAL_PROFILE=yaraxoaraal modal run --detach pipeline3d.py --runs m3ae:adaptive,m3ae:curriculum

Data   volume brats3d (download_brats3d.py); split = brain_segmentation/dataset.csv, i.e. the same 387
       patients as the 2D study. Volumes are cropped to the brain, z-scored per modality, cached as npz.
Runs   unet3d   baseline / adaptive / kd : Topic 1 experiments, missing channels are zero-filled.
       hemis3d, rfnet3d, mmformer3d, shaspec3d, m3ae (adaptive) : compact re-implementations of each
       paper's core idea in one shared harness (same data, aug, loss, eval) - not the official repos.
Eval   all 15 modality subsets on test, Dice NCR/ED/ET/TC/WT overall + per GLI/MEN/MET,
       relative drop = (Dice_full - Dice_subset) / Dice_full * 100.
"""
import itertools
import json
import os
import time

import modal

MODS = ["t1n", "t1c", "t2w", "t2f"]
SUBSETS = sorted(  # all 15 non-empty subsets, full set first
    (c for k in range(1, 5) for c in itertools.combinations(range(4), k)),
    key=lambda c: (-len(c), c),
)
RUNS = [("unet3d", "baseline"), ("unet3d", "adaptive"), ("hemis3d", "adaptive"), ("rfnet3d", "adaptive"),
        ("mmformer3d", "adaptive"), ("shaspec3d", "adaptive"), ("m3ae", "adaptive"), ("unet3d", "kd"),
        ("m3ae", "curriculum"), ("m3ae", "curriculum_t1c"),
        ("m3ae", "x_w3"), ("m3ae", "x_cs_rg"), ("m3ae", "x_cs_rg_w3"), ("m3ae", "x_cs_rg_w3_fd"),
        ("m3ae", "x_w2"), ("m3ae", "x_w5"), ("m3ae", "x_w3_n"), ("m3ae", "x_w3_kd"),
        ("m3ae", "x_w3_ds"), ("m3ae", "x_w3_ema"), ("m3ae", "x_w3_kd_n"), ("m3ae", "x_w3_kd_n_ds_ema"),
        ("m3ae", "x_w2_ds_ema"), ("m3ae", "x_w3_ds_ema"), ("m3ae", "x_w2_kd_ds_ema"),
        ("m3ae", "x_w2_kd_ds_ema_fm"), ("m3ae", "x_w2_kd_ds_ema_rc"), ("m3ae", "x_w2_kd_ds_ema_te"),
        ("rfnet3d", "x_w2_ema"), ("unet3d", "x_w2_ema"), ("m3ae", "x_w2_kd_ds_ema_xd"),
        ("m3ae", "x_w2_kd_ds_ema_lr1"), ("m3ae", "x_w2_kd_ds_ema_sf"), ("m3ae", "x_w2_kd_ds_ema_mk"),
        ("unet3d", "x_w2_kd_ds_ema_sf"), ("rfnet3d", "x_w2_kd_ds_ema_sf"),
        ("m3ae", "x_sf"), ("m3ae", "x_w2_kd_ds_ema_sf2"), ("rfnet3d", "x_w2_kd_ds_ema_sf_n"),
        ("m3ae", "x_w2_kd_ds_ema_sf_mc")]
ALLOWED_RUNS = set(RUNS) | {
    ("unet3d", "x_sf"),
    ("rfnet3d", "x_sf"),
    ("mednext3d", "x_sf"),
    ("mednext3d", "x_w2_kd_ds_ema_sf"),
    ("mednext3d", "x_w2_kd_ds_ema_sf_n"),
}
CROP, BS, P_FULL = 96, 2, 0.3  # ponytail: "hemat" budget; 128^3 crops + more iters if credits allow
# mode "curriculum" (mentor: T1c missing = hardest level): the subsets modality dropout may pick grow over training.
# (start fraction of iters, fewest modalities kept if T1c is kept, fewest if T1c is dropped; 5 = never)
CURRICULUM = [(0.00, 4, 5),   # Baseline: all 4 sequences
              (0.10, 1, 5),   # + every subset that keeps T1c: S1 (no T2f), S3 (T1n+T1c), ...
              (0.30, 1, 3),   # + S2 (T1n+T2w+T2f), the only 3-sequence subset without T1c
              (0.50, 1, 1)]   # + S4 (T1n+T2f), S5 (T1n), ...: all 15 subsets, identical to "adaptive" from here on
# mode "curriculum_t1c": same stages, but in the last stage a dropped sample loses T1c with prob Q_HARD, so the total
# share of T1c-free training samples matches "adaptive" (~33%) instead of falling to ~18% as in "curriculum".
Q_HARD = 0.9
# modes "x_<flags>": same sampling of modality subsets as "adaptive", ET-focused changes that can be ablated:
#   cs  class-balanced patch centring: pick a present tumour class uniformly, then a voxel of it (nnU-Net v2)
#   rg  region-based loss: sigmoid WT/TC/ET, Dice + BCE per region (Isensee et al., nnU-Net BraTS 2020)
#   w<k> class curriculum: ET loss weight ramps 1 -> k over the first half of training, only for samples whose
#        T1c was dropped (samples with T1c keep weight 1, so T1c-present scenarios are not traded away)
#   fd  feature distillation: MSE between bottleneck features of the dropped input and of the full input
#       (no grad), weight 0.1 as in the official M3AE run.sh (--weight_kl 0.1)
#   n   the w<k> ramp also applies to NCR (class 1), to stop ET from taking over necrosis
#   kd  T1c-focused self-distillation: for T1c-dropped samples the voxel KL is weighted 1 + (w_ET - 1) * p_teacher(ET)
#   ds  deep supervision (nnU-Net): seg loss also on 2 lower decoder levels, weights 1, 1/2, 1/4
#   ema evaluate an exponential moving average of the fine-tune weights (decay EMA)
#   fm  multi-scale feature distillation (HAD-Net idea, MSE instead of adversarial): T1c-dropped samples match the
#       teacher's bottleneck + 3 lower decoder features, voxel weight 1 + (w_ET - 1) * p_teacher(ET), total weight AUX_W
#   rc  T1c reconstruction stays on during fine-tuning: for T1c-dropped samples the idle reconstruction head predicts
#       T1c (MSE, tumour voxels weighted RC_TUMOUR), total weight AUX_W
#   te  the self-distillation teacher is the EMA model (Mean Teacher, Tarvainen & Valpola 2017); needs ema
#   xd  extra data: train on dataset_xd.csv (the 270 train patients + every other BraTS 2023 GLI/MEN/MET case on
#       the raw volume, minus other timepoints of val/test patients; val/test unchanged). Patients are drawn
#       category-balanced so MET (only 31 extra cases) keeps its share. Needs more container RAM (XD_MEM).
#   lr1 fine-tune peak LR 1e-3 instead of 3e-4 (OneCycle); the model is still far from converged at 8k iters
#   sf  Schedule-Free AdamW (Defazio et al., NeurIPS 2024) at lr 1e-3, 5% warmup, no OneCycle; its own iterate
#       average replaces EMA (the ema flag is ignored)
#   mk  margin-aware KD (MMANet, Wei et al. 2023): for T1c-dropped samples the voxel KL is further weighted
#       1 + MK_W * 2 * min(p_teacher(NCR), p_teacher(ET)), i.e. most where the teacher is torn between NCR and ET
#   sf2 as sf, at lr 2e-3 (the Schedule-Free README suggests 1-10x the usual AdamW lr)
#   mc  modality-mask channels (DynUNet models): 4 constant 0/1 channels say which sequences are present. A missing
#       sequence is zero-filled, but after z-scoring 0 is also the mean brain intensity, so inside a 96^3 patch a
#       dropped T1c looks like a flat average image; the mask removes that ambiguity
EMA = 0.999
LR, LR1, MK_W = 3e-4, 1e-3, 2.0
XD_CSV, XD_MEM = "/data/dataset_xd.csv", 98304  # 2,320 train volumes x ~27.7 MiB float16 (~63 GiB) held in RAM
AUX_W, RC_TUMOUR = 0.1, 5  # AUX_W as in the official M3AE run.sh (--weight_kl 0.1)
# Every run also reports "results_cal": an ET logit offset for T1c-free inputs, chosen on val S2 (logit adjustment).
BIAS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def flags(mode):
    return set(mode.split("_")[1:]) if mode.startswith("x_") else set()


def decode(logit, region, b=0.0):
    """(4, D, H, W) logits -> label map; b is added to the ET logit."""
    logit = logit.clone()
    logit[3] += b
    if not region:
        return logit.argmax(0)
    seg = (logit[1] > 0).long() * 2  # channels 1-3 = WT, TC, ET; sigmoid > 0.5 <=> logit > 0
    seg[logit[2] > 0] = 1
    seg[logit[3] > 0] = 3
    return seg


def allowed(mode, frac):
    """Subsets modality dropout may pick at this point of training (T1c is channel 1)."""
    if not mode.startswith("curriculum"):
        return SUBSETS
    _, with_t1c, without_t1c = [c for c in CURRICULUM if frac >= c[0]][-1]
    return [s for s in SUBSETS if len(s) >= (with_t1c if 1 in s else without_t1c)]
GPU = "A100-40GB"
PRICE_H = 2.0988 + 4 * 0.04716 + 24 * 0.007992  # GPU + 4 cores + 24 GiB, $/h (modal.com/pricing, Oct 2026)

app = modal.App("brats3d-ablation")
raw = modal.Volume.from_name("brats3d")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "monai==1.4.0", "nibabel", "numpy<2.2", "pandas", "schedulefree")
    .add_local_file("brain_segmentation/dataset.csv", "/data/dataset.csv")
    .add_local_file("data/dataset_xd.csv", XD_CSV)
)


def run_id(model, mode, iters=8000, seed=0):
    if seed < 0:
        raise ValueError("seed must be non-negative")
    suffix = (f"__{iters}it" if iters != 8000 else "") + (f"__seed{seed}" if seed else "")
    return f"{model}__{mode}{suffix}"  # seed 0 keeps existing artifact names


@app.function(image=image, volumes={"/raw": raw, "/out": vol}, cpu=2, memory=4096, timeout=1800)
def prep(prefix: str):
    """nii.gz -> brain-cropped, per-modality z-scored float16 npz (background stays exactly 0)."""
    import nibabel as nib
    import numpy as np

    d = f"/raw/{prefix.split('-')[1]}/{prefix}/{prefix}"
    x = np.stack([nib.load(f"{d}-{m}.nii.gz").get_fdata(dtype=np.float32) for m in MODS])
    y = np.asarray(nib.load(f"{d}-seg.nii.gz").dataobj).astype(np.uint8)
    brain = (x != 0).any(0)
    bounds = [np.flatnonzero(brain.any(axis=tuple(d for d in range(3) if d != axis)))
              for axis in range(3)]
    if any(not len(b) for b in bounds):
        raise ValueError(f"No nonzero MRI voxels: {prefix}")
    lo, hi = [int(b[0]) for b in bounds], [int(b[-1]) + 1 for b in bounds]
    tumor_bounds = [np.flatnonzero((y > 0).any(axis=tuple(d for d in range(3) if d != axis)))
                    for axis in range(3)]
    if any(len(b) and (b[0] < lo[i] or b[-1] >= hi[i])
           for i, b in enumerate(tumor_bounds)):
        raise ValueError(f"Segmentation extends outside MRI-derived crop: {prefix}")
    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    x, y = x[(slice(None),) + sl], y[sl]
    brain = (x != 0).any(0)
    for m in range(4):
        v = x[m][brain]
        x[m] = np.where(brain, (x[m] - v.mean()) / (v.std() + 1e-6), 0)
    os.makedirs("/out/prep", exist_ok=True)
    np.savez(f"/out/prep/{prefix}.npz", x=x.astype(np.float16), y=y)
    vol.commit()


def load_split(split, n=0, csv="/data/dataset.csv"):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(csv)
    df = df[df.split == split].reset_index(drop=True)
    if csv == XD_CSV:  # extra raw cases that failed prep (e.g. a corrupt .nii.gz) are left out
        ok = [os.path.exists(f"/out/prep/{p}.npz") for p in df.prefix]
        print(f"{split}: {len(ok) - sum(ok)} volumes without prep skipped", flush=True)
        df = df[ok].reset_index(drop=True)
    if n:
        df = df.head(n)
    xs, ys = [], []
    for p in df.prefix:
        d = np.load(f"/out/prep/{p}.npz")
        xs.append(d["x"])
        ys.append(d["y"])
    return xs, ys, df


def sample_batch(xs, ys, fgs, rng, p=None, batch_size=BS):
    """Random CROP^3 patches; half centred on a tumour voxel (nnU-Net style foreground oversampling).
    p: per-volume sampling probabilities (None = uniform)."""
    import numpy as np

    xb, yb = [], []
    for _ in range(batch_size):
        i = int(rng.choice(len(xs), p=p)) if p is not None else int(rng.integers(len(xs)))
        x, y, fg = xs[i], ys[i], fgs[i]
        if isinstance(fg, list):  # per-class voxel lists ("cs"): choose a present class uniformly
            fg = [f for f in fg if len(f)]
            fg = fg[int(rng.integers(len(fg)))] if fg else []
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


def build_model(name, ds=False, mc=False):
    if name in ("unet3d", "m3ae"):
        from monai.networks.nets import DynUNet

        # nnU-Net-like residual 3D U-Net; m3ae gets 4 extra output channels for modality reconstruction.
        # ds: 2 extra deep-supervision heads; in train mode the output is (B, 3, C, D, H, W), in eval mode unchanged
        return DynUNet(spatial_dims=3, in_channels=8 if mc else 4, out_channels=8 if name == "m3ae" else 4,
                       kernel_size=[3] * 5, strides=[1, 2, 2, 2, 2], upsample_kernel_size=[2] * 4,
                       filters=[32, 64, 128, 256, 320], norm_name="instance", res_block=True,
                       deep_supervision=ds, deep_supr_num=2)
    if name == "mednext3d":
        return mednext3d_net(ds=ds)
    return multi_encoder_net(name[:-2], ds=ds)


def mednext3d_net(ch=(24, 48, 96, 192, 256), classes=4, ds=False):
    """Large-kernel 3D ConvNeXt (MedNeXt-style) with Modality-Mask FiLM & Selective-Kernel bottleneck.

    Detects present modalities from zeroed channels automatically, removing zero-vs-mean ambiguity
    while keeping a single 4-channel input interface.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FiLM3d(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(True), nn.Linear(32, 2 * c))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, x, avail):
            gb = self.mlp(avail).view(x.shape[0], 2, x.shape[1], 1, 1, 1)
            return x * (1 + gb[:, 0]) + gb[:, 1]

    class MedNeXtBlock(nn.Module):
        def __init__(self, c, exp=2, k=5):
            super().__init__()
            self.dw = nn.Conv3d(c, c, k, padding=k // 2, groups=c)
            self.norm = nn.GroupNorm(min(8, c), c)
            self.pw1 = nn.Conv3d(c, c * exp, 1)
            self.pw2 = nn.Conv3d(c * exp, c, 1)

        def forward(self, x):
            h = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
            return x + h

    class SKBottleneck(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.b5 = MedNeXtBlock(c, exp=2, k=5)
            self.b7 = MedNeXtBlock(c, exp=2, k=7)
            self.gate = nn.Sequential(nn.Linear(c + 4, 32), nn.SiLU(True), nn.Linear(32, 2))

        def forward(self, x, avail):
            h5, h7 = self.b5(x), self.b7(x)
            w = torch.softmax(self.gate(torch.cat([x.mean((2, 3, 4)), avail], 1)), 1)
            return w[:, 0, None, None, None, None] * h5 + w[:, 1, None, None, None, None] * h7

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            L = len(ch)
            self.stem = nn.Conv3d(4, ch[0], 3, padding=1)
            self.enc = nn.ModuleList(
                nn.Sequential(MedNeXtBlock(c, exp=2, k=5), MedNeXtBlock(c, exp=2, k=5)) for c in ch[:-1]
            )
            self.enc_film = nn.ModuleList(FiLM3d(c) for c in ch[:-1])
            self.down = nn.ModuleList(nn.Conv3d(ch[i], ch[i + 1], 2, stride=2) for i in range(L - 1))
            self.bot = SKBottleneck(ch[-1])
            self.bot_film = FiLM3d(ch[-1])
            self.up = nn.ModuleList(nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(L - 1))
            self.proj = nn.ModuleList(nn.Conv3d(2 * ch[i], ch[i], 1) for i in range(L - 1))
            self.dec = nn.ModuleList(MedNeXtBlock(ch[i], exp=2, k=5) for i in range(L - 1))
            self.dec_film = nn.ModuleList(FiLM3d(ch[i]) for i in range(L - 1))
            self.head = nn.Conv3d(ch[0], classes, 1)
            self.ds_heads = nn.ModuleList(nn.Conv3d(ch[i], classes, 1) for i in (1, 2)) if ds else None

        def forward(self, x):
            avail = (x.flatten(2).abs().amax(-1) > 0).float()
            h = self.stem(x)
            skips = []
            for blk, film, dn in zip(self.enc, self.enc_film, self.down):
                h = film(blk(h), avail)
                skips.append(h)
                h = dn(h)
            h = self.bot_film(self.bot(h, avail), avail)
            deep = {}
            for i in reversed(range(len(ch) - 1)):
                h = self.proj[i](torch.cat([self.up[i](h), skips[i]], 1))
                h = self.dec_film[i](self.dec[i](h), avail)
                deep[i] = h
            if self.ds_heads is None or not self.training:
                return self.head(h)
            aux = [F.interpolate(hd(deep[i]), size=x.shape[2:], mode="trilinear", align_corners=False)
                   for hd, i in zip(self.ds_heads, (1, 2))]
            return torch.stack([self.head(h)] + aux, 1)

    return Net()


def multi_encoder_net(fusion, ch=(16, 32, 64, 128, 256), classes=4, ds=False):
    """One small 3D CNN encoder per modality; features of the available modalities are fused per scale.

    hemis    concat(mean, variance) over available modalities (HeMIS, Havaei et al. 2016).
    mmformer bottleneck tokens of available modalities pass a masked transformer with modality
             embeddings, then masked mean (mmFormer, Zhang et al. 2022; intra-modal transformer and
             auxiliary decoders dropped).
    rfnet    region-aware fusion: soft region maps from the available features, then per-region
             attention over available modalities (RFNet RFM, Ding et al. 2021; aux decoders dropped).
    shaspec  shared encoder (weights shared across modalities) + specific encoders; a missing slot is
             filled with the mean shared feature; aux = modality classification on specific features +
             L1 alignment of shared features (ShaSpec, Wang et al. 2023).
    A modality counts as missing when its input channel is all zeros, so callers keep zero-filling.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    L = len(ch)

    def block(i, o):
        return nn.Sequential(
            nn.Conv3d(i, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01, True),
            nn.Conv3d(o, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01, True))

    def encoder():
        return nn.ModuleList(block(i, o) for i, o in zip((1,) + ch[:-1], ch))

    class RegionFusion(nn.Module):
        def __init__(self, c, K=4):  # K regions: background, NCR, ED, ET
            super().__init__()
            self.region = nn.Conv3d(4 * c, K, 1)
            self.att = nn.ModuleList(nn.Linear(c, 1) for _ in range(K))
            self.out = nn.Conv3d(K * c, c, 1)

        def forward(self, S, avail):  # S (B, M, C, D, H, W), missing slots already zeroed
            P = torch.softmax(self.region(S.flatten(1, 2)), 1)
            fused = []
            for k, att in enumerate(self.att):
                Fk = S * P[:, None, k:k + 1]
                a = att(Fk.mean((3, 4, 5))).squeeze(-1).masked_fill(~avail, -1e4)
                fused.append((Fk * torch.softmax(a, 1)[:, :, None, None, None, None]).sum(1))
            return self.out(torch.cat(fused, 1))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            k = 2 if fusion == "hemis" else 1  # hemis skips carry mean + variance
            self.enc = nn.ModuleList(encoder() for _ in range(4))
            self.up = nn.ModuleList(nn.ConvTranspose3d(ch[i + 1] * (k if i + 2 == L else 1), ch[i], 2, stride=2)
                                    for i in range(L - 1))
            self.dec = nn.ModuleList(block(ch[i] * (1 + k), ch[i]) for i in range(L - 1))
            self.head = nn.Conv3d(ch[0], classes, 1)
            # ds: heads on decoder levels 1 and 2, same (B, 3, C, D, H, W) train-mode output as DynUNet
            self.ds_heads = nn.ModuleList(nn.Conv3d(ch[i], classes, 1) for i in (1, 2)) if ds else None
            if fusion == "mmformer":
                d = ch[-1]
                self.mod_emb = nn.Parameter(torch.zeros(4, d))
                self.pos = nn.Parameter(torch.zeros(1, 1, (CROP // 2 ** (L - 1)) ** 3, d))
                layer = nn.TransformerEncoderLayer(d, 8, 2 * d, batch_first=True, norm_first=True)
                self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            if fusion == "rfnet":
                self.rfm = nn.ModuleList(RegionFusion(c) for c in ch)
            if fusion == "shaspec":
                self.shared = encoder()
                self.proj = nn.ModuleList(nn.Conv3d(4 * c, c, 1) for c in ch)
                self.cls = nn.Linear(ch[-1], 4)
            self.aux = 0

        def forward(self, x):
            avail = x.flatten(2).abs().amax(-1) > 0  # (B, 4)
            a6 = avail[:, :, None, None, None, None]
            n = a6.sum(1).clamp(min=1)
            h = [x[:, m:m + 1] for m in range(4)]
            g = list(h)
            skips, self.aux = [], 0
            for lvl in range(L):
                if lvl:
                    h = [F.max_pool3d(t, 2) for t in h]
                    g = [F.max_pool3d(t, 2) for t in g] if fusion == "shaspec" else g
                h = [self.enc[m][lvl](h[m]) for m in range(4)]
                S = torch.stack(h, 1) * a6
                if fusion == "shaspec":
                    g = [self.shared[lvl](g[m]) for m in range(4)]
                    G = torch.stack(g, 1) * a6
                    mg = G.sum(1) / n
                    feat = torch.where(a6, S + G, mg[:, None])
                    fused = self.proj[lvl](feat.flatten(1, 2))
                    if lvl == L - 1 and self.training:
                        cls = self.cls(S.mean((3, 4, 5))).float()  # (B, M, 4): which modality is this?
                        tgt = torch.arange(4, device=x.device).expand(len(x), 4)
                        l1 = ((G - mg[:, None]).abs().mean((2, 3, 4, 5)) * avail).sum() / avail.sum()
                        self.aux = F.cross_entropy(cls[avail], tgt[avail]) + l1.float()
                elif fusion == "rfnet":
                    fused = self.rfm[lvl](S, avail)
                else:
                    if fusion == "mmformer" and lvl == L - 1:
                        B, M, C, D, H, W = S.shape
                        t = S.flatten(3).transpose(2, 3) + self.pos + self.mod_emb[None, :, None]
                        t = self.tf(t.reshape(B, M * D * H * W, C),
                                    src_key_padding_mask=(~avail).repeat_interleave(D * H * W, 1))
                        S = t.reshape(B, M, D * H * W, C).transpose(2, 3).reshape(B, M, C, D, H, W) * a6
                    fused = S.sum(1) / n
                    if fusion == "hemis":
                        fused = torch.cat([fused, ((S - fused[:, None]) ** 2 * a6).sum(1) / n], 1)
                skips.append(fused)
            y, deep = skips[-1], {}
            for i in reversed(range(L - 1)):
                y = self.dec[i](torch.cat([self.up[i](y), skips[i]], 1))
                deep[i] = y
            if self.ds_heads is None or not self.training:
                return self.head(y)
            aux = [F.interpolate(h(deep[i]), size=x.shape[2:], mode="trilinear")
                   for h, i in zip(self.ds_heads, (1, 2))]
            return torch.stack([self.head(y)] + aux, 1)

    return Net()


def region_dice(pred, gt):
    """Dice per region for one case. NaN when region absent in GT (excluded from mean)."""
    import numpy as np

    regions = {"NCR": [1], "ED": [2], "ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}
    out = {}
    for k, labels in regions.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        out[k] = float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum()))
    # ET error type (mentor): recall low = too cautious, precision low = overshoots; volumes in voxels
    p, g = pred == 3, gt == 3
    tp, ps, gs = (p & g).sum(), p.sum(), g.sum()
    out["ET_rec"] = float(tp / gs) if gs else float("nan")
    out["ET_prec"] = float(tp / ps) if gs and ps else float("nan")  # undefined when nothing is predicted
    out["ET_vol_pred"], out["ET_vol_gt"] = float(ps), float(gs)
    return out


def evaluate(model, n_test, region=False, tta=False, per_subset=False, mask_ch=False):
    """Sliding-window inference on every test volume for all 15 subsets (missing channels zeroed).
    Also picks an ET logit offset for T1c-free inputs on val S2 (t1n+t2w+t2f); returns
    (results, results_cal, cal) where results_cal applies that offset to every T1c-free subset.
    tta: average logits over the 8 axis flips (8x inference cost).
    per_subset: pick a separate offset on val for each of the 7 T1c-free subsets (MMA-LTS idea)."""
    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    flips = [f for k in range(4) for f in itertools.combinations((2, 3, 4), k)] if tta else [()]

    def infer(x, s):
        keep = torch.zeros(1, 4, 1, 1, 1, device="cuda")
        keep[:, list(s)] = 1
        xt = torch.from_numpy(x).cuda().float()[None] * keep
        pred = (lambda t: model(torch.cat([t, keep.expand(len(t), -1, *t.shape[2:])], 1))[:, :4]) if mask_ch \
            else (lambda t: model(t)[:, :4])
        acc = 0
        for f in flips:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = sliding_window_inference(xt.flip(f) if f else xt, (CROP,) * 3, 4, pred,
                                              overlap=0.25, mode="gaussian").float()
            acc = acc + (lg.flip(f) if f else lg)
        return acc[0] / len(flips)

    def score(logit, y, b=0.0):
        return region_dice(decode(logit, region, b).cpu().numpy(), y)

    xv, yv, _ = load_split("val", n_test)
    val_subsets = [s for s in SUBSETS if 1 not in s] if per_subset else [(0, 2, 3)]
    vals, b_sub = {}, {}
    for vs in val_subsets:
        v = {b: [] for b in BIAS_GRID}
        for x, y in zip(xv, yv):
            logit = infer(x, vs)
            for b in BIAS_GRID:
                v[b].append(score(logit, y, b)["ET"])
        vals[vs] = {str(b): float(np.nanmean(c)) for b, c in v.items()}
        b_sub[vs] = max(BIAS_GRID, key=lambda b: (vals[vs][str(b)], -b))  # ties -> smaller offset
    val, b_star = vals[(0, 2, 3)], b_sub[(0, 2, 3)]
    del xv, yv

    xs, ys, df = load_split("test", n_test)
    results, results_cal = [], []
    for s in SUBSETS:
        cases, cases_cal = [], []
        for x, y in zip(xs, ys):
            logit = infer(x, s)
            cases.append(score(logit, y))
            b = b_sub.get(s, b_star)
            cases_cal.append(cases[-1] if 1 in s or b == 0 else score(logit, y, b))
        for out, cs in ((results, cases), (results_cal, cases_cal)):
            keys = list(cs[0])
            out.append({
                "subset": "+".join(MODS[i] for i in s), "n_mods": len(s),
                "dice": {k: float(np.nanmean([c[k] for c in cs])) for k in keys},
                "per_category": {cat: {k: float(np.nanmean([c[k] for c, cc in zip(cs, df.category) if cc == cat]))
                                       for k in keys} for cat in sorted(df.category.unique())},
                "per_case": [{"prefix": p, **c} for p, c in zip(df.prefix, cs)],
            })
    for out in (results, results_cal):
        full = out[0]["dice"]
        for r in out:
            r["rel_drop"] = {k: (full[k] - r["dice"][k]) / full[k] * 100 if full[k] else float("nan") for k in full}
    cal = {"val_et_s2": val, "b_star": b_star}
    if per_subset:
        cal["b_star_per_subset"] = {"+".join(MODS[i] for i in s): b for s, b in b_sub.items()}
        cal["val_et_per_subset"] = {"+".join(MODS[i] for i in s): v for s, v in vals.items()}
    return results, results_cal, cal


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=6 * 3600)
def train_eval(model_name: str, mode: str, iters: int = 8000, n_test: int = 0, seed: int = 0):
    import torch

    fl = flags(mode)
    xs, ys, df_train = load_split("train", csv=XD_CSV if "xd" in fl else "/data/dataset.csv")
    model, history, sec_per_it, train_sec = _fit_model(model_name, mode, iters, seed, xs, ys, df_train)
    os.makedirs("/out/ckpt", exist_ok=True)
    torch.save(model.state_dict(), f"/out/ckpt/{run_id(model_name, mode, iters, seed)}.pt")
    t_eval = time.time()
    results, results_cal, cal = evaluate(model, n_test, "rg" in fl, mask_ch="mc" in fl)
    out = {"model": model_name, "mode": mode, "seed": seed, "iters": iters, "n_test": n_test, "crop": CROP, "gpu": GPU,
           "sec_per_it": sec_per_it, "train_sec": train_sec, "eval_sec": time.time() - t_eval,
           "history": history, "results": results, "results_cal": results_cal, "cal": cal}
    os.makedirs("/out/runs", exist_ok=True)
    with open(f"/out/runs/{run_id(model_name, mode, iters, seed)}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return {k: v for k, v in out.items() if k not in ("results", "results_cal")} | {"full": results[0]["dice"]}


def _fit_model(model_name, mode, iters, seed, xs, ys, df_train, *,
               microbatch=BS, max_steps=None, on_step=None,
               checkpoint_path=None, resume=False, checkpoint_every=250,
               checkpoint_identity=None):
    """Train on preloaded cases; optional atomic checkpoints preserve full optimizer state."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from monai.losses import DiceCELoss

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = max_steps is None
    rng = np.random.default_rng(seed)
    fl = flags(mode)
    steps = iters if max_steps is None else max_steps
    if microbatch < 1 or BS % microbatch or not 1 <= steps <= iters:
        raise ValueError("invalid microbatch or step limit")
    if resume and checkpoint_path is None:
        raise ValueError("resume requires a checkpoint path")
    if checkpoint_path is not None:
        if model_name == "m3ae" or max_steps is not None:
            raise ValueError("checkpointing supports full non-M3AE training only")
        if mode == "kd":
            raise ValueError("checkpointing external-teacher KD is unsupported")
        if checkpoint_every < 1:
            raise ValueError("checkpoint_every must be positive")
        checkpoint_path = os.fspath(checkpoint_path)
        if resume and not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)
        if not resume and os.path.exists(checkpoint_path):
            raise FileExistsError(checkpoint_path)
    accumulation = BS // microbatch
    if model_name == "m3ae" and (max_steps is not None or accumulation != 1):
        raise ValueError("M3AE pretraining requires the uncapped native batch")
    if accumulation != 1 and fl & {"rc", "fm"}:
        raise ValueError("masked auxiliary losses require the native batch")
    p_vol = None
    if "xd" in fl:  # category-balanced: each of GLI/MEN/MET drawn equally often
        cnt = df_train.category.map(df_train.category.value_counts())
        p_vol = (1 / cnt / (1 / cnt).sum()).to_numpy()
        print("train volumes", len(xs), df_train.category.value_counts().to_dict(), flush=True)
    region = "rg" in fl
    w_max = next((float(f[1:]) for f in fl if f[0] == "w" and f[1:].isdigit()), 1.0)
    if "cs" in fl:  # per-class subsampled voxel lists (ET/NCR are small, so keep more of them)
        fgs = [[np.argwhere(y == k)[::10] for k in (1, 2, 3)] for y in ys]
    else:
        fgs = [np.argwhere(y > 0)[::50] for y in ys]  # subsampled tumour voxels for patch centring
    if "sf2" in fl:
        fl = fl | {"sf"}
    mc = "mc" in fl
    inp = (lambda x, k: torch.cat([x, k[:, :, None, None, None].expand(-1, -1, *x.shape[2:])], 1)) if mc \
        else (lambda x, k: x)  # mc: append the 0/1 availability of each sequence as constant channels
    model = build_model(model_name, "ds" in fl, mc).cuda()
    main = lambda o: o[:, 0] if o.dim() == 6 else o  # main head of a deep-supervision output
    feats = []  # bottleneck outputs, filled by a hook during fine-tuning when "fd" is set
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    teacher = None
    if mode == "kd":  # teacher = unet3d baseline, sees all 4 modalities
        teacher = build_model(model_name).cuda().eval()
        teacher.load_state_dict(torch.load(f"/out/ckpt/{run_id(model_name, 'baseline')}.pt", map_location="cuda"))
        teacher.requires_grad_(False)

    def batch():
        xb, yb = sample_batch(xs, ys, fgs, rng, p_vol, batch_size=microbatch)
        xb, yb = torch.from_numpy(xb).cuda().float(), torch.from_numpy(yb).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1) < 0.5:
                xb, yb = xb.flip(a), yb.flip(a - 1)
        return xb * (1 + 0.1 * torch.randn(microbatch, 4, 1, 1, 1, device="cuda")), yb

    def drop(xb, p_full, pool=SUBSETS, q_hard=None):
        """Modality dropout: keep all with prob p_full, else a uniform random subset from `pool`.
        q_hard: probability that a dropped sample comes from the T1c-free part of `pool` (None = uniform)."""
        keep = torch.ones(microbatch, 4, device="cuda")
        for j in range(microbatch):
            if torch.rand(1) > p_full:
                sub = pool
                if q_hard is not None:
                    hard = torch.rand(1) < q_hard
                    sub = [s for s in pool if (1 not in s) == bool(hard)]
                keep[j] = 0
                keep[j, list(sub[int(torch.randint(0, len(sub), (1,)))])] = 1
        return xb * keep[:, :, None, None, None], keep

    def seg_loss(logits, yb, w):
        """Dice + (B)CE with per-sample, per-class weights w (B, 4); w=1 matches DiceCELoss(softmax).
        Region mode uses channels 1-3 as WT/TC/ET; their weights are w[:, 1:], so only w[:, 3] (ET) differs."""
        if region:
            z, w = logits[:, 1:], w[:, 1:]
            t = torch.stack([yb > 0, (yb == 1) | (yb == 3), yb == 3], 1).float()
            p = torch.sigmoid(z)
            ce = (F.binary_cross_entropy_with_logits(z, t, reduction="none").mean((2, 3, 4)) * w).sum(1) / w.sum(1)
        else:
            t = F.one_hot(yb, 4).movedim(-1, 1).float()
            p = logits.softmax(1)
            vw = w.gather(1, yb.flatten(1)).view_as(yb)
            ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1)
        dice = 1 - (2 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
        return (ce + (dice * w).sum(1) / w.sum(1)).mean()

    history, t0 = [], time.time()
    if model_name == "m3ae":  # stage 1: masked multimodal autoencoder (random modalities + 16^3 patches masked)
        for _ in range(max(1, iters // 4)):
            xb, _ = batch()
            patch = (torch.rand(BS, 1, *(CROP // 16,) * 3, device="cuda") > 0.5).float()
            xin, kp = drop(xb, 0)
            xin = xin * F.interpolate(patch, scale_factor=16, mode="nearest")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rec = main(model(inp(xin, kp)))[:, 4:].float()
            opt.zero_grad(set_to_none=True)
            F.mse_loss(rec, xb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            opt.step()

    sched = None
    if "sf" in fl:  # Schedule-Free: fresh optimizer for fine-tuning, no LR schedule
        import schedulefree

        opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=2 * LR1 if "sf2" in fl else LR1,
                                             warmup_steps=int(0.05 * iters),
                                             weight_decay=1e-4)
        opt.train()
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR1 if "lr1" in fl else LR, total_steps=iters)
    ema = None
    if "ema" in fl and "sf" not in fl:  # fresh copy: deepcopy fails on DynUNet's cached deep-supervision outputs
        ema = build_model(model_name, "ds" in fl, mc).cuda().requires_grad_(False)
        ema.load_state_dict(model.state_dict())
    self_teacher = ema if "te" in fl else model
    layers = lambda m: [m.bottleneck] + list(m.upsamples[:3]) if "fm" in fl else [m.bottleneck] if "fd" in fl else []
    hooks = [l.register_forward_hook(lambda m, i, o: feats.append(o.float()))
             for net in {model, self_teacher} for l in layers(net)]

    def batch_loss(it):
        x_full, yb = batch()
        q_hard = Q_HARD if mode == "curriculum_t1c" and it / iters >= CURRICULUM[-1][0] else None
        xb, keep = (x_full, None) if mode == "baseline" else drop(x_full, P_FULL, allowed(mode, it / iters), q_hard)
        feats.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(inp(xb, keep).contiguous())
        logits = main(out)[:, :4].float()
        if fl:
            w = torch.ones(microbatch, 4, device="cuda")
            w[keep[:, 1] == 0, 3] = 1 + (w_max - 1) * min(1.0, it / (0.5 * iters))
            if "n" in fl:
                w[:, 1] = w[:, 3]
            loss = seg_loss(logits, yb, w)
            if out.dim() == 6:  # deep supervision heads, already upsampled to full size by DynUNet
                loss = (loss + sum(0.5 ** h * seg_loss(out[:, h, :4].float(), yb, w)
                                   for h in range(1, out.shape[1]))) / sum(0.5 ** h for h in range(out.shape[1]))
        else:
            loss = loss_fn(logits, yb[:, None]) + 0.1 * getattr(model, "aux", 0)  # aux: ShaSpec losses
        off = keep[:, 1] == 0 if keep is not None else None  # T1c-dropped samples
        if "rc" in fl and off.any():
            rw = 1 + (RC_TUMOUR - 1) * (yb[off] > 0).float()
            loss = loss + AUX_W * (((main(out)[off, 5].float() - x_full[off, 1]) ** 2) * rw).sum() / rw.sum()
        if teacher is not None or model_name == "m3ae" or "kd" in fl:  # kd ports self-distillation to any model
            # KD (teacher on full input) or M3AE self-distillation (same model on full input, no grad);
            # per-voxel KL at T=2, weight T^2 (region mode: Bernoulli KL per region via soft-target BCE)
            net = teacher if teacher is not None else self_teacher
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_logit = main(net(inp(x_full, torch.ones(microbatch, 4, device="cuda")).contiguous()))[:, :4].float()
            if region:
                loss = loss + F.binary_cross_entropy_with_logits(logits[:, 1:] / 2, torch.sigmoid(t_logit[:, 1:] / 2)) * 4
            else:
                t_logp = torch.log_softmax(t_logit / 2, 1)
                s_logp = torch.log_softmax(logits / 2, 1)
                kl = (t_logp.exp() * (t_logp - s_logp)).sum(1)
                if "kd" in fl:
                    kl = kl * (1 + (w[:, 3] - 1)[:, None, None, None] * t_logit.softmax(1)[:, 3])
                if "mk" in fl:  # teacher torn between NCR and ET -> near the decision margin
                    tp = t_logit.softmax(1)
                    amb = 2 * torch.minimum(tp[:, 1], tp[:, 3])
                    kl = kl * (1 + MK_W * amb * off.float()[:, None, None, None])
                loss = loss + kl.mean() * 4
            if "fm" in fl:  # feats = [student levels..., teacher levels...]
                n = len(feats) // 2
                if off.any():
                    p_et = t_logit[off].softmax(1)[:, 3:4]
                    for s, t in zip(feats[:n], feats[n:]):
                        vw = 1 + (w[off, 3] - 1)[:, None, None, None, None] * F.interpolate(p_et, s.shape[2:], mode="area")
                        loss = loss + AUX_W / n * (((s[off] - t[off].detach()) ** 2).mean(1, keepdim=True) * vw).mean()
            elif feats:  # feats = [student bottleneck, teacher bottleneck]
                loss = loss + 0.1 * F.mse_loss(feats[0], feats[1].detach())
        return loss

    start_step = 0
    fit_elapsed_before = train_elapsed_before = 0.0
    checkpoint_config = {"model": model_name, "mode": mode, "iters": iters,
                         "seed": seed, "microbatch": microbatch, "steps": steps,
                         "identity": checkpoint_identity}
    if resume:
        state = torch.load(checkpoint_path, map_location="cuda", weights_only=True)
        if state.get("config") != checkpoint_config:
            raise ValueError("checkpoint configuration does not match this run")
        start_step = int(state["step"])
        if not 0 <= start_step <= steps:
            raise ValueError(f"invalid checkpoint step: {start_step}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if (sched is None) != (state["scheduler"] is None):
            raise ValueError("checkpoint scheduler does not match this run")
        if sched is not None:
            sched.load_state_dict(state["scheduler"])
        if (ema is None) != (state["ema"] is None):
            raise ValueError("checkpoint EMA model does not match this run")
        if ema is not None:
            ema.load_state_dict(state["ema"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        history = state["history"]
        fit_elapsed_before = float(state["fit_elapsed_sec"])
        train_elapsed_before = float(state["train_elapsed_sec"])

    segment_start = time.time()
    t_fit = segment_start

    def save_training_checkpoint(step):
        if checkpoint_path is None:
            return
        torch.cuda.synchronize()
        path = f"{checkpoint_path}.{os.getpid()}.tmp"
        state = {
            "config": checkpoint_config, "step": step,
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict() if sched is not None else None,
            "ema": ema.state_dict() if ema is not None else None,
            "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "history": history,
            "fit_elapsed_sec": fit_elapsed_before + time.time() - t_fit,
            "train_elapsed_sec": train_elapsed_before + time.time() - segment_start,
        }
        try:
            torch.save(state, path)
            os.replace(path, checkpoint_path)
        finally:
            if os.path.exists(path):
                os.unlink(path)

    if checkpoint_path is not None and not resume:
        save_training_checkpoint(0)
    for it in range(start_step, steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        mean_loss = 0
        for _ in range(accumulation):
            loss = batch_loss(it) / accumulation
            loss.backward()
            mean_loss = mean_loss + loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
        opt.step()
        if sched is not None:
            sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p, 1 - EMA)
        if (it + 1) % 200 == 0 or it + 1 == steps:
            history.append({"iter": it + 1, "loss": float(mean_loss)})
            print(run_id(model_name, mode, iters, seed), history[-1], flush=True)
        if on_step is not None:
            on_step(it + 1)
        if checkpoint_path is not None and ((it + 1) % checkpoint_every == 0 or it + 1 == steps):
            save_training_checkpoint(it + 1)
        if steps > 5 and it == 4:
            if max_steps is not None:
                torch.cuda.synchronize()
            t_fit = time.time()
    fit_elapsed = fit_elapsed_before + time.time() - t_fit
    train_sec = time.time() - t0 if checkpoint_path is None else (
        train_elapsed_before + time.time() - segment_start
    )
    sec_per_it = fit_elapsed / max(steps - 5 if steps > 5 else steps, 1)

    for h in hooks:
        h.remove()
    if "sf" in fl:
        opt.eval()  # swap in the Schedule-Free averaged weights for saving and evaluation
    if ema is not None:
        model = ema
    model.eval()
    return model, history, sec_per_it, train_sec


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=3600)
def reeval(run: str, n_test: int = 0, tta: bool = False, per_subset: bool = False):
    """Re-evaluate a saved checkpoint with the val-chosen ET offset (and optional flip TTA)
    -> /out/runs/<run>__reeval[_tta][_ps].json. Comma-separated runs are ensembled by averaging their logits.
    per_subset: one val-chosen ET offset per T1c-free subset instead of one for all.
    Run: MODAL_PROFILE=arasayang modal run pipeline3d.py::reeval --run m3ae__adaptive"""
    import torch

    models = []
    for r in run.split(","):
        model_name, mode = r.split("__")[:2]
        models.append(build_model(model_name, "ds" in flags(mode), "mc" in flags(mode)).cuda().eval())
        models[-1].load_state_dict(torch.load(f"/out/ckpt/{r}.pt", map_location="cuda"))
    t0 = time.time()
    results, results_cal, cal = evaluate(lambda t: sum(m(t) for m in models) / len(models), n_test,
                                         "rg" in flags(mode), tta, per_subset, "mc" in flags(mode))
    out = {"run": run, "n_test": n_test, "tta": tta, "per_subset": per_subset, "eval_sec": time.time() - t0,
           "cal": cal, "results": results, "results_cal": results_cal}
    suffix = ("_tta" if tta else "") + ("_ps" if per_subset else "") + (f"_n{n_test}" if n_test else "")
    with open(f"/out/runs/{run.replace(',', '+')}__reeval{suffix}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    s2 = [r for r in results if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
    s2c = [r for r in results_cal if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
    print(run, cal, "\nS2", s2, "\nS2 cal", s2c, flush=True)


@app.function(image=image, volumes={"/out": vol}, timeout=24 * 3600)
def orchestrate(iters: int, n_test: int, runs: str = "", seed: int = 0):
    """Whole experiment server-side: prep cache, stage 1 runs in parallel, then kd (needs the baseline ckpt).
    runs = "m3ae:adaptive,m3ae:curriculum" trains only those (default: all of RUNS)."""
    import pandas as pd

    if seed and not runs:
        raise ValueError("pass explicit runs when using a nonzero seed")
    todo_runs = [tuple(r.split(":")) for r in runs.split(",")] if runs else RUNS
    assert set(todo_runs) <= ALLOWED_RUNS, f"unknown run in {runs}"
    vol.reload()
    xd = any("xd" in flags(md) for _, md in todo_runs)
    prefixes = pd.read_csv(XD_CSV if xd else "/data/dataset.csv").prefix  # dataset_xd.csv is a superset
    todo = [p for p in prefixes if not os.path.exists(f"/out/prep/{p}.npz")]
    print("prep", len(todo), "volumes", flush=True)
    if todo:  # .map([]) never returns
        bad = [p for p, r in zip(todo, prep.map(todo, return_exceptions=True)) if isinstance(r, Exception)]
        print("prep failed", bad, flush=True)
        vol.reload()

    for stage in ([r for r in todo_runs if r[1] != "kd"], [r for r in todo_runs if r[1] == "kd"]):
        jobs = []
        for m, md in stage:  # skip runs already on the volume with the same settings
            f = f"/out/runs/{run_id(m, md, iters, seed)}.json"
            r = json.load(open(f)) if os.path.exists(f) else {}
            if (r.get("iters"), r.get("n_test")) != (iters, n_test):
                jobs.append((m, md, iters, n_test, seed))
        print("training", jobs, flush=True)
        if not jobs:  # .starmap([]) never returns, like .map([])
            continue
        fn = train_eval.with_options(memory=XD_MEM) if xd else train_eval  # ponytail: launch xd runs on their own
        for r in fn.starmap(jobs, return_exceptions=True):  # one failed run must not kill the rest
            print(r, flush=True)
        vol.reload()

    summary_runs = list(dict.fromkeys([*RUNS, *todo_runs])) if seed == 0 else todo_runs
    runs = []
    for m, md in summary_runs:
        run_iters = iters if (m, md) in todo_runs else 8000
        path = f"/out/runs/{run_id(m, md, run_iters, seed)}.json"
        if os.path.exists(path):
            runs.append(json.load(open(path)))
    summary = {"modalities": MODS, "subsets": ["+".join(MODS[i] for i in s) for s in SUBSETS], "runs": runs}
    os.makedirs("/out/web", exist_ok=True)
    summary_path = "/out/web/results3d.json" if seed == 0 else f"/out/web/results3d_seed{seed}.json"
    with open(summary_path, "w") as f:
        f.write(json.dumps(summary).replace("NaN", "null"))  # ponytail: no string field contains "NaN"
    vol.commit()
    return [{k: r.get(k, 0) if k == "seed" else r[k]
             for k in ("model", "mode", "seed", "iters", "n_test", "sec_per_it", "train_sec", "eval_sec")}
            | {"full": r["results"][0]["dice"]} for r in runs]


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, volumes={"/out": vol}, timeout=1800)
def examples(prefixes: str, runs: str = "unet3d__baseline,unet3d__adaptive,m3ae__adaptive",
             subsets: str = "t1n+t1c+t2w+t2f,t1n+t1c+t2w,t1n+t2w+t2f,t1n+t1c,t1n+t2f,t1n"):
    """Web viewer samples -> /out/web/examples3d.json. Per patient: the axial slice with the largest tumour
    area, 4 modalities (uint8, 1-99th pct of brain), GT labels and predicted labels per run x subset.
    Run: modal run pipeline3d.py::examples --prefixes BraTS-GLI-00542-000,BraTS-MEN-00231-000"""
    import base64

    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    def enc(a):
        a = np.ascontiguousarray(np.rot90(a), dtype=np.uint8)
        return {"shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode()}

    data = {p: np.load(f"/out/prep/{p}.npz") for p in prefixes.split(",")}
    out = {}
    for p, d in data.items():
        y, x = d["y"], d["x"].astype(np.float32)
        z = int((y > 0).sum((0, 1)).argmax())
        mods = {}
        for i, m in enumerate(MODS):
            s = x[i, :, :, z]
            brain = s != 0
            lo, hi = np.percentile(s[brain], [1, 99]) if brain.any() else (0.0, 1.0)
            mods[m] = enc(np.clip((s - lo) / (hi - lo + 1e-6), 0, 1) * 255 * brain)
        out[p] = {"z": z, "mods": mods, "gt": enc(y[:, :, z]), "pred": {}}
    for r in runs.split(","):
        model = build_model(r.split("__")[0], "ds" in flags(r.split("__")[1])).cuda().eval()
        model.load_state_dict(torch.load(f"/out/ckpt/{r}.pt", map_location="cuda"))
        for p, d in data.items():
            xt = torch.from_numpy(d["x"]).cuda().float()[None]
            for s in subsets.split(","):
                keep = torch.zeros(1, 4, 1, 1, 1, device="cuda")
                keep[:, [MODS.index(m) for m in s.split("+")]] = 1
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = sliding_window_inference(xt * keep, (CROP,) * 3, 4, lambda t: model(t)[:, :4],
                                                     overlap=0.25, mode="gaussian")
                out[p]["pred"][f"{r}|{s}"] = enc(logit.argmax(1)[0, :, :, out[p]["z"]].cpu().numpy())
        print(r, "done", flush=True)
    os.makedirs("/out/web", exist_ok=True)
    with open("/out/web/examples3d.json", "w") as f:
        json.dump(out, f)
    vol.commit()


@app.local_entrypoint()
def main(iters: int = 8000, n_test: int = 0, runs: str = "", spawn: bool = False, seed: int = 0):
    if seed and not runs:
        raise ValueError("pass --runs when using a nonzero --seed")
    assert run_id("rfnet3d", "x_sf", seed=0) != run_id("rfnet3d", "x_sf", seed=1)
    if spawn:  # with --detach: the client exits right away, so closing the laptop cannot cancel the runs
        print("spawned", orchestrate.spawn(iters, n_test, runs, seed).object_id)
        return
    runs = orchestrate.remote(iters, n_test, runs, seed)
    total = 0.0
    for r in runs:
        # projected cost of a full run (8k iters, 61 test volumes) from the measured speed
        proj_h = (r["sec_per_it"] * 8000 * (1.25 if r["model"] == "m3ae" else 1)
                  + r["eval_sec"] * 61 / (r["n_test"] or 61)) / 3600
        total += proj_h * PRICE_H
        full = " ".join(f"{k}={v:.3f}" for k, v in r["full"].items())
        print(f"{r['model']:11s} {r['mode']:9s} seed={r['seed']} {r['sec_per_it']:.3f}s/it  "
              f"eval {r['eval_sec']:.0f}s  "
              f"proj 8k-run {proj_h:.2f}h  full: {full}")
    print(f"projected cost of full 8k-iter experiment: ${total:.2f}")
