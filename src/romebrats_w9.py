"""Week 9 Tahap 2 & 3: RoME-BraTS unified model + True Successive Halving (2k -> 4k -> 8k).

Architecture (`RoMEBraTSNet`):
  - Branch 1 (Primary): 4-Encoder RFM (RFNet-style) + Selective-Kernel 5^3/7^3 MedNeXt bottleneck + Modality-Mask FiLM
  - Branch 2 (Shared):  Uni-Encoder (4ch MRI + 4ch avail mask) + Modality-Mask FiLM
  - Dual Router:
      * G-Router: 4-bit modality mask MLP -> per-class global branch prior (4 x 2)
      * S-Router: Class-Aware Voxel Router (4 x 2) using branch logits, entropies, features, avail mask, and log_var_T1c
  - Training: Schedule-Free AdamW (horizon-free -> exact 0->2k->4k->8k Halving resume),
              25% ET-centered + 35% WT-centered + 40% random crops, Focal Tversky (alpha=0.3, beta=0.7, gamma=1.33),
              protected wNCR (_n), Deep Supervision, Super-Teacher Logit + ET/NCR Class Prototype KD,
              and Tumor-Weighted Heteroscedastic Pseudo-T1c on S2.

Usage:
  MODAL_PROFILE=yaraxoaraal modal run src/romebrats_w9.py --smoke
  MODAL_PROFILE=yaraxoaraal modal run --detach src/romebrats_w9.py --halving
  MODAL_PROFILE=yaraxoaraal modal run --detach src/romebrats_w9.py --winner A3 --seeds 1,2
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
S2_SUBSET = (0, 2, 3)  # t1n + t2w + t2f (Missing-T1c primary scenario)
FULL_SUBSET = (0, 1, 2, 3)
CROP, BS, P_FULL = 96, 2, 0.3
BIAS_GRID = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
GPU = "A100-40GB"
KP_CSV = "/data/dataset.csv"
TEACHER_CKPT = "/out/ckpt/teacher_4seq_xd.pt"
PSEUDO_CKPT = "/out/ckpt/pseudo_t1c_xd.pt"

CFG_SPECS = {
    "A1": {"use_super_teacher": False, "use_pseudo": False, "pure_rfm": False, "use_tversky": True, "et_crop_p": 0.25, "pseudo_drop_p": 0.0},
    "A2": {"use_super_teacher": True, "use_pseudo": False, "pure_rfm": False, "use_tversky": True, "et_crop_p": 0.25, "pseudo_drop_p": 0.0},
    "A3": {"use_super_teacher": True, "use_pseudo": True, "pure_rfm": False, "use_tversky": True, "et_crop_p": 0.25, "pseudo_drop_p": 0.0},
    # V2 fixes the 2 exact Seed-0 failure modes:
    # (1) pure_rfm=True: Branch 1 (RFM+SK) NEVER sees synthetic T1c (immune to pseudo-T1c hallucinations/misses),
    #     while Branch 2 (Uni-Encoder) receives mu_t1c (50% dropout on S2) & S-Router fuses using log_var_t1c.
    # (2) use_tversky=False & et_crop_p=0.0: removes stacked ET over-prediction (1.41x-1.85x vol) while keeping wNCR+wET=2.
    "V2": {"use_super_teacher": True, "use_pseudo": True, "pure_rfm": True, "use_tversky": False, "et_crop_p": 0.0, "pseudo_drop_p": 0.5},
}

app = modal.App("brats3d-w9-romebrats")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "monai==1.4.0", "nibabel", "numpy<2.2", "pandas", "schedulefree")
    .add_local_file("brain_segmentation/dataset.csv", KP_CSV)
)


def run_id(cfg, iters=8000, seed=0):
    suffix = (f"__{iters}it" if iters != 8000 else "") + (f"__seed{seed}" if seed else "")
    return f"romebrats__{cfg}{suffix}"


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


def build_pseudo_t1c(filters=(24, 48, 96, 192, 256)):
    from monai.networks.nets import DynUNet

    return DynUNet(
        spatial_dims=3, in_channels=3, out_channels=2,
        kernel_size=[3] * 5, strides=[1, 2, 2, 2, 2], upsample_kernel_size=[2] * 4,
        filters=list(filters), norm_name="instance", res_block=True, deep_supervision=False,
    )


def build_super_teacher(ds=True):
    from monai.networks.nets import DynUNet

    return DynUNet(
        spatial_dims=3, in_channels=4, out_channels=4,
        kernel_size=[3] * 5, strides=[1, 2, 2, 2, 2], upsample_kernel_size=[2] * 4,
        filters=[32, 64, 128, 256, 320], norm_name="instance", res_block=True,
        deep_supervision=ds, deep_supr_num=2,
    )


def build_romebrats(ds=True):
    """Unified Dual-Backbone (RFM+SK + Uni-Encoder) + Dual-Router (G-Router + Class-Aware Voxel S-Router)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def conv_block(i, o):
        return nn.Sequential(
            nn.Conv3d(i, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01, True),
            nn.Conv3d(o, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01, True),
        )

    class ResBlock3d(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.conv = conv_block(i, o)
            self.skip = nn.Conv3d(i, o, 1) if i != o else nn.Identity()

        def forward(self, x):
            return self.conv(x) + self.skip(x)

    class FiLM3d(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(True), nn.Linear(32, 2 * c))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, x, avail):
            gb = self.mlp(avail).view(x.shape[0], 2, x.shape[1], 1, 1, 1)
            return x * (1.0 + gb[:, 0]) + gb[:, 1]

    class MedNeXtBlock(nn.Module):
        def __init__(self, c, exp=2, k=5):
            super().__init__()
            self.dw = nn.Conv3d(c, c, k, padding=k // 2, groups=c)
            self.norm = nn.GroupNorm(min(8, c), c)
            self.pw1 = nn.Conv3d(c, c * exp, 1)
            self.pw2 = nn.Conv3d(c * exp, c, 1)

        def forward(self, x):
            return x + self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))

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

    class RegionFusion(nn.Module):
        def __init__(self, c, K=4):
            super().__init__()
            self.region = nn.Conv3d(4 * c, K, 1)
            self.att = nn.ModuleList(nn.Linear(c, 1) for _ in range(K))
            self.out = nn.Conv3d(K * c, c, 1)

        def forward(self, S, active_mask):
            P = torch.softmax(self.region(S.flatten(1, 2)), 1)
            fused = []
            for k, att in enumerate(self.att):
                Fk = S * P[:, None, k:k + 1]
                a = att(Fk.mean((3, 4, 5))).squeeze(-1).masked_fill(~active_mask, -1e4)
                fused.append((Fk * torch.softmax(a, 1)[:, :, None, None, None, None]).sum(1))
            return self.out(torch.cat(fused, 1))

    class RoMEBraTSNet(nn.Module):
        def __init__(self, ch_rfm=(16, 32, 64, 128, 256), ch_uni=(24, 48, 96, 192, 256), classes=4):
            super().__init__()
            L = len(ch_rfm)
            self.L = L
            self.classes = classes

            # --- Branch 1: Primary 4-Encoder RFM + Large-Kernel SK Bottleneck ---
            self.rfm_enc = nn.ModuleList(
                nn.ModuleList(conv_block(i, o) for i, o in zip((1,) + ch_rfm[:-1], ch_rfm))
                for _ in range(4)
            )
            self.rfm_fuse = nn.ModuleList(RegionFusion(c) for c in ch_rfm)
            self.rfm_sk = SKBottleneck(ch_rfm[-1])
            self.rfm_film = FiLM3d(ch_rfm[-1])
            self.rfm_up = nn.ModuleList(nn.ConvTranspose3d(ch_rfm[i + 1], ch_rfm[i], 2, stride=2) for i in range(L - 1))
            self.rfm_dec = nn.ModuleList(conv_block(2 * ch_rfm[i], ch_rfm[i]) for i in range(L - 1))
            self.rfm_head = nn.Conv3d(ch_rfm[0], classes, 1)
            self.rfm_ds = nn.ModuleList(nn.Conv3d(ch_rfm[i], classes, 1) for i in (1, 2)) if ds else None

            # --- Branch 2: Shared Uni-Encoder (MRI + 4ch avail mask) + FiLM ---
            self.uni_enc = nn.ModuleList(
                ResBlock3d(8 if idx == 0 else ch_uni[idx - 1], ch_uni[idx]) for idx in range(L)
            )
            self.uni_film = FiLM3d(ch_uni[-1])
            self.uni_up = nn.ModuleList(nn.ConvTranspose3d(ch_uni[i + 1], ch_uni[i], 2, stride=2) for i in range(L - 1))
            self.uni_dec = nn.ModuleList(ResBlock3d(2 * ch_uni[i], ch_uni[i]) for i in range(L - 1))
            self.uni_head = nn.Conv3d(ch_uni[0], classes, 1)
            self.uni_ds = nn.ModuleList(nn.Conv3d(ch_uni[i], classes, 1) for i in (1, 2)) if ds else None

            # --- Dual Router: G-Router (4-bit mask -> 4x2 prior) + Class-Aware Voxel S-Router (4x2) ---
            self.g_router = nn.Sequential(nn.Linear(4, 32), nn.SiLU(True), nn.Linear(32, classes * 2))
            nn.init.zeros_(self.g_router[-1].weight)
            with torch.no_grad():
                # Mild initial prior toward RFM branch (matching Week 8 G-Router 0.56 finding)
                bias = torch.tensor([0.2, 0.0] * classes, dtype=torch.float32)
                self.g_router[-1].bias.copy_(bias)

            s_in = 4 + 4 + 1 + 1 + ch_rfm[0] + ch_uni[0] + 4 + 1  # 55 channels
            self.s_router = nn.Sequential(
                nn.Conv3d(s_in, 32, 3, padding=1),
                nn.InstanceNorm3d(32, affine=True),
                nn.SiLU(True),
                nn.Conv3d(32, classes * 2, 1),
            )
            nn.init.zeros_(self.s_router[-1].weight)
            nn.init.zeros_(self.s_router[-1].bias)

            # Learned confidence scale for synthetic T1c channel in RFM encoder
            self.synth_logit = nn.Parameter(torch.tensor(0.0))

            # Projection heads for Super-Teacher ET/NCR Prototype KD (teacher bot=320, dec0=32)
            self.proj_bot = nn.Conv3d(ch_rfm[-1] + ch_uni[-1], 320, 1)
            self.proj_dec = nn.Conv3d(ch_rfm[0] + ch_uni[0], 32, 1)

        def forward(self, x, avail=None, pseudo_lv=None, return_aux=False, pure_rfm=False):
            B, _, D, H, W = x.shape
            if avail is None:
                avail = (x.flatten(2).abs().amax(-1) > 0).float()
            # Which input slots carry nonzero signal (real modalities + synthetic T1c if filled)
            active = x.flatten(2).abs().amax(-1) > 0
            rfm_active = (avail > 0.5) if pure_rfm else active
            a6 = rfm_active[:, :, None, None, None, None].float()

            # Synthetic discount for T1c when T1c is synthetic (active[:,1]==True & avail[:,1]==0)
            is_synth_t1c = (not pure_rfm) and (active[:, 1] & (avail[:, 1] < 0.5))
            synth_scale = torch.sigmoid(self.synth_logit)

            # --- Branch 1: RFM (pure real MRI when pure_rfm=True) ---
            x_rfm = x * avail[:, :, None, None, None] if pure_rfm else x
            h_list = [x_rfm[:, m:m + 1] for m in range(4)]
            rfm_skips = []
            for lvl in range(self.L):
                if lvl:
                    h_list = [F.max_pool3d(t, 2) for t in h_list]
                h_list = [self.rfm_enc[m][lvl](h_list[m]) for m in range(4)]
                S = torch.stack(h_list, 1) * a6
                if isinstance(is_synth_t1c, torch.Tensor) and is_synth_t1c.any():
                    scale_vec = torch.ones(B, 4, 1, 1, 1, 1, device=x.device, dtype=S.dtype)
                    scale_vec[is_synth_t1c, 1] = synth_scale.to(S.dtype)
                    S = S * scale_vec
                rfm_skips.append(self.rfm_fuse[lvl](S, rfm_active))

            y_rfm = self.rfm_film(self.rfm_sk(rfm_skips[-1], avail), avail)
            bot_rfm = y_rfm
            deep_rfm = {}
            for i in reversed(range(self.L - 1)):
                y_rfm = self.rfm_dec[i](torch.cat([self.rfm_up[i](y_rfm), rfm_skips[i]], 1))
                deep_rfm[i] = y_rfm
            logits_rfm = self.rfm_head(y_rfm)

            # --- Branch 2: Uni-Encoder ---
            avail_map = avail[:, :, None, None, None].expand(-1, -1, D, H, W)
            u = torch.cat([x, avail_map], 1)
            uni_skips = []
            for lvl in range(self.L):
                if lvl:
                    u = F.max_pool3d(u, 2)
                u = self.uni_enc[lvl](u)
                uni_skips.append(u)
            y_uni = self.uni_film(uni_skips[-1], avail)
            bot_uni = y_uni
            deep_uni = {}
            for i in reversed(range(self.L - 1)):
                y_uni = self.uni_dec[i](torch.cat([self.uni_up[i](y_uni), uni_skips[i]], 1))
                deep_uni[i] = y_uni
            logits_uni = self.uni_head(y_uni)

            # --- Dual Router (G-Router + Class-Aware Voxel S-Router 4 x 2) ---
            p_rfm = torch.softmax(logits_rfm.float(), dim=1)
            p_uni = torch.softmax(logits_uni.float(), dim=1)
            ent_rfm = -(p_rfm * p_rfm.clamp(min=1e-6).log()).sum(1, keepdim=True).to(x.dtype)
            ent_uni = -(p_uni * p_uni.clamp(min=1e-6).log()).sum(1, keepdim=True).to(x.dtype)
            if pseudo_lv is None:
                # 0 when T1c present, +4 (high uncertainty) when T1c absent without synthesizer
                lv_val = (1.0 - avail[:, 1:2]) * 4.0
                pseudo_lv = lv_val[:, :, None, None, None].expand(-1, 1, D, H, W).to(x.dtype)

            g_prior = self.g_router(avail).view(B, self.classes, 2, 1, 1, 1)
            s_inp = torch.cat([logits_rfm, logits_uni, ent_rfm, ent_uni, y_rfm, y_uni, avail_map, pseudo_lv], dim=1)
            s_delta = self.s_router(s_inp).view(B, self.classes, 2, D, H, W)
            gate = torch.softmax((g_prior + s_delta).float(), dim=2)  # (B, 4, 2, D, H, W)

            logits_fused = gate[:, :, 0] * logits_rfm.float() + gate[:, :, 1] * logits_uni.float()
            if not return_aux:
                return logits_fused

            ds_rfm = [F.interpolate(hd(deep_rfm[i]), size=(D, H, W), mode="trilinear", align_corners=False)
                      for hd, i in zip(self.rfm_ds, (1, 2))] if (self.rfm_ds is not None and self.training) else []
            ds_uni = [F.interpolate(hd(deep_uni[i]), size=(D, H, W), mode="trilinear", align_corners=False)
                      for hd, i in zip(self.uni_ds, (1, 2))] if (self.uni_ds is not None and self.training) else []
            bot_proj = self.proj_bot(torch.cat([bot_rfm, bot_uni], 1))
            dec_proj = self.proj_dec(torch.cat([y_rfm, y_uni], 1))
            return {
                "logits": logits_fused,
                "logits_rfm": logits_rfm.float(),
                "logits_uni": logits_uni.float(),
                "ds_rfm": ds_rfm,
                "ds_uni": ds_uni,
                "gate": gate,
                "bot_proj": bot_proj.float(),
                "dec_proj": dec_proj.float(),
            }

    return RoMEBraTSNet()


def region_dice(pred, gt):
    import numpy as np

    regions = {"NCR": [1], "ED": [2], "ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}
    out = {}
    for k, labels in regions.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        out[k] = float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum()))
    p, g = pred == 3, gt == 3
    tp, ps, gs = (p & g).sum(), p.sum(), g.sum()
    out["ET_rec"] = float(tp / gs) if gs else float("nan")
    out["ET_prec"] = float(tp / ps) if gs and ps else float("nan")
    out["ET_vol_pred"], out["ET_vol_gt"] = float(ps), float(gs)
    return out


def decode(logit, b=0.0):
    lg = logit.clone()
    lg[3] += b
    return lg.argmax(0)


def apply_pseudo_t1c(x_in, avail, pseudo_model):
    """Fill T1c channel with mu_t1c ONLY when T1c is missing AND (T1n, T2w, T2f) are all present (S2)."""
    import torch

    B, _, D, H, W = x_in.shape
    lv_out = ((1.0 - avail[:, 1:2]) * 4.0)[:, :, None, None, None].expand(-1, 1, D, H, W).clone()
    if pseudo_model is None:
        return x_in, lv_out
    # In-distribution S2 check: T1c missing AND T1n, T2w, T2f all present
    s2_mask = (avail[:, 1] < 0.5) & (avail[:, 0] > 0.5) & (avail[:, 2] > 0.5) & (avail[:, 3] > 0.5)
    if not s2_mask.any():
        return x_in, lv_out
    x_out = x_in.clone()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = pseudo_model(x_in[s2_mask][:, [0, 2, 3]])
    brain = (x_in[s2_mask].abs().amax(1, keepdim=True) > 0).float()
    mu = pred[:, 0:1].float() * brain
    lv = pred[:, 1:2].float().clamp(-4.0, 4.0)
    x_out[s2_mask, 1:2] = mu.to(x_out.dtype)
    lv_out[s2_mask] = lv.to(lv_out.dtype)
    return x_out, lv_out


def focal_tversky_et(logits, yb, alpha=0.3, beta=0.7, gamma=1.33):
    """ET-focused Focal Tversky loss (beta=0.7 penalizes FN more -> boosts tiny MET lesions)."""
    import torch

    p_et = torch.softmax(logits, dim=1)[:, 3]
    g_et = (yb == 3).float()
    tp = (p_et * g_et).sum((1, 2, 3))
    fp = (p_et * (1.0 - g_et)).sum((1, 2, 3))
    fn = ((1.0 - p_et) * g_et).sum((1, 2, 3))
    tversky = (tp + 1.0) / (tp + alpha * fp + beta * fn + 1.0)
    return ((1.0 - tversky).clamp(min=1e-6) ** gamma)


def prototype_kd_loss(s_feat, t_feat, yb, classes=(1, 3)):
    """Cosine alignment between student and frozen teacher NCR/ET class prototypes."""
    import torch
    import torch.nn.functional as F

    if s_feat.shape[2:] != yb.shape[1:]:
        y_rs = F.interpolate(yb[:, None].float(), size=s_feat.shape[2:], mode="nearest")[:, 0].long()
    else:
        y_rs = yb
    losses = []
    for c in classes:
        mask = (y_rs == c)
        for b in range(s_feat.shape[0]):
            if mask[b].sum() < 4:
                continue
            ps = s_feat[b, :, mask[b]].mean(-1)
            pt = t_feat[b, :, mask[b]].mean(-1).detach()
            losses.append(1.0 - F.cosine_similarity(ps[None], pt[None]).squeeze(0))
    if not losses:
        return s_feat.sum() * 0.0
    return torch.stack(losses).mean()


def eval_val_fast(model, pseudo_model, n_val=0, pure_rfm=False):
    """Fast val-only evaluation (Full 4-seq + S2) for Successive Halving rungs."""
    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    xv, yv, df_v = load_kp_split("val", n=n_val)

    def infer_subset(x, s):
        keep = torch.zeros(1, 4, device="cuda")
        keep[:, list(s)] = 1.0
        xt = torch.from_numpy(x).cuda().float()[None] * keep[:, :, None, None, None]

        def pred_fn(patch):
            av = keep.expand(len(patch), -1)
            pin, lv = apply_pseudo_t1c(patch, av, pseudo_model)
            return model(pin, avail=av, pseudo_lv=lv, return_aux=False, pure_rfm=pure_rfm)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = sliding_window_inference(xt, (CROP,) * 3, 4, pred_fn, overlap=0.25, mode="gaussian").float()
        return lg[0]

    s2_raw, full_raw = [], []
    s2_cal_grid = {b: [] for b in BIAS_GRID}
    for x, y in zip(xv, yv):
        lg_full = infer_subset(x, FULL_SUBSET)
        full_raw.append(region_dice(decode(lg_full, 0.0).cpu().numpy(), y))
        lg_s2 = infer_subset(x, S2_SUBSET)
        s2_raw.append(region_dice(decode(lg_s2, 0.0).cpu().numpy(), y))
        for b in BIAS_GRID:
            sc = region_dice(decode(lg_s2, b).cpu().numpy(), y)
            s2_cal_grid[b].append(0.70 * np.nan_to_num(sc["ET"]) + 0.15 * np.nan_to_num(sc["NCR"]) + 0.15 * np.nan_to_num(sc["TC"]))

    def agg(rows):
        return {k: float(np.nanmean([r[k] for r in rows])) for k in ("NCR", "ED", "ET", "TC", "WT")}

    s2_d, full_d = agg(s2_raw), agg(full_raw)
    val_obj_raw = 0.70 * s2_d["ET"] + 0.15 * s2_d["NCR"] + 0.15 * s2_d["TC"]
    grid_means = {str(b): float(np.mean(v)) for b, v in s2_cal_grid.items()}
    best_b = max(BIAS_GRID, key=lambda b: (grid_means[str(b)], -abs(b)))
    return {
        "val_obj_raw": float(val_obj_raw),
        "val_obj_cal": float(grid_means[str(best_b)]),
        "best_b": float(best_b),
        "val_s2": s2_d,
        "val_full": full_d,
    }


def eval_full_15(model, pseudo_model, n_test=0, pure_rfm=False):
    """Full 15-subset test evaluation + val-fitted ET logit calibration (val_obj = 0.70*ET+0.15*NCR+0.15*TC) + gate stats."""
    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    def infer_subset(x, s, want_gate=False):
        keep = torch.zeros(1, 4, device="cuda")
        keep[:, list(s)] = 1.0
        xt = torch.from_numpy(x).cuda().float()[None] * keep[:, :, None, None, None]

        if not want_gate:
            def pred_fn(patch):
                av = keep.expand(len(patch), -1)
                pin, lv = apply_pseudo_t1c(patch, av, pseudo_model)
                return model(pin, avail=av, pseudo_lv=lv, return_aux=False, pure_rfm=pure_rfm)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = sliding_window_inference(xt, (CROP,) * 3, 4, pred_fn, overlap=0.25, mode="gaussian").float()
            return lg[0], None

        # Return both logits (4ch) and RFM gate per class (4ch) concatenated -> 8ch
        def pred_gate_fn(patch):
            av = keep.expand(len(patch), -1)
            pin, lv = apply_pseudo_t1c(patch, av, pseudo_model)
            aux = model(pin, avail=av, pseudo_lv=lv, return_aux=True, pure_rfm=pure_rfm)
            return torch.cat([aux["logits"], aux["gate"][:, :, 0]], dim=1)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            both = sliding_window_inference(xt, (CROP,) * 3, 4, pred_gate_fn, overlap=0.25, mode="gaussian").float()
        return both[0, :4], both[0, 4:]

    # Fit b_star strictly on KP val S2 using balanced val_obj (0.70*ET + 0.15*NCR + 0.15*TC)
    xv, yv, _ = load_kp_split("val", n=n_test)
    val_grid = {b: [] for b in BIAS_GRID}
    val_et_grid = {b: [] for b in BIAS_GRID}
    for x, y in zip(xv, yv):
        lg, _ = infer_subset(x, S2_SUBSET, want_gate=False)
        for b in BIAS_GRID:
            sc = region_dice(decode(lg, b).cpu().numpy(), y)
            val_et_grid[b].append(sc["ET"])
            val_grid[b].append(
                0.70 * (0.0 if np.isnan(sc["ET"]) else sc["ET"])
                + 0.15 * (0.0 if np.isnan(sc["NCR"]) else sc["NCR"])
                + 0.15 * (0.0 if np.isnan(sc["TC"]) else sc["TC"])
            )
    val_obj_scores = {str(b): float(np.nanmean(c)) for b, c in val_grid.items()}
    val_et_scores = {str(b): float(np.nanmean(c)) for b, c in val_et_grid.items()}
    b_star = max(BIAS_GRID, key=lambda b: (val_obj_scores[str(b)], -abs(b)))
    del xv, yv

    # Full 15-subset test evaluation
    xs, ys, df = load_kp_split("test", n=n_test)
    results, results_cal = [], []
    gate_stats_s2 = []
    for s in SUBSETS:
        cases, cases_cal = [], []
        want_g = (s == S2_SUBSET)
        for x, y, prefix, cat in zip(xs, ys, df.prefix, df.category):
            lg, g_rfm = infer_subset(x, s, want_gate=want_g)
            c_raw = region_dice(decode(lg, 0.0).cpu().numpy(), y)
            cases.append(c_raw)
            cases_cal.append(c_raw if (1 in s or b_star == 0.0) else region_dice(decode(lg, b_star).cpu().numpy(), y))
            if want_g and g_rfm is not None:
                gn = g_rfm.cpu().numpy()  # (4, D, H, W) RFM branch weight per class
                row = {"prefix": prefix, "category": cat}
                for cname, clab in (("NCR", 1), ("ED", 2), ("ET", 3)):
                    m = (y == clab)
                    row[f"rfm_w_on_{cname}_gt"] = float(gn[clab][m].mean()) if m.any() else float("nan")
                gate_stats_s2.append(row)
        for out, cs in ((results, cases), (results_cal, cases_cal)):
            keys = list(cs[0])
            out.append({
                "subset": "+".join(MODS[i] for i in s),
                "n_mods": len(s),
                "dice": {k: float(np.nanmean([c[k] for c in cs])) for k in keys},
                "per_category": {
                    cat: {k: float(np.nanmean([c[k] for c, cc in zip(cs, df.category) if cc == cat])) for k in keys}
                    for cat in sorted(df.category.unique())
                },
                "per_case": [{"prefix": p, **c} for p, c in zip(df.prefix, cs)],
            })
    for out in (results, results_cal):
        full = out[0]["dice"]
        for r in out:
            r["rel_drop"] = {k: (full[k] - r["dice"][k]) / full[k] * 100 if full[k] else float("nan") for k in full}
    cal = {"val_obj_s2": val_obj_scores, "val_et_s2": val_et_scores, "b_star": float(b_star)}
    return results, results_cal, cal, gate_stats_s2


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=5 * 3600)
def train_step_range(
    cfg: str,
    target_step: int,
    total_iters: int = 8000,
    seed: int = 0,
    resume_step: int = 0,
    full_eval: bool = False,
    n_eval: int = 0,
):
    """Train cfg from resume_step -> target_step (fixed Schedule-Free horizon = total_iters)."""
    import numpy as np
    import schedulefree
    import torch
    import torch.nn.functional as F

    assert cfg in CFG_SPECS, f"Unknown cfg: {cfg}"
    spec = CFG_SPECS[cfg]
    vol.reload()

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, df_tr = load_kp_split("train")
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]
    et_list = [np.argwhere(y == 3)[::10] for y in ys]

    model = build_romebrats(ds=True).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    opt = schedulefree.AdamWScheduleFree(
        model.parameters(),
        lr=1e-3,
        warmup_steps=max(1, int(0.05 * total_iters)),
        weight_decay=1e-4,
    )
    opt.train()

    # Load frozen Super-Teacher (A2, A3) with feature hooks
    teacher = None
    t_feats = {}
    t_hooks = []
    if spec["use_super_teacher"]:
        teacher = build_super_teacher(ds=True).cuda().eval()
        if os.path.exists(TEACHER_CKPT):
            teacher.load_state_dict(torch.load(TEACHER_CKPT, map_location="cuda", weights_only=True))
        elif n_eval > 0:
            print("[SMOKE] Using random-init Super-Teacher (real ckpt not synced yet)", flush=True)
        else:
            raise FileNotFoundError(f"Missing {TEACHER_CKPT}; sync from arasayang first!")
        teacher.requires_grad_(False)
        t_hooks.append(teacher.bottleneck.register_forward_hook(lambda m, i, o: t_feats.__setitem__("bot", o.float())))
        t_hooks.append(teacher.upsamples[-1].register_forward_hook(lambda m, i, o: t_feats.__setitem__("dec", o.float())))

    # Load frozen Pseudo-T1c synthesizer (A3)
    pseudo_model = None
    if spec["use_pseudo"]:
        if os.path.exists(PSEUDO_CKPT):
            ck = torch.load(PSEUDO_CKPT, map_location="cuda", weights_only=False)
            pseudo_model = build_pseudo_t1c(filters=ck.get("filters", (24, 48, 96, 192, 256))).cuda().eval()
            pseudo_model.load_state_dict(ck["state_dict"])
        elif n_eval > 0:
            print("[SMOKE] Using random-init Pseudo-T1c (real ckpt not synced yet)", flush=True)
            pseudo_model = build_pseudo_t1c().cuda().eval()
        else:
            raise FileNotFoundError(f"Missing {PSEUDO_CKPT}; sync from arasayang first!")
        pseudo_model.requires_grad_(False)

    start_step = 0
    history = []
    prev_train_sec = 0.0
    os.makedirs("/out/ckpt/halving", exist_ok=True)
    if resume_step > 0:
        rpath = f"/out/ckpt/halving/romebrats__{cfg}__seed{seed}__step{resume_step}.pt"
        assert os.path.exists(rpath), f"Missing resume checkpoint: {rpath}"
        state = torch.load(rpath, map_location="cuda", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        start_step = int(state["step"])
        history = state["history"]
        prev_train_sec = float(state["train_sec"])
        assert start_step == resume_step, f"Step mismatch {start_step} != {resume_step}"
        print(f"[RoME {cfg} s{seed}] Resumed from step {start_step} -> {target_step}", flush=True)
    else:
        print(f"[RoME {cfg} s{seed}] Starting fresh 0 -> {target_step} (params={n_params/1e6:.2f}M)", flush=True)

    def sample_batch():
        xb, yb = [], []
        for _ in range(BS):
            i = int(rng.integers(len(xs)))
            x, y = xs[i], ys[i]
            pad = [(0, max(0, CROP - s)) for s in y.shape]
            if any(p[1] for p in pad):
                x, y = np.pad(x, [(0, 0)] + pad), np.pad(y, pad)
            u = rng.random()
            et_p = spec.get("et_crop_p", 0.25)
            wt_p = 0.50 if et_p == 0.0 else 0.60
            fg = et_list[i] if (u < et_p and len(et_list[i])) else (wt_list[i] if (u < wt_p and len(wt_list[i])) else None)
            if fg is not None and len(fg):
                c = fg[int(rng.integers(len(fg)))]
                lo = [int(np.clip(c[a] - CROP // 2, 0, y.shape[a] - CROP)) for a in range(3)]
            else:
                lo = [int(rng.integers(y.shape[a] - CROP + 1)) for a in range(3)]
            sl = tuple(slice(a, a + CROP) for a in lo)
            xb.append(x[(slice(None),) + sl])
            yb.append(y[sl])
        xb_t = torch.from_numpy(np.stack(xb)).cuda().float()
        yb_t = torch.from_numpy(np.stack(yb)).cuda().long()
        for a in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                xb_t, yb_t = xb_t.flip(a), yb_t.flip(a - 1)
        xb_t = xb_t * (1.0 + 0.1 * torch.randn(BS, 4, 1, 1, 1, device="cuda"))
        return xb_t, yb_t

    def drop_modalities(x_full):
        keep = torch.ones(BS, 4, device="cuda")
        for j in range(BS):
            if torch.rand(1).item() > P_FULL:
                sub = SUBSETS[int(torch.randint(0, len(SUBSETS), (1,)).item())]
                keep[j] = 0.0
                keep[j, list(sub)] = 1.0
        return x_full * keep[:, :, None, None, None], keep

    def seg_loss(logits, yb, w):
        t = F.one_hot(yb, 4).movedim(-1, 1).float()
        p = logits.softmax(1)
        vw = w.gather(1, yb.flatten(1)).view_as(yb)
        ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1)
        dice = 1.0 - (2.0 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
        return (ce + (dice * w).sum(1) / w.sum(1)).mean()

    t_seg_start = time.time()
    t_fit = t_seg_start
    for it in range(start_step, target_step):
        model.train()
        opt.zero_grad(set_to_none=True)

        x_full, yb = sample_batch()
        x_drop, avail = drop_modalities(x_full)
        use_p_now = pseudo_model is not None and (spec.get("pseudo_drop_p", 0.0) <= 0.0 or torch.rand(1).item() >= spec["pseudo_drop_p"])
        x_in, lv_in = apply_pseudo_t1c(x_drop, avail, pseudo_model if use_p_now else None)

        # Protected wNCR + ET ramp (1.0 -> 2.0 over first half of total_iters=8000 for T1c-dropped samples)
        w = torch.ones(BS, 4, device="cuda")
        off = avail[:, 1] < 0.5
        ramp = 1.0 + min(1.0, it / max(1.0, 0.5 * total_iters))
        w[off, 3] = ramp
        w[off, 1] = ramp  # _n NCR protection default

        pure_rfm = bool(spec.get("pure_rfm", False))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            aux = model(x_in.contiguous(), avail=avail, pseudo_lv=lv_in, return_aux=True, pure_rfm=pure_rfm)

        logits = aux["logits"]
        l_main = seg_loss(logits, yb, w)
        if spec.get("use_tversky", True):
            ft_w = torch.where(off, torch.full((BS,), 0.30, device="cuda"), torch.full((BS,), 0.15, device="cuda"))
            l_ft = (ft_w * focal_tversky_et(logits, yb)).mean()
        else:
            l_ft = logits.sum() * 0.0

        # Auxiliary supervision on both branches (prevents router branch collapse) + Deep Supervision
        l_rfm = seg_loss(aux["logits_rfm"], yb, w)
        l_uni = seg_loss(aux["logits_uni"], yb, w)
        if aux["ds_rfm"]:
            l_rfm = (l_rfm + sum(0.5 ** (h + 1) * seg_loss(d.float(), yb, w) for h, d in enumerate(aux["ds_rfm"]))) / 1.75
        if aux["ds_uni"]:
            l_uni = (l_uni + sum(0.5 ** (h + 1) * seg_loss(d.float(), yb, w) for h, d in enumerate(aux["ds_uni"]))) / 1.75

        loss = l_main + l_ft + 0.25 * (l_rfm + l_uni)

        # Knowledge Distillation: Super-Teacher (A2/A3) or Self-KD (A1)
        if teacher is not None:
            t_feats.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_out = teacher(x_full.contiguous())
            t_logit = (t_out[:, 0] if t_out.dim() == 6 else t_out).float()
            # ET + NCR-margin weighted KL distillation (T=2)
            t_logp = torch.log_softmax(t_logit / 2.0, dim=1)
            s_logp = torch.log_softmax(logits / 2.0, dim=1)
            tp = t_logit.softmax(1)
            kl = (t_logp.exp() * (t_logp - s_logp)).sum(1)
            amb = 2.0 * torch.minimum(tp[:, 1], tp[:, 3])
            kl_w = (1.0 + (w[:, 3] - 1.0)[:, None, None, None] * tp[:, 3]) * (1.0 + 2.0 * amb * off.float()[:, None, None, None])
            loss = loss + (kl * kl_w).mean() * 4.0
            # ET/NCR Class Prototype KD at bottleneck & decoder
            if off.any():
                l_pb = prototype_kd_loss(aux["bot_proj"][off], t_feats["bot"][off], yb[off])
                l_pd = prototype_kd_loss(aux["dec_proj"][off], t_feats["dec"][off], yb[off])
                loss = loss + 0.15 * (l_pb + l_pd)
        else:
            # Self-KD on full 4-seq input (no grad) for A1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_logit = model(x_full.contiguous(), avail=torch.ones(BS, 4, device="cuda"), return_aux=False).float()
            t_logp = torch.log_softmax(t_logit / 2.0, dim=1)
            s_logp = torch.log_softmax(logits / 2.0, dim=1)
            tp = t_logit.softmax(1)
            kl = (t_logp.exp() * (t_logp - s_logp)).sum(1)
            kl_w = 1.0 + (w[:, 3] - 1.0)[:, None, None, None] * tp[:, 3]
            loss = loss + (kl * kl_w).mean() * 4.0

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == start_step + 4 and (target_step - start_step) > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 200 == 0 or it + 1 == target_step:
            rec = {"iter": it + 1, "loss": float(loss.detach()), "main": float(l_main.detach()), "ft": float(l_ft.detach())}
            history.append(rec)
            print(f"[RoME {cfg} s{seed}]", rec, flush=True)

    seg_elapsed = time.time() - t_seg_start
    total_train_sec = prev_train_sec + seg_elapsed
    done_steps = target_step - start_step
    sec_per_it = (time.time() - t_fit) / max(done_steps - 5 if done_steps > 5 else done_steps, 1)

    for h in t_hooks:
        h.remove()

    # Save resumable checkpoint BEFORE opt.eval() so optimizer state stays in exact train mode!
    ckpt_resume = f"/out/ckpt/halving/romebrats__{cfg}__seed{seed}__step{target_step}.pt"
    torch.save(
        {
            "step": target_step,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "history": history,
            "train_sec": total_train_sec,
        },
        ckpt_resume,
    )

    # Swap to Schedule-Free averaged weights for evaluation & final export
    opt.eval()
    model.eval()

    t_eval = time.time()
    pure_rfm = bool(spec.get("pure_rfm", False))
    val_fast = eval_val_fast(model, pseudo_model, n_val=n_eval, pure_rfm=pure_rfm)

    if not full_eval:
        out = {
            "cfg": cfg, "seed": seed, "step": target_step, "total_iters": total_iters,
            "n_params": n_params, "sec_per_it": sec_per_it, "train_sec": total_train_sec,
            "eval_sec": time.time() - t_eval, "val_fast": val_fast, "ckpt_resume": ckpt_resume,
        }
        os.makedirs("/out/runs/halving", exist_ok=True)
        with open(f"/out/runs/halving/romebrats__{cfg}__seed{seed}__step{target_step}.json", "w") as f:
            json.dump(out, f)
        vol.commit()
        print(f"[HALVING {cfg} @{target_step}] val_obj={val_fast['val_obj_raw']*100:.2f}% "
              f"(cal {val_fast['val_obj_cal']*100:.2f}%) S2_ET={val_fast['val_s2']['ET']*100:.2f}% "
              f"S2_NCR={val_fast['val_s2']['NCR']*100:.2f}% Full_ET={val_fast['val_full']['ET']*100:.2f}%", flush=True)
        return out

    # Full 15-subset test evaluation + final checkpoint export
    rid = run_id(cfg, total_iters, seed)
    os.makedirs("/out/ckpt", exist_ok=True)
    os.makedirs("/out/runs", exist_ok=True)
    torch.save(model.state_dict(), f"/out/ckpt/{rid}.pt")
    results, results_cal, cal, gate_stats_s2 = eval_full_15(model, pseudo_model, n_test=n_eval, pure_rfm=pure_rfm)
    out = {
        "model": "romebrats", "mode": cfg, "seed": seed, "iters": total_iters, "n_test": n_eval,
        "crop": CROP, "gpu": GPU, "n_params": n_params,
        "sec_per_it": sec_per_it, "train_sec": total_train_sec, "eval_sec": time.time() - t_eval,
        "val_fast": val_fast, "history": history, "results": results, "results_cal": results_cal,
        "cal": cal, "gate_stats_s2": gate_stats_s2,
    }
    with open(f"/out/runs/{rid}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    s2 = [r for r in results if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
    s2c = [r for r in results_cal if r["subset"] == "t1n+t2w+t2f"][0]["dice"]
    print(f"[DONE {rid}] train={total_train_sec/60:.1f}m s/it={sec_per_it:.3f} Full_ET={results[0]['dice']['ET']*100:.2f}% "
          f"S2_ET={s2['ET']*100:.2f}% (cal {s2c['ET']*100:.2f}%) S2_NCR={s2['NCR']*100:.2f}%", flush=True)
    return {k: v for k, v in out.items() if k not in ("results", "results_cal", "history", "gate_stats_s2")} | {
        "full": results[0]["dice"], "s2": s2, "s2_cal": s2c,
    }


@app.function(image=image, volumes={"/out": vol}, timeout=12 * 3600)
def orchestrate_halving(total_iters: int = 8000, rungs: str = "2000,4000,8000", seed: int = 0):
    """Server-side Successive Halving orchestrator: 2k (3->2) -> 4k (2->1) -> 8k (winner full 15-subset eval)."""
    rung_steps = [int(x) for x in rungs.split(",")]
    assert len(rung_steps) == 3 and rung_steps[-1] == total_iters, f"Expected 3 rungs ending at {total_iters}"

    active_cfgs = ["A1", "A2", "A3"]
    keep_counts = [2, 1, 1]
    prev_step = 0
    board = []

    for r_idx, (step, keep_k) in enumerate(zip(rung_steps, keep_counts)):
        is_final = (r_idx == len(rung_steps) - 1)
        print(f"=== HALVING RUNG {r_idx+1}: {prev_step}->{step} | active={active_cfgs} | final={is_final} ===", flush=True)
        jobs = [(c, step, total_iters, seed, prev_step, is_final, 0) for c in active_cfgs]
        results = list(train_step_range.starmap(jobs))
        vol.reload()

        ranked = sorted(
            results,
            key=lambda r: (r["val_fast"]["val_obj_raw"], r["val_fast"]["val_s2"]["ET"]),
            reverse=True,
        )
        board.append({
            "rung": r_idx + 1, "step": step,
            "results": [
                {
                    "cfg": r.get("cfg", r.get("mode")),
                    "val_obj_raw": r["val_fast"]["val_obj_raw"],
                    "val_obj_cal": r["val_fast"]["val_obj_cal"],
                    "val_s2": r["val_fast"]["val_s2"],
                    "val_full": r["val_fast"]["val_full"],
                    "train_sec": r["train_sec"],
                }
                for r in ranked
            ],
        })
        active_cfgs = [r.get("cfg", r.get("mode")) for r in ranked[:keep_k]]
        prev_step = step
        print(f"=== RUNG {r_idx+1} SURVIVORS: {active_cfgs} ===", flush=True)

    summary = {"winner": active_cfgs[0], "seed": seed, "total_iters": total_iters, "rungs": rung_steps, "board": board}
    os.makedirs("/out/runs", exist_ok=True)
    with open("/out/runs/halving_w9_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    print("HALVING COMPLETE:", json.dumps({"winner": summary["winner"], "board": board}, indent=2), flush=True)
    return summary


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=1800)
def diag_a3_s2():
    """Fast 90s zero-leakage diagnostic on existing romebrats__A3.pt: symmetric b<0 + pseudo OFF + 50/50 blend."""
    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    vol.reload()
    model = build_romebrats(ds=True).cuda().eval()
    model.load_state_dict(torch.load("/out/ckpt/romebrats__A3.pt", map_location="cuda", weights_only=True))
    ck = torch.load(PSEUDO_CKPT, map_location="cuda", weights_only=False)
    pseudo = build_pseudo_t1c(filters=ck.get("filters", (24, 48, 96, 192, 256))).cuda().eval()
    pseudo.load_state_dict(ck["state_dict"])

    def infer_s2(x, use_p):
        keep = torch.zeros(1, 4, device="cuda")
        keep[:, list(S2_SUBSET)] = 1.0
        xt = torch.from_numpy(x).cuda().float()[None] * keep[:, :, None, None, None]

        def pred_fn(patch):
            av = keep.expand(len(patch), -1)
            pin, lv = apply_pseudo_t1c(patch, av, pseudo if use_p else None)
            return model(pin, avail=av, pseudo_lv=lv, return_aux=False)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return sliding_window_inference(xt, (CROP,) * 3, 4, pred_fn, overlap=0.25, mode="gaussian").float()[0]

    # Fit best (mode, b) strictly on KP val (56)
    xv, yv, _ = load_kp_split("val")
    modes = ("pseudo_on", "pseudo_off", "blend_50_50")
    val_scores = {m: {b: [] for b in BIAS_GRID} for m in modes}
    for x, y in zip(xv, yv):
        lg_on = infer_s2(x, True)
        lg_off = infer_s2(x, False)
        lgs = {"pseudo_on": lg_on, "pseudo_off": lg_off, "blend_50_50": 0.5 * (lg_on + lg_off)}
        for m, lg in lgs.items():
            for b in BIAS_GRID:
                sc = region_dice(decode(lg, b).cpu().numpy(), y)
                val_scores[m][b].append(0.70 * np.nan_to_num(sc["ET"]) + 0.15 * np.nan_to_num(sc["NCR"]) + 0.15 * np.nan_to_num(sc["TC"]))
    best_b = {m: max(BIAS_GRID, key=lambda b: (float(np.mean(val_scores[m][b])), -abs(b))) for m in modes}
    print("VAL best_b per mode:", {m: (best_b[m], round(float(np.mean(val_scores[m][best_b[m]])) * 100, 2)) for m in modes}, flush=True)
    del xv, yv

    # Evaluate on KP test (61)
    xs, ys, df = load_kp_split("test")
    out = {}
    for m in modes:
        out[m] = {"raw": [], "cal": []}
    for x, y, cat in zip(xs, ys, df.category):
        lg_on = infer_s2(x, True)
        lg_off = infer_s2(x, False)
        lgs = {"pseudo_on": lg_on, "pseudo_off": lg_off, "blend_50_50": 0.5 * (lg_on + lg_off)}
        for m, lg in lgs.items():
            out[m]["raw"].append({"cat": cat, **region_dice(decode(lg, 0.0).cpu().numpy(), y)})
            out[m]["cal"].append({"cat": cat, **region_dice(decode(lg, best_b[m]).cpu().numpy(), y)})

    summary = {}
    for m in modes:
        for tag in ("raw", "cal"):
            rows = out[m][tag]
            s = {k: float(np.nanmean([r[k] for r in rows])) for k in ("ET", "NCR", "TC", "WT", "ET_rec", "ET_prec")}
            pc = {c: float(np.nanmean([r["ET"] for r in rows if r["cat"] == c])) for c in ("GLI", "MEN", "MET")}
            summary[f"{m}__{tag}"] = {"b": 0.0 if tag == "raw" else best_b[m], **s, "per_cat_ET": pc}
            print(f"TEST {m:12s} {tag:3s} (b={0.0 if tag=='raw' else best_b[m]:+4.1f}): ET={s['ET']*100:5.2f}% NCR={s['NCR']*100:5.2f}% TC={s['TC']*100:5.2f}% | GLI={pc['GLI']*100:5.2f}% MEN={pc['MEN']*100:5.2f}% MET={pc['MET']*100:5.2f}% | Rec={s['ET_rec']*100:4.1f}% Prec={s['ET_prec']*100:4.1f}%", flush=True)
    return summary


@app.local_entrypoint()
def main(
    smoke: bool = False,
    halving: bool = False,
    diag: bool = False,
    winner: str = "",
    seeds: str = "1,2",
    total_iters: int = 8000,
):
    if diag:
        print(json.dumps(diag_a3_s2.remote(), indent=2), flush=True)
        return

    if smoke:
        # 15-iter -> 30-iter resume smoke test on A1, A2, A3
        print("Running RoME-BraTS Halving smoke test (0->15->30 on A1/A2/A3)...", flush=True)
        r1 = list(train_step_range.starmap([(c, 15, 30, 0, 0, False, 2) for c in ("A1", "A2", "A3")]))
        print("Rung 1 smoke:", [(r["cfg"], round(r["val_fast"]["val_obj_raw"], 4), round(r["sec_per_it"], 3)) for r in r1], flush=True)
        r2 = train_step_range.remote("A3", 30, 30, 0, 15, True, 2)
        print("Rung 2 resume+full smoke (A3):", r2["s2"], r2["full"], flush=True)
        return

    if halving:
        h = orchestrate_halving.spawn(total_iters=total_iters, rungs="2000,4000,8000", seed=0)
        print(f"Spawned Successive Halving orchestrator: {h.object_id}", flush=True)
        return

    if winner:
        assert winner in CFG_SPECS, f"Unknown winner: {winner}"
        seed_list = [int(s) for s in seeds.split(",") if s.strip()]
        handles = [
            train_step_range.spawn(winner, total_iters, total_iters, s, 0, True, 0)
            for s in seed_list
        ]
        print(f"Spawned winner={winner} seeds={seed_list}: {[h.object_id for h in handles]}", flush=True)
        return

    print("Specify --smoke, --halving, --diag, or --winner <A1|A2|A3|V2> --seeds 0,1,2")
