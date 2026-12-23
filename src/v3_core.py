"""RoME-BraTS V3 Core Modules, Local NVMe Dataset, GPU 3D nnU-Net Augmentation, and Losses.

Novel V3 Upgrades over V2.5 (100% local PyTorch, zero Modal dependency):
  1. RoPECrossModalBottleneck: 3D Axial Rotary Self-Attention (contralateral hemisphere symmetry)
     + Uncertainty-Gated Cross-Attention (Branch 1 Pure-MRI queries Branch 2 Pseudo-T1c modulated
     by sigmoid(-log_var_T1c) so low-confidence synthesis never poisons Branch 1).
  2. UncGatedBridge: Uncertainty-gated multi-scale decoder feature bridge (levels 1 & 2).
  3. Task-Driven Perceptual Pseudo-T1c loss helpers (Super-Teacher feature + ET/NCR KL + SSIM).
  4. Hybrid Sub-region (wET/wNCR) + Hierarchical Region (WT/TC/ET) + MoFe Monotonicity + Proto-KD.
  5. Full GPU 3D nnU-Net-style spatial (rotation/scaling/flip) and intensity augmentations.
"""
import itertools
import math
import os
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

MODS = ["t1n", "t1c", "t2w", "t2f"]
SUBSETS = sorted(
    (c for k in range(1, 5) for c in itertools.combinations(range(4), k)),
    key=lambda c: (-len(c), c),
)
NO_T1C_SUBSETS = [(0, 2, 3), (0, 2), (0, 3), (2, 3), (0,), (2,), (3,)]
NO_T1C_PROBS = [0.40, 0.1333, 0.1333, 0.1334, 0.0667, 0.0667, 0.0666]
S2_SUBSET = (0, 2, 3)
FULL_SUBSET = (0, 1, 2, 3)
VAL_EXTRA_SUBSETS = [(0, 3), (2, 3)]
CAT_WEIGHTS = {"GLI": 0.30, "MEN": 0.30, "MET": 0.40}


# ---------------------------------------------------------------------------
# Fast Zero-RAM NVMe Volume Store (mmap .npy preferred, fallback .npz LRU)
# ---------------------------------------------------------------------------
class LocalKPVolumeStore:
    """Zero-RAM NVMe mmap loader (prep_npy) with automatic .npz fallback."""

    def __init__(self, csv_path, prep_dir, split, max_cache=16, limit=0):
        df = pd.read_csv(csv_path)
        df = df[df.split == split].reset_index(drop=True)
        if limit > 0:
            df = df.head(limit).reset_index(drop=True)
        self.df = df
        self.prep_dir = prep_dir
        self.npy_dir = prep_dir + "_npy"
        self.use_mmap = os.path.isdir(self.npy_dir) and os.path.exists(
            os.path.join(self.npy_dir, f"{df.prefix.iloc[0]}_x.npy")
        )
        self.prefixes = df.prefix.tolist()
        self.categories = df.category.tolist()
        self.max_cache = max_cache
        self._cache = OrderedDict()
        self._fg_cache = {}

        counts = df.category.value_counts().to_dict()
        w = df.category.map(lambda c: CAT_WEIGHTS.get(c, 1.0) / max(counts.get(c, 1), 1)).to_numpy(dtype=np.float64)
        self.p_balanced = w / w.sum()

    def __len__(self):
        return len(self.prefixes)

    def _get_fg(self, idx, y):
        if idx in self._fg_cache:
            return self._fg_cache[idx]
        fg_fp = os.path.join(self.npy_dir, f"{self.prefixes[idx]}_fg.npz")
        if self.use_mmap and os.path.exists(fg_fp):
            with np.load(fg_fp) as z:
                wt, et = np.array(z["wt"]), np.array(z["et"])
        else:
            wt = np.argwhere(y > 0)[::40]
            et = np.argwhere(y == 3)[::10]
        self._fg_cache[idx] = (wt, et)
        return wt, et

    def get(self, idx):
        if self.use_mmap:
            p = self.prefixes[idx]
            x = np.load(os.path.join(self.npy_dir, f"{p}_x.npy"), mmap_mode="r")
            y = np.load(os.path.join(self.npy_dir, f"{p}_y.npy"), mmap_mode="r")
            return x, y
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        fp = os.path.join(self.prep_dir, f"{self.prefixes[idx]}.npz")
        with np.load(fp) as z:
            x = np.array(z["x"], dtype=np.float16)
            y = np.array(z["y"], dtype=np.uint8)
        self._cache[idx] = (x, y)
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return x, y

    def sample_batch(self, rng, crop=96, bs=2, balanced=False, et_prob=0.15, wt_prob=0.55):
        xb, yb = [], []
        for _ in range(bs):
            i = int(rng.choice(len(self), p=self.p_balanced)) if balanced else int(rng.integers(len(self)))
            x, y = self.get(i)
            wt, et = self._get_fg(i, y)
            shape = y.shape
            u = rng.random()
            fg = et if (u < et_prob and len(et)) else (wt if (u < wt_prob and len(wt)) else None)
            if fg is not None and len(fg):
                c = fg[int(rng.integers(len(fg)))]
                lo = [int(np.clip(c[a] - crop // 2, 0, max(0, shape[a] - crop))) for a in range(3)]
            else:
                lo = [int(rng.integers(max(1, shape[a] - crop + 1))) for a in range(3)]
            hi = [min(lo[a] + crop, shape[a]) for a in range(3)]
            sl = tuple(slice(lo[a], hi[a]) for a in range(3))
            # Slice directly from mmap -> reads only ~7 MB patch instead of full 28 MB volume!
            xp = np.array(x[(slice(None),) + sl], dtype=np.float32)
            yp = np.array(y[sl], dtype=np.int64)
            pad = [(0, max(0, crop - yp.shape[a])) for a in range(3)]
            if any(p[1] for p in pad):
                xp = np.pad(xp, [(0, 0)] + pad)
                yp = np.pad(yp, pad)
            xb.append(xp)
            yb.append(yp)
        xb_t = torch.from_numpy(np.stack(xb)).cuda(non_blocking=True)
        yb_t = torch.from_numpy(np.stack(yb)).cuda(non_blocking=True)
        return xb_t, yb_t


# ---------------------------------------------------------------------------
# GPU-Accelerated Full 3D nnU-Net-Style Augmentation (<2 ms/batch)
# ---------------------------------------------------------------------------
def _make_affine_3d(bs, device, rot_deg=15.0, scale_range=(0.85, 1.15), p_spatial=0.55):
    mats = torch.eye(3, 4, device=device, dtype=torch.float32).unsqueeze(0).repeat(bs, 1, 1)
    for b in range(bs):
        if torch.rand(1).item() > p_spatial:
            continue
        ang = (torch.rand(3, device=device) * 2.0 - 1.0) * (rot_deg * math.pi / 180.0)
        cx, cy, cz = torch.cos(ang[0]), torch.cos(ang[1]), torch.cos(ang[2])
        sx, sy, sz = torch.sin(ang[0]), torch.sin(ang[1]), torch.sin(ang[2])
        rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], device=device, dtype=torch.float32)
        ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], device=device, dtype=torch.float32)
        rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], device=device, dtype=torch.float32)
        sc = torch.empty(3, device=device).uniform_(scale_range[0], scale_range[1])
        # Inverse scale for affine_grid
        R = (rz @ ry @ rx) * (1.0 / sc).unsqueeze(0)
        mats[b, :3, :3] = R
    return mats


def augment_3d_gpu(xb, yb, full_aug=True):
    """Apply fast 3D spatial + per-modality intensity augmentations on GPU, preserving exact 0 background."""
    B, C, D, H, W = xb.shape
    device = xb.device

    # 1. Random 3D flips along all 3 axes
    for a in (2, 3, 4):
        if torch.rand(1).item() < 0.5:
            xb = xb.flip(a)
            yb = yb.flip(a - 1)

    if not full_aug:
        brain = (xb.abs().amax(1, keepdim=True) > 0).float()
        xb = xb * (1.0 + 0.1 * torch.randn(B, C, 1, 1, 1, device=device)) * brain
        return xb, yb

    # 2. 3D random rotation (+/-15 deg) + scaling (0.85-1.15x)
    theta = _make_affine_3d(B, device, rot_deg=15.0, scale_range=(0.85, 1.15), p_spatial=0.55)
    eye = torch.eye(3, 4, device=device).unsqueeze(0).expand_as(theta)
    if not torch.allclose(theta, eye):
        grid = F.affine_grid(theta, xb.shape, align_corners=False)
        xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        yb = F.grid_sample(
            yb.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
        )[:, 0].long()

    brain = (xb.abs().amax(1, keepdim=True) > 1e-4).float()

    # 3. Per-modality multiplicative contrast + additive brightness
    if torch.rand(1).item() < 0.65:
        mul = torch.empty(B, C, 1, 1, 1, device=device).uniform_(0.85, 1.15)
        add = torch.empty(B, C, 1, 1, 1, device=device).uniform_(-0.10, 0.10)
        xb = (xb * mul + add) * brain

    # 4. Sign-preserving gamma / non-linear contrast
    if torch.rand(1).item() < 0.30:
        gamma = torch.empty(B, C, 1, 1, 1, device=device).uniform_(0.80, 1.25)
        xb = (xb.sign() * (xb.abs() + 1e-5).pow(gamma)) * brain

    # 5. Additive 3D Gaussian noise
    if torch.rand(1).item() < 0.35:
        sigma = float(torch.empty(1).uniform_(0.02, 0.08).item())
        xb = (xb + sigma * torch.randn_like(xb)) * brain

    # 6. Mild 3D Gaussian blur (separable 3-tap kernel)
    if torch.rand(1).item() < 0.20:
        k1 = torch.tensor([0.2, 0.6, 0.2], device=device, dtype=xb.dtype)
        k3 = (k1[:, None, None] * k1[None, :, None] * k1[None, None, :]).view(1, 1, 3, 3, 3).repeat(C, 1, 1, 1, 1)
        xb = F.conv3d(xb, k3, padding=1, groups=C) * brain

    return xb, yb


def drop_modalities_pair(x_full, p_full=0.30, sample_superset=False):
    """Drop modalities to random subset; optionally also return a strict superset for MoFe monotonicity."""
    bs = x_full.shape[0]
    device = x_full.device
    keep = torch.ones(bs, 4, device=device)
    keep_sup = torch.ones(bs, 4, device=device)
    has_sup = torch.zeros(bs, dtype=torch.bool, device=device)

    for j in range(bs):
        if torch.rand(1).item() > p_full:
            sub = SUBSETS[int(torch.randint(0, len(SUBSETS), (1,)).item())]
            keep[j] = 0.0
            keep[j, list(sub)] = 1.0
            if sample_superset and len(sub) < 4:
                missing = [m for m in range(4) if m not in sub]
                add_m = missing[int(torch.randint(0, len(missing), (1,)).item())]
                sup = tuple(sorted(sub + (add_m,)))
                keep_sup[j] = 0.0
                keep_sup[j, list(sup)] = 1.0
                has_sup[j] = True

    x_drop = x_full * keep[:, :, None, None, None]
    if not sample_superset:
        return x_drop, keep
    x_sup = x_full * keep_sup[:, :, None, None, None]
    return x_drop, keep, x_sup, keep_sup, has_sup


# ---------------------------------------------------------------------------
# Pretrained Models Builders (Exact Compatibility with Week 9/10 Checkpoints)
# ---------------------------------------------------------------------------
def build_pseudo_t1c_multi(filters=(24, 48, 96, 192, 256)):
    from monai.networks.nets import DynUNet

    return DynUNet(
        spatial_dims=3, in_channels=6, out_channels=2,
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


def apply_pseudo_t1c_multi(x_in, avail, pseudo_model):
    """Fill T1c channel with mu_t1c for ALL 7 T1c-free subsets using 6ch (3 MRI + 3 avail masks)."""
    B, _, D, H, W = x_in.shape
    lv_out = ((1.0 - avail[:, 1:2]) * 4.0)[:, :, None, None, None].expand(-1, 1, D, H, W).clone()
    if pseudo_model is None:
        return x_in, lv_out
    no_t1c = (avail[:, 1] < 0.5) & (avail[:, [0, 2, 3]].sum(dim=1) > 0.5)
    if not no_t1c.any():
        return x_in, lv_out
    x_out = x_in.clone()
    x_sub = x_in[no_t1c]
    av3 = avail[no_t1c][:, [0, 2, 3]]
    brain = (x_sub.abs().amax(1, keepdim=True) > 0).float()
    m_map = av3[:, :, None, None, None].expand(-1, -1, D, H, W)
    p_in = torch.cat([x_sub[:, [0, 2, 3]] * m_map, m_map * brain], dim=1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = pseudo_model(p_in)
    mu = pred[:, 0:1].float() * brain
    lv = pred[:, 1:2].float().clamp(-4.0, 4.0)
    x_out[no_t1c, 1:2] = mu.to(x_out.dtype)
    lv_out[no_t1c] = lv.to(lv_out.dtype)
    return x_out, lv_out


# ---------------------------------------------------------------------------
# RoME-BraTS V3 Architecture (Novel Modules + Warm-Start Compatible)
# ---------------------------------------------------------------------------
def _apply_rope_3d(q, k, D, H, W):
    """3D Axial Rotary Positional Embedding supporting arbitrary bottleneck sizes (6^3, 8^3, etc.)."""
    # q, k: (B, heads, N, head_dim) where N = D*H*W, head_dim divisible by 6 (or pad remainder)
    B, nh, N, hd = q.shape
    device, dtype = q.device, q.dtype
    d_axis = (hd // 6) * 2  # even dims per axis (x, y, z)
    if d_axis == 0:
        return q, k

    def rot_half(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_axis, 2, device=device, dtype=torch.float32) / d_axis))
    gz = torch.arange(D, device=device, dtype=torch.float32)
    gy = torch.arange(H, device=device, dtype=torch.float32)
    gx = torch.arange(W, device=device, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(gz, gy, gx, indexing="ij")
    coords = [zz.reshape(-1), yy.reshape(-1), xx.reshape(-1)]

    cos_parts, sin_parts = [], []
    for c in coords:
        ang = torch.outer(c, inv_freq)  # (N, d_axis/2)
        ang = torch.repeat_interleave(ang, 2, dim=-1)  # (N, d_axis)
        cos_parts.append(ang.cos())
        sin_parts.append(ang.sin())
    rem = hd - 3 * d_axis
    if rem > 0:
        cos_parts.append(torch.ones(N, rem, device=device))
        sin_parts.append(torch.zeros(N, rem, device=device))

    cos = torch.cat(cos_parts, dim=-1).to(dtype)[None, None, :, :]
    sin = torch.cat(sin_parts, dim=-1).to(dtype)[None, None, :, :]
    return q * cos + rot_half(q) * sin, k * cos + rot_half(k) * sin


class RoPECrossModalBottleneck(nn.Module):
    """Global 3D RoPE Self-Attention (hemisphere symmetry) + Uncertainty-Gated Cross-Branch Attention."""

    def __init__(self, c_rfm=256, c_uni=256, num_heads=8):
        super().__init__()
        self.nh = num_heads
        self.hd = c_rfm // num_heads

        # 1. Global 3D RoPE Self-Attention on Pure-MRI RFM bottleneck
        self.norm_sa = nn.LayerNorm(c_rfm)
        self.qkv_sa = nn.Linear(c_rfm, 3 * c_rfm)
        self.proj_sa = nn.Linear(c_rfm, c_rfm)
        nn.init.zeros_(self.proj_sa.weight)
        nn.init.zeros_(self.proj_sa.bias)

        # 2. Uncertainty-Gated Cross-Attention: RFM queries Uni-Encoder modulated by synth confidence
        self.norm_q = nn.LayerNorm(c_rfm)
        self.norm_kv = nn.LayerNorm(c_uni)
        self.to_q = nn.Linear(c_rfm, c_rfm)
        self.to_kv = nn.Linear(c_uni, 2 * c_rfm)
        self.proj_ca = nn.Linear(c_rfm, c_rfm)
        nn.init.zeros_(self.proj_ca.weight)
        nn.init.zeros_(self.proj_ca.bias)

        # 3. Lightweight FFN (zero-init out)
        self.norm_ffn = nn.LayerNorm(c_rfm)
        self.ffn = nn.Sequential(nn.Linear(c_rfm, c_rfm * 2), nn.GELU(), nn.Linear(c_rfm * 2, c_rfm))
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

        # Learned uncertainty temperature & bias for confidence = sigmoid(-temp * lv + bias)
        self.unc_scale = nn.Parameter(torch.tensor(1.0))
        self.unc_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, f_rfm, f_uni, pseudo_lv):
        B, C, D, H, W = f_rfm.shape
        N = D * H * W
        x = f_rfm.flatten(2).transpose(1, 2)  # (B, N, C)
        u = f_uni.flatten(2).transpose(1, 2)  # (B, N, C_uni)

        # Self-Attention with 3D RoPE
        xn = self.norm_sa(x)
        qkv = self.qkv_sa(xn).view(B, N, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = _apply_rope_3d(q, k, D, H, W)
        sa = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj_sa(sa)

        # Uncertainty-Gated Cross-Attention (RFM -> Uni)
        lv_ds = F.adaptive_avg_pool3d(pseudo_lv.float(), (D, H, W)).flatten(2).transpose(1, 2)  # (B, N, 1)
        conf = torch.sigmoid(-self.unc_scale * lv_ds + self.unc_bias).to(x.dtype)  # (B, N, 1)

        qc = self.to_q(self.norm_q(x)).view(B, N, self.nh, self.hd).transpose(1, 2)
        kv = self.to_kv(self.norm_kv(u)).view(B, N, 2, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        kc, vc = kv[0], kv[1]
        qc, kc = _apply_rope_3d(qc, kc, D, H, W)
        # Weight values by synthesis confidence so hallucinated tokens cannot corrupt RFM queries
        vc = vc * conf[:, None, :, :]
        ca = F.scaled_dot_product_attention(qc, kc, vc).transpose(1, 2).reshape(B, N, C)
        x = x + conf * self.proj_ca(ca)

        # Residual FFN
        x = x + self.ffn(self.norm_ffn(x))
        return x.transpose(1, 2).view(B, C, D, H, W)


class UncGatedBridge(nn.Module):
    """Uncertainty-gated cross-branch decoder feature bridge (zero-init residual)."""

    def __init__(self, c_rfm, c_uni):
        super().__init__()
        self.proj = nn.Conv3d(c_uni, c_rfm, 1)
        self.gate = nn.Sequential(
            nn.Conv3d(c_rfm * 2 + 1, c_rfm // 2, 1),
            nn.SiLU(True),
            nn.Conv3d(c_rfm // 2, c_rfm, 1),
        )
        self.out = nn.Conv3d(c_rfm, c_rfm, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, f_rfm, f_uni, pseudo_lv):
        lv_ds = F.interpolate(pseudo_lv.float(), size=f_rfm.shape[2:], mode="trilinear", align_corners=False)
        conf = torch.sigmoid(-lv_ds).to(f_rfm.dtype)
        u_p = self.proj(f_uni)
        g = torch.sigmoid(self.gate(torch.cat([f_rfm, u_p, conf], dim=1))) * conf
        return f_rfm + self.out(g * u_p)


def build_romebrats_v3(
    ds=True,
    use_rope_cross=True,
    use_unc_bridge=True,
    use_s_router=True,
    ch_rfm=(16, 32, 64, 128, 256),
    ch_uni=(24, 48, 96, 192, 256),
    classes=4,
):
    """RoME-BraTS V3 with configurable flags for clean component ablation."""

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

    class RoMEBraTSNetV3(nn.Module):
        def __init__(self):
            super().__init__()
            L = len(ch_rfm)
            self.L = L
            self.classes = classes
            self.use_rope_cross = use_rope_cross
            self.use_unc_bridge = use_unc_bridge
            self.use_s_router = use_s_router

            # Branch 1: Pure-MRI 4-Encoder RFM + Large-Kernel SK Bottleneck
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

            # Branch 2: Shared Uni-Encoder (MRI + Pseudo-T1c + 4ch avail mask) + FiLM
            self.uni_enc = nn.ModuleList(
                ResBlock3d(8 if idx == 0 else ch_uni[idx - 1], ch_uni[idx]) for idx in range(L)
            )
            self.uni_film = FiLM3d(ch_uni[-1])
            self.uni_up = nn.ModuleList(nn.ConvTranspose3d(ch_uni[i + 1], ch_uni[i], 2, stride=2) for i in range(L - 1))
            self.uni_dec = nn.ModuleList(ResBlock3d(2 * ch_uni[i], ch_uni[i]) for i in range(L - 1))
            self.uni_head = nn.Conv3d(ch_uni[0], classes, 1)
            self.uni_ds = nn.ModuleList(nn.Conv3d(ch_uni[i], classes, 1) for i in (1, 2)) if ds else None

            # V3 Novelty 1: Global 3D RoPE Cross-Modal Bottleneck
            self.rope_cross = RoPECrossModalBottleneck(ch_rfm[-1], ch_uni[-1], num_heads=8) if use_rope_cross else None

            # V3 Novelty 2: Uncertainty-Gated Multi-Scale Decoder Bridges (levels 1 and 2)
            if use_unc_bridge:
                self.bridges = nn.ModuleDict({
                    "1": UncGatedBridge(ch_rfm[1], ch_uni[1]),
                    "2": UncGatedBridge(ch_rfm[2], ch_uni[2]),
                })
            else:
                self.bridges = None

            # Dual Router (G-Router + Class-Aware Voxel S-Router 4 x 2)
            self.g_router = nn.Sequential(nn.Linear(4, 32), nn.SiLU(True), nn.Linear(32, classes * 2))
            nn.init.zeros_(self.g_router[-1].weight)
            with torch.no_grad():
                self.g_router[-1].bias.copy_(torch.tensor([0.2, 0.0] * classes, dtype=torch.float32))

            s_in = 4 + 4 + 1 + 1 + ch_rfm[0] + ch_uni[0] + 4 + 1  # 55 channels
            self.s_router = nn.Sequential(
                nn.Conv3d(s_in, 32, 3, padding=1),
                nn.InstanceNorm3d(32, affine=True),
                nn.SiLU(True),
                nn.Conv3d(32, classes * 2, 1),
            )
            nn.init.zeros_(self.s_router[-1].weight)
            nn.init.zeros_(self.s_router[-1].bias)

            self.synth_logit = nn.Parameter(torch.tensor(0.0))

            # Projection heads for Super-Teacher Multi-Scale Prototype KD (bot=320, dec1=64, dec0=32)
            self.proj_bot = nn.Conv3d(ch_rfm[-1] + ch_uni[-1], 320, 1)
            self.proj_dec1 = nn.Conv3d(ch_rfm[1] + ch_uni[1], 64, 1)
            self.proj_dec = nn.Conv3d(ch_rfm[0] + ch_uni[0], 32, 1)

        def forward(self, x, avail=None, pseudo_lv=None, return_aux=False, pure_rfm=True):
            B, _, D, H, W = x.shape
            if avail is None:
                avail = (x.flatten(2).abs().amax(-1) > 0).float()
            active = x.flatten(2).abs().amax(-1) > 0
            rfm_active = (avail > 0.5) if pure_rfm else active
            a6 = rfm_active[:, :, None, None, None, None].float()

            if pseudo_lv is None:
                lv_val = (1.0 - avail[:, 1:2]) * 4.0
                pseudo_lv = lv_val[:, :, None, None, None].expand(-1, 1, D, H, W).to(x.dtype)

            use_ckpt = self.training and (D >= 112)

            # --- Branch 1 Encoder (Pure Real MRI when pure_rfm=True) ---
            x_rfm = x * avail[:, :, None, None, None] if pure_rfm else x
            h_list = [x_rfm[:, m:m + 1] for m in range(4)]
            rfm_skips = []
            for lvl in range(self.L):
                if lvl:
                    h_list = [F.max_pool3d(t, 2) for t in h_list]
                if use_ckpt and lvl <= 1:
                    h_list = [grad_ckpt(self.rfm_enc[m][lvl], h_list[m], use_reentrant=False) for m in range(4)]
                    S = torch.stack(h_list, 1) * a6
                    rfm_skips.append(grad_ckpt(self.rfm_fuse[lvl], S, rfm_active, use_reentrant=False))
                else:
                    h_list = [self.rfm_enc[m][lvl](h_list[m]) for m in range(4)]
                    S = torch.stack(h_list, 1) * a6
                    rfm_skips.append(self.rfm_fuse[lvl](S, rfm_active))
            y_rfm = self.rfm_film(self.rfm_sk(rfm_skips[-1], avail), avail)

            # --- Branch 2 Encoder (Uni-Encoder with Pseudo-T1c + avail mask) ---
            avail_map = avail[:, :, None, None, None].expand(-1, -1, D, H, W)
            u = torch.cat([x, avail_map], 1)
            uni_skips = []
            for lvl in range(self.L):
                if lvl:
                    u = F.max_pool3d(u, 2)
                u = grad_ckpt(self.uni_enc[lvl], u, use_reentrant=False) if (use_ckpt and lvl <= 1) else self.uni_enc[lvl](u)
                uni_skips.append(u)
            y_uni = self.uni_film(uni_skips[-1], avail)

            # --- V3 Bottleneck Cross-Modal Interaction (RoPE Self-Attn + Unc-Gated Cross-Attn) ---
            if self.rope_cross is not None:
                y_rfm = self.rope_cross(y_rfm, y_uni, pseudo_lv)

            bot_rfm, bot_uni = y_rfm, y_uni

            # --- Joint Synchronized Decoding with Uncertainty-Gated Multi-Scale Bridges ---
            deep_rfm, deep_uni = {}, {}
            for i in reversed(range(self.L - 1)):
                u_in = torch.cat([self.uni_up[i](y_uni), uni_skips[i]], 1)
                r_in = torch.cat([self.rfm_up[i](y_rfm), rfm_skips[i]], 1)
                if use_ckpt and i <= 1:
                    y_uni = grad_ckpt(self.uni_dec[i], u_in, use_reentrant=False)
                    y_rfm = grad_ckpt(self.rfm_dec[i], r_in, use_reentrant=False)
                else:
                    y_uni = self.uni_dec[i](u_in)
                    y_rfm = self.rfm_dec[i](r_in)
                if self.bridges is not None and str(i) in self.bridges:
                    y_rfm = self.bridges[str(i)](y_rfm, y_uni, pseudo_lv)
                deep_rfm[i] = y_rfm
                deep_uni[i] = y_uni

            logits_rfm = self.rfm_head(y_rfm)
            logits_uni = self.uni_head(y_uni)

            # --- Dual Router (G-Router + Class-Aware Voxel S-Router 4 x 2) ---
            if self.use_s_router:
                p_rfm = torch.softmax(logits_rfm.float(), dim=1)
                p_uni = torch.softmax(logits_uni.float(), dim=1)
                ent_rfm = -(p_rfm * p_rfm.clamp(min=1e-6).log()).sum(1, keepdim=True).to(x.dtype)
                ent_uni = -(p_uni * p_uni.clamp(min=1e-6).log()).sum(1, keepdim=True).to(x.dtype)
                g_prior = self.g_router(avail).view(B, self.classes, 2, 1, 1, 1)
                s_inp = torch.cat([logits_rfm, logits_uni, ent_rfm, ent_uni, y_rfm, y_uni, avail_map, pseudo_lv], dim=1)
                s_delta = self.s_router(s_inp).view(B, self.classes, 2, D, H, W)
                gate = torch.softmax((g_prior + s_delta).float(), dim=2)
                logits_fused = gate[:, :, 0] * logits_rfm.float() + gate[:, :, 1] * logits_uni.float()
            else:
                gate = torch.full((B, self.classes, 2, D, H, W), 0.5, device=x.device, dtype=torch.float32)
                logits_fused = 0.5 * (logits_rfm.float() + logits_uni.float())

            if not return_aux:
                return logits_fused

            ds_rfm = [
                F.interpolate(hd(deep_rfm[i]), size=(D, H, W), mode="trilinear", align_corners=False)
                for hd, i in zip(self.rfm_ds, (1, 2))
            ] if (self.rfm_ds is not None and self.training) else []
            ds_uni = [
                F.interpolate(hd(deep_uni[i]), size=(D, H, W), mode="trilinear", align_corners=False)
                for hd, i in zip(self.uni_ds, (1, 2))
            ] if (self.uni_ds is not None and self.training) else []

            return {
                "logits": logits_fused,
                "logits_rfm": logits_rfm.float(),
                "logits_uni": logits_uni.float(),
                "ds_rfm": ds_rfm,
                "ds_uni": ds_uni,
                "gate": gate,
                "bot_proj": self.proj_bot(torch.cat([bot_rfm, bot_uni], 1)).float(),
                "dec1_proj": self.proj_dec1(torch.cat([deep_rfm[1], deep_uni[1]], 1)).float(),
                "dec_proj": self.proj_dec(torch.cat([y_rfm, y_uni], 1)).float(),
            }

    return RoMEBraTSNetV3()


# ---------------------------------------------------------------------------
# Losses: Hybrid Sub-Region + Hierarchical Region (WT/TC/ET) + Proto-KD + MoFe
# ---------------------------------------------------------------------------
def hybrid_seg_loss(logits, yb, w, region_weight=0.35, ncr_reg_w=0.0):
    """Combined class-weighted CE+Dice (BG,NCR,ED,ET) + Hierarchical Region Dice (WT,TC,ET,+optional NCR)."""
    t = F.one_hot(yb, 4).movedim(-1, 1).float()
    p = logits.softmax(1)
    vw = w.gather(1, yb.flatten(1)).view_as(yb)
    ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1).clamp(min=1.0)
    dice = 1.0 - (2.0 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
    base = (ce + (dice * w).sum(1) / w.sum(1)).mean()

    if region_weight <= 0.0:
        return base

    # Hierarchical BraTS regions derived directly from softmax probabilities (enforces ET <= TC <= WT)
    p_wt = (p[:, 1] + p[:, 2] + p[:, 3]).clamp(1e-5, 1.0 - 1e-5)
    p_tc = (p[:, 1] + p[:, 3]).clamp(1e-5, 1.0 - 1e-5)
    p_et = p[:, 3].clamp(1e-5, 1.0 - 1e-5)

    g_wt = (yb > 0).float()
    g_tc = ((yb == 1) | (yb == 3)).float()
    g_et = (yb == 3).float()

    def r_dice(pr, gt):
        return 1.0 - (2.0 * (pr * gt).sum((1, 2, 3)) + 1.0) / ((pr + gt).sum((1, 2, 3)) + 1.0)

    # Extra emphasis on TC, ET, and optional NCR protection so ET does not erode NCR inside TC
    l_wt = r_dice(p_wt, g_wt)
    l_tc = r_dice(p_tc, g_tc)
    l_et = r_dice(p_et, g_et)
    num = l_wt + 1.2 * l_tc + w[:, 3] * l_et
    den = 2.2 + w[:, 3]
    if ncr_reg_w > 0.0:
        p_ncr = p[:, 1].clamp(1e-5, 1.0 - 1e-5)
        g_ncr = (yb == 1).float()
        l_ncr = r_dice(p_ncr, g_ncr)
        num = num + (ncr_reg_w * w[:, 1]) * l_ncr
        den = den + ncr_reg_w * w[:, 1]
    reg = (num / den).mean()
    return base + region_weight * reg


def prototype_kd_loss(s_feat, t_feat, yb, classes=(1, 3)):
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


def grad3d_l1(pred, target, weight):
    loss = 0.0
    for dim in (2, 3, 4):
        dp = pred.narrow(dim, 1, pred.shape[dim] - 1) - pred.narrow(dim, 0, pred.shape[dim] - 1)
        dt = target.narrow(dim, 1, target.shape[dim] - 1) - target.narrow(dim, 0, target.shape[dim] - 1)
        w = weight.narrow(dim, 1, weight.shape[dim] - 1)
        loss = loss + (w * (dp - dt).abs()).sum() / w.sum().clamp(min=1.0)
    return loss / 3.0


def ssim3d_loss(pred, target, mask):
    """Lightweight 3D local SSIM loss over brain/tumor region (window=5)."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_p = F.avg_pool3d(pred, 5, stride=1, padding=2)
    mu_t = F.avg_pool3d(target, 5, stride=1, padding=2)
    sig_p = F.avg_pool3d(pred * pred, 5, stride=1, padding=2) - mu_p * mu_p
    sig_t = F.avg_pool3d(target * target, 5, stride=1, padding=2) - mu_t * mu_t
    sig_pt = F.avg_pool3d(pred * target, 5, stride=1, padding=2) - mu_p * mu_t
    ssim_map = ((2 * mu_p * mu_t + C1) * (2 * sig_pt + C2)) / (
        (mu_p * mu_p + mu_t * mu_t + C1) * (sig_p.clamp(min=0) + sig_t.clamp(min=0) + C2)
    )
    loss_map = (1.0 - ssim_map).clamp(0.0, 2.0) * 0.5
    return (loss_map * mask).sum() / mask.sum().clamp(min=1.0)


def region_dice(pred, gt):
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
