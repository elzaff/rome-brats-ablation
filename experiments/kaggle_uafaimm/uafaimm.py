"""UAF-AIMM (Liu et al., Front. Neurosci. 2026, doi:10.3389/fnins.2026.1828237) re-implemented from the paper
text for the KP BraTS 2023 split (dataset.csv: 270 train / 56 val / 61 test, GLI+MEN+MET). No official code exists.

Stage A: T1c-only teacher SegResNet + baseline SegResNet on {T1n, T2w, T2f}           (paper Table 5 row 1)
Stage B: Phase 1 MR-Mapper distillation, Phase 2 "+MR-Mapper" and "+MR-Mapper+UAA", then evaluation of
         baseline / mapper / full / full+SITA on the test split (scenario 2 = T1c missing, plus the other
         T1c-free subsets by zero-filling).

Equations are the spec; Figure 1 fills gaps the text leaves open. Every gap is marked ASSUMPTION.
Hyper-parameters from the paper: 128^3 crops, batch 4, AdamW lr 1e-4 + cosine, 100 epochs (Phase 1: 20),
lambda_cos 0.5, lambda_distill 0.1, lambda_unc 0.01, K=10 MC passes, SITA 5 steps, sliding window 96^3 x4,
flips p=0.5 per axis, intensity scale/shift +-0.1 p=0.5, multi-class soft Dice (Eq. 14).
"""
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE = os.environ.get("UAF_STAGE", "A")      # overwritten by build_kernels.py
MODE = os.environ.get("UAF_MODE", "smoke")    # "smoke" | "full"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SMOKE = MODE == "smoke"

MODS = ["t1n", "t1c", "t2w", "t2f"]
STUDENT_IN = [0, 2, 3]          # T1, T2, FLAIR (paper order of the observed set)
TEACHER_IN = [1]                # T1ce
CROP = int(os.environ.get("UAF_CROP", 128))
SW = int(os.environ.get("UAF_SW", 96))
BS = 4
LR, WD = 1e-4, 1e-5             # ASSUMPTION: weight decay not stated; MONAI BraTS tutorial value
EPOCHS, P1_EPOCHS = 100, 20
LAMBDA_COS, LAMBDA_DISTILL, LAMBDA_UNC = 0.5, 0.1, 0.01
K_MC = 10
MC_P = 0.2                      # ASSUMPTION: MC-dropout rate not stated
SITA_STEPS, SITA_LR = 5, 1e-3   # ASSUMPTION: SITA optimiser/lr not stated (TENT default)
OVERLAP = 0.5                   # ASSUMPTION: sliding-window overlap not stated
BRATS_HD_MAX = 373.13           # BraTS convention when a region is predicted empty but present in GT
if SMOKE:   # 8 train volumes -> 2 steps/epoch: 12 steps per model, enough to time s/iter at full size
    EPOCHS, P1_EPOCHS, K_MC, SITA_STEPS = 6, 3, 2, 1
GRAD_CKPT = False               # switched on automatically when a step runs out of GPU memory (same maths)

OUT = os.environ.get("UAF_OUT", "/kaggle/working")
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


# ----------------------------------------------------------------------------- data
def find_prep():
    hits = glob.glob(os.environ.get("UAF_PREP_GLOB", "/kaggle/input/**/prep/split.csv"), recursive=True)
    assert hits, "prep/split.csv not found: attach the uafaimm-prep kernel output"
    return os.path.dirname(hits[0])


def load_split(split, limit=0):
    import csv
    root = find_prep()
    rows = [r for r in csv.DictReader(open(f"{root}/split.csv")) if r["split"] == split]
    if limit:
        rows = rows[:limit]
    xs, ys = [], []
    for r in rows:
        d = np.load(f"{root}/{r['prefix']}.npz")
        xs.append(d["x"])
        ys.append(d["y"])
    return xs, ys, rows


def sample_batch(xs, ys, order, rng):
    """BS random CROP^3 patches (uniform position, as in the paper), zero-padded when the volume is smaller."""
    xb, yb = [], []
    for i in order:
        x, y = xs[i], ys[i]
        pad = [(0, max(0, CROP - s)) for s in y.shape]
        if any(p[1] for p in pad):
            x, y = np.pad(x, [(0, 0)] + pad), np.pad(y, pad)
        lo = [int(rng.integers(y.shape[a] - CROP + 1)) for a in range(3)]
        sl = tuple(slice(a, a + CROP) for a in lo)
        xb.append(x[(slice(None),) + sl])
        yb.append(y[sl])
    x = torch.from_numpy(np.stack(xb)).to(DEV).float()
    y = torch.from_numpy(np.stack(yb)).to(DEV).long()
    n = len(order)
    for a in (2, 3, 4):                               # flips per axis, p=0.5, per sample
        m = torch.rand(n, device=DEV) < 0.5
        x[m], y[m] = x[m].flip(a), y[m].flip(a - 1)
    sc = torch.where(torch.rand(n, device=DEV) < 0.5, 1 + (torch.rand(n, device=DEV) * 2 - 1) * 0.1, torch.ones(n, device=DEV))
    sh = torch.where(torch.rand(n, device=DEV) < 0.5, (torch.rand(n, device=DEV) * 2 - 1) * 0.1, torch.zeros(n, device=DEV))
    return x * sc.view(-1, 1, 1, 1, 1) + sh.view(-1, 1, 1, 1, 1), y


def epoch_batches(n, iters, rng):
    """Shuffled epochs, BS patients per step (drop_last), repeated until `iters` steps."""
    out = []
    while len(out) < iters:
        p = rng.permutation(n)
        out += [p[i:i + BS] for i in range(0, n - BS + 1, BS)]
    return out[:iters]


# ----------------------------------------------------------------------------- SegResNet (MONAI layout)
class ResBlock(nn.Module):
    """MONAI segresnet ResBlock: GN-ReLU-Conv-GN-ReLU-Conv + identity."""

    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.c1 = nn.Conv3d(c, c, 3, padding=1, bias=False)
        self.c2 = nn.Conv3d(c, c, 3, padding=1, bias=False)

    def forward(self, x):
        y = self.c1(F.relu(self.n1(x)))
        return x + self.c2(F.relu(self.n2(y)))


class Encoder(nn.Module):
    """MONAI SegResNet encoder, init_filters=8, blocks_down=(1,2,2,4): scales 1, 1/2, 1/4, 1/8 with 8/16/32/64 ch."""

    def __init__(self, cin, f=8, blocks=(1, 2, 2, 4)):
        super().__init__()
        self.init = nn.Conv3d(cin, f, 3, padding=1, bias=False)
        self.levels = nn.ModuleList()
        for i, b in enumerate(blocks):
            c = f * 2 ** i
            pre = nn.Conv3d(c // 2, c, 3, stride=2, padding=1, bias=False) if i else nn.Identity()
            self.levels.append(nn.Sequential(pre, *[ResBlock(c) for _ in range(b)]))

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        x, feats = self.init(x), []
        for lv in self.levels:
            x = checkpoint(lv, x, use_reentrant=False) if GRAD_CKPT and torch.is_grad_enabled() else lv(x)
            feats.append(x)
        return feats


class Decoder(nn.Module):
    """MONAI SegResNet decoder, blocks_up=(1,1,1): conv1x1 + nontrainable trilinear upsample, ResBlock, GN-ReLU-conv1x1."""

    def __init__(self, cout, f=8, depth=4):
        super().__init__()
        chans = [f * 2 ** i for i in range(depth)][::-1]          # 64, 32, 16, 8
        self.ups = nn.ModuleList(nn.Sequential(nn.Conv3d(c, c // 2, 1, bias=False),
                                               nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False))
                                 for c in chans[:-1])
        self.layers = nn.ModuleList(ResBlock(c // 2) for c in chans[:-1])
        self.final = nn.Sequential(nn.GroupNorm(8, f), nn.ReLU(), nn.Conv3d(f, cout, 1))


class SegResNet(nn.Module):
    def __init__(self, cin, cout=4):
        super().__init__()
        self.enc, self.dec = Encoder(cin), Decoder(cout)

    def forward(self, x):
        f = self.enc(x)
        x = f[3]
        for i, (up, layer) in enumerate(zip(self.dec.ups, self.dec.layers)):
            x = layer(up(x) + f[2 - i])
        return self.dec.final(x)


# ----------------------------------------------------------------------------- UAF-AIMM
class MRMapper(nn.Module):
    """Eq. 5: Conv1x1(3C->64) - InstanceNorm(affine) - GELU - Conv1x1(64->C). Dropout before Conv2 drives MC sampling."""

    def __init__(self, c):
        super().__init__()
        self.c1, self.norm, self.c2 = nn.Conv3d(3 * c, 64, 1), nn.InstanceNorm3d(64, affine=True), nn.Conv3d(64, c, 1)

    def forward(self, f3, drop):
        h = F.gelu(self.norm(self.c1(f3)))
        return self.c2(F.dropout(h, MC_P, training=drop))


class AttnGate(nn.Module):
    """Figure 1 'standard gate logic' (Attention U-Net): Convs(F_S)+Convs(F_T) -> ReLU -> conv -> Sigmoid."""

    def __init__(self, cs, ct, ci):
        super().__init__()
        self.ws, self.wt, self.psi = nn.Conv3d(cs, ci, 1), nn.Conv3d(ct, ci, 1), nn.Conv3d(ci, 1, 1)

    def forward(self, fs, ft):
        return torch.sigmoid(self.psi(F.relu(self.ws(fs) + self.wt(ft))))


class UAFAIMM(nn.Module):
    """
    ASSUMPTION (Eq. 4 needs per-modality features F_T1, F_T2, F_FLAIR): one SegResNet encoder with shared weights
    is applied to each observed modality separately; same architecture as the T1ce teacher encoder, so mapper
    outputs live in the teacher's feature space. Observed features per scale: 1x1 conv over the concatenation.
    MR-Mapper at 1/2, 1/4, 1/8 (Sec. 2.4). Pseudo-T1ce is fused into every one of those scales with Eq. 10;
    UAA (uncertainty gate + Fig. 1 attention gate + Eq. 11) sits at the two decoder skip points 1/4 and 1/2
    (Fig. 1 shows two UAA modules); the 1/8 bottleneck uses Eq. 10 only; the full-resolution skip is F_obs.
    """

    SCALES = (1, 2, 3)

    def __init__(self, use_uaa):
        super().__init__()
        ch = [8, 16, 32, 64]
        self.use_uaa = use_uaa
        self.enc = Encoder(1)
        self.obs = nn.ModuleList(nn.Conv3d(3 * c, c, 1) for c in ch)
        self.mapper = nn.ModuleDict({str(s): MRMapper(ch[s]) for s in self.SCALES})
        self.src = nn.ModuleDict({str(s): nn.Conv3d(2 * ch[s], ch[s], 1) for s in self.SCALES})     # psi, Eq. 10
        # Eq. 9: A = sigmoid(alpha * sigma^2 + beta), scalar alpha/beta per UAA (Table 1 "scalar").
        # ASSUMPTION: init alpha=-1, beta=2 so low variance -> A~0.88 and the gate starts open.
        self.alpha = nn.ParameterDict({str(s): nn.Parameter(torch.tensor(-1.0)) for s in self.SCALES})
        self.beta = nn.ParameterDict({str(s): nn.Parameter(torch.tensor(2.0)) for s in self.SCALES})
        self.gate = nn.ModuleDict({str(s): AttnGate(ch[s], ch[s], max(ch[s] // 2, 4)) for s in (1, 2)})
        self.out = nn.ModuleDict({str(s): nn.Conv3d(2 * ch[s], ch[s], 1) for s in (1, 2)})               # psi, Eq. 11
        self.dec = Decoder(4)

    def modality_feats(self, x3):
        return [self.enc(x3[:, j:j + 1]) for j in range(3)]

    def map(self, fm, k, mc):
        """Returns {scale: (mu, var)}. mc=True -> K stochastic passes (Eq. 6-8); else one deterministic pass."""
        res = {}
        for s in self.SCALES:
            f3 = torch.cat([fm[j][s] for j in range(3)], 1)
            if mc:
                mp = self.mapper[str(s)]
                if GRAD_CKPT and torch.is_grad_enabled():   # K MC passes dominate memory at K=10
                    from torch.utils.checkpoint import checkpoint
                    smp = torch.stack([checkpoint(mp, f3, True, use_reentrant=False) for _ in range(k)])
                else:
                    smp = torch.stack([mp(f3, True) for _ in range(k)])
                res[s] = (smp.mean(0), smp.var(0, unbiased=False))
            else:
                res[s] = (self.mapper[str(s)](f3, self.training), None)
        return res

    def forward(self, x3, k=None):
        k = k or K_MC
        fm = self.modality_feats(x3)
        obs = [self.obs[s](torch.cat([fm[j][s] for j in range(3)], 1)) for s in range(4)]
        mapped = self.map(fm, k, mc=self.use_uaa)
        src, gate_u = [obs[0]], {}
        for s in self.SCALES:
            mu, var = mapped[s]
            a = torch.sigmoid(self.alpha[str(s)] * var + self.beta[str(s)]) if self.use_uaa else 1.0   # Eq. 9
            gate_u[s] = a
            src.append(self.src[str(s)](torch.cat([obs[s], a * mu], 1)))                             # Eq. 10
        x = src[3]
        for i, (up, layer) in enumerate(zip(self.dec.ups, self.dec.layers)):
            s = 2 - i
            xu = up(x)
            if self.use_uaa and s in (1, 2):
                # ASSUMPTION: Fig. 1 'modulation' = base attention x channel-mean of the Eq. 9 reliability gate,
                # so unreliable pseudo-T1ce regions also lower the skip attention (text: "down-weights").
                a_mod = self.gate[str(s)](src[s], xu) * gate_u[s].mean(1, keepdim=True)
                x = self.out[str(s)](torch.cat([xu, src[s] * a_mod], 1))                              # Eq. 11
            else:
                x = xu + src[s]
            x = layer(x)
        return self.dec.final(x), mapped


# ----------------------------------------------------------------------------- losses
def dice_loss(logits, y, eps=1e-5):
    """Eq. 14: multi-class soft Dice summed over classes and voxels, per sample, averaged over the batch."""
    p = logits.float().softmax(1)
    g = F.one_hot(y, p.shape[1]).permute(0, 4, 1, 2, 3).float()
    num = 2 * (p * g).sum((1, 2, 3, 4)) + eps
    return (1 - num / (p.sum((1, 2, 3, 4)) + g.sum((1, 2, 3, 4)) + eps)).mean()


def distill_loss(mapped, teacher_feats):
    """Eq. 13 averaged over the three mapper scales: MSE + lambda_cos * (1 - cos) against frozen T1ce features."""
    tot = 0.0
    for s in UAFAIMM.SCALES:
        mu, t = mapped[s][0].float(), teacher_feats[s].float()
        tot = tot + F.mse_loss(mu, t) + LAMBDA_COS * (1 - F.cosine_similarity(mu, t, dim=1).mean())
    return tot / len(UAFAIMM.SCALES)


# ----------------------------------------------------------------------------- training
def find_ckpt(name):
    hits = glob.glob(f"{OUT}/ckpt/{name}.pt") + glob.glob(f"/kaggle/input/**/ckpt/{name}.pt", recursive=True)
    return hits[0] if hits else None


def train_step(step_loss, x, y, opt, scaler, params):
    global GRAD_CKPT
    try:
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            loss, parts = step_loss(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
    except torch.OutOfMemoryError:
        if GRAD_CKPT:
            raise
        GRAD_CKPT = True
        loss = parts = None
    if loss is None:   # retry outside the except block so the failed step's tensors (held by the traceback) are freed
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        log("out of GPU memory: gradient checkpointing on (batch stays", BS, ")")
        return train_step(step_loss, x, y, opt, scaler, params)
    scaler.step(opt)
    scaler.update()
    return loss, parts


def fit(name, model, params, iters, step_loss, xs, ys, seed=0):
    ck = find_ckpt(name)
    if ck:
        model.load_state_dict(torch.load(ck, map_location=DEV))
        log(name, "loaded checkpoint", ck)
        return {"name": name, "loaded": ck}
    params = list(params)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    hist, t0, t_fit = [], time.time(), time.time()
    model.train()
    for it, order in enumerate(epoch_batches(len(xs), iters, rng)):
        x, y = sample_batch(xs, ys, order, rng)
        loss, parts = train_step(step_loss, x, y, opt, scaler, params)
        sched.step()
        if it == 4:
            t_fit = time.time()
        if (it + 1) % (5 if SMOKE else 100) == 0 or it + 1 == iters:
            hist.append({"iter": it + 1, "loss": float(loss), **{k: float(v) for k, v in parts.items()}})
            log(name, hist[-1])
    sec_it = (time.time() - t_fit) / max(1, iters - 5) if iters > 5 else float("nan")
    os.makedirs(f"{OUT}/ckpt", exist_ok=True)
    torch.save(model.state_dict(), f"{OUT}/ckpt/{name}.pt")
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == "cuda" else 0.0
    log(name, f"done: {sec_it:.3f} s/iter, peak {mem:.1f} GiB, grad_ckpt={GRAD_CKPT}")
    return {"name": name, "iters": iters, "sec_per_it": sec_it, "train_sec": time.time() - t0, "peak_gib": mem,
            "grad_ckpt": GRAD_CKPT, "history": hist}


def n_iters(epochs, n):
    return epochs * (n // BS)


def stage_a():
    xs, ys, _ = load_split("train", 8 if SMOKE else 0)
    log(f"stage A: {len(xs)} train volumes, {n_iters(EPOCHS, len(xs))} iters per model")
    teacher = SegResNet(1).to(DEV)
    base = SegResNet(3).to(DEV)
    info = [
        fit("teacher_t1ce", teacher, teacher.parameters(), n_iters(EPOCHS, len(xs)),
            lambda x, y: (dice_loss(teacher(x[:, TEACHER_IN]), y), {}), xs, ys),
        fit("baseline", base, base.parameters(), n_iters(EPOCHS, len(xs)),
            lambda x, y: (dice_loss(base(x[:, STUDENT_IN]), y), {}), xs, ys),
    ]
    json.dump(info, open(f"{OUT}/train_a.json", "w"), indent=1)


def load_stage_a(name, model):
    ck = find_ckpt(name)
    assert ck, f"{name}.pt not found: attach the earlier uafaimm-train kernel outputs"
    model.load_state_dict(torch.load(ck, map_location=DEV))
    return model


def stage_b():
    """Stage B trains phase1 + phase2_mapper; stage C loads them from stage-B output, trains phase2_full, evaluates.
    Split so each Kaggle session stays well under the 12 h limit."""
    xs, ys, _ = load_split("train", 8 if SMOKE else 0)
    teacher = load_stage_a("teacher_t1ce", SegResNet(1).to(DEV)).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def tfeats(x):
        with torch.no_grad():
            return teacher.enc(x[:, TEACHER_IN])

    info = []
    # Phase 1 (Sec. 2.7.1): mapper learns pseudo-T1ce features from T1/T2/FLAIR; 20 epochs, L_distill only.
    # ASSUMPTION: the shared modality encoder is trained together with the mapper (it is randomly initialised).
    p1 = UAFAIMM(use_uaa=False).to(DEV)
    p1_params = list(p1.enc.parameters()) + list(p1.mapper.parameters())

    def p1_loss(x, y):
        fm = p1.modality_feats(x[:, STUDENT_IN])
        loss = distill_loss(p1.map(fm, 1, mc=False), tfeats(x))
        return loss, {"distill": loss.detach()}

    info.append(fit("phase1", p1, p1_params, n_iters(P1_EPOCHS, len(xs)), p1_loss, xs, ys))
    phase1_state = {k: v for k, v in p1.state_dict().items() if k.startswith(("enc.", "mapper."))}

    models = {}
    for name, uaa in (("mapper", False), ("full", True)):
        if STAGE == "B" and name == "full":
            break
        m = UAFAIMM(use_uaa=uaa).to(DEV)
        m.load_state_dict(phase1_state, strict=False)
        for p in m.mapper.parameters():          # Sec. 2.7.2: mapper frozen after Phase 1
            p.requires_grad_(False)

        def loss_fn(x, y, m=m, uaa=uaa):
            logits, mapped = m(x[:, STUDENT_IN])
            ld = dice_loss(logits, y)
            dist = distill_loss(mapped, tfeats(x))
            unc = (torch.stack([mapped[s][1].float().mean() for s in UAFAIMM.SCALES]).mean() if uaa
                   else torch.zeros((), device=DEV))
            return ld + LAMBDA_DISTILL * dist + LAMBDA_UNC * unc, {"dice": ld.detach(), "distill": dist.detach(), "unc": unc.detach()}

        info.append(fit(f"phase2_{name}", m, [p for p in m.parameters() if p.requires_grad],
                        n_iters(EPOCHS, len(xs)), loss_fn, xs, ys))
        models[name] = m
    json.dump(info, open(f"{OUT}/train_{STAGE.lower()}.json", "w"), indent=1)
    if STAGE == "C":
        del xs, ys
        evaluate_all(models)


# ----------------------------------------------------------------------------- evaluation
def windows(shape):
    def starts(n):
        if n <= SW:
            return [0]
        step = int(SW * (1 - OVERLAP))
        s = list(range(0, n - SW + 1, step))
        return s if s[-1] == n - SW else s + [n - SW]
    return [(a, b, c) for a in starts(shape[0]) for b in starts(shape[1]) for c in starts(shape[2])]


def padded(x):
    pad = [max(0, SW - s) for s in x.shape[-3:]]
    return F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0])), x.shape[-3:]


def predict(fwd, x):
    """Sliding-window softmax average over SW^3 windows, 4 windows per forward pass (Sec. 2.8.2)."""
    xp, orig = padded(x)
    prob = torch.zeros((1, 4) + tuple(xp.shape[-3:]), device=DEV)
    cnt = torch.zeros((1, 1) + tuple(xp.shape[-3:]), device=DEV)
    ws = windows(xp.shape[-3:])
    for i in range(0, len(ws), 4):
        chunk = ws[i:i + 4]
        batch = torch.cat([xp[..., a:a + SW, b:b + SW, c:c + SW] for a, b, c in chunk])
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            p = fwd(batch).float().softmax(1)
        for j, (a, b, c) in enumerate(chunk):
            prob[..., a:a + SW, b:b + SW, c:c + SW] += p[j:j + 1]
            cnt[..., a:a + SW, b:b + SW, c:c + SW] += 1
    prob = prob / cnt
    return prob[..., :orig[0], :orig[1], :orig[2]]


def sita(model, fwd, x):
    """Sec. 2.6 / Eq. 12: per-case entropy minimisation, only normalisation affine (gamma, beta) updated."""
    state = {k: v.clone() for k, v in model.state_dict().items()}
    norm_params = [p for mod in model.modules() if isinstance(mod, (nn.GroupNorm, nn.InstanceNorm3d))
                   for p in mod.parameters()]
    flags = {id(p): p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for p in norm_params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(norm_params, lr=SITA_LR)
    xp, _ = padded(x)
    ws = windows(xp.shape[-3:])
    for _ in range(SITA_STEPS):
        opt.zero_grad(set_to_none=True)
        for i in range(0, len(ws), 4):
            batch = torch.cat([xp[..., a:a + SW, b:b + SW, c:c + SW] for a, b, c in ws[i:i + 4]])
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                p = fwd(batch).float().softmax(1)
            ent = -(p * torch.log(p.clamp_min(1e-8))).sum(1).mean() * len(batch) / len(ws)
            ent.backward()
        opt.step()
    prob = predict(fwd, x)
    model.load_state_dict(state)
    for p in model.parameters():
        p.requires_grad_(flags[id(p)])
    return prob


REGIONS = {"NCR": [1], "ED": [2], "ET": [3], "TC": [1, 3], "WT": [1, 2, 3]}


def hd95(p, g):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    if g.sum() == 0:
        return float("nan")
    if p.sum() == 0:
        return BRATS_HD_MAX
    sp, sg = p & ~binary_erosion(p), g & ~binary_erosion(g)
    d = np.concatenate([distance_transform_edt(~sg)[sp], distance_transform_edt(~sp)[sg]])
    return float(np.percentile(d, 95))


def metrics(pred, gt):
    """Dice exactly as pipeline3d.region_dice (NaN when the region is absent in GT); HD95 for ET/TC/WT."""
    out = {}
    for k, labels in REGIONS.items():
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        out[k] = float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum()))
        if k in ("ET", "TC", "WT"):
            out[f"HD95_{k}"] = hd95(p, g)
    return out


def summarise(cases, rows):
    keys = list(cases[0])
    cats = sorted({r["category"] for r in rows})
    return {
        "mean": {k: float(np.nanmean([c[k] for c in cases])) for k in keys},
        "per_category": {cat: {k: float(np.nanmean([c[k] for c, r in zip(cases, rows) if r["category"] == cat]))
                               for k in keys} for cat in cats},
        "per_case": [{"prefix": r["prefix"], **c} for c, r in zip(cases, rows)],
    }


def evaluate_all(models):
    xs, ys, rows = load_split("test", 3 if SMOKE else 0)
    base = load_stage_a("baseline", SegResNet(3).to(DEV)).eval()
    nets = {"baseline": (base, lambda t: base(t)),
            "mapper": (models["mapper"].eval(), lambda t: models["mapper"](t)[0]),
            "full": (models["full"].eval(), lambda t: models["full"](t)[0])}
    # Scenario 2 is the full student input; the other T1c-free subsets zero-fill the missing student channels.
    subsets = {"t1n+t2w+t2f": [1, 1, 1], "t1n+t2w": [1, 1, 0], "t1n+t2f": [1, 0, 1], "t2w+t2f": [0, 1, 1],
               "t1n": [1, 0, 0], "t2w": [0, 1, 0], "t2f": [0, 0, 1]}
    res = {}
    for name, (net, fwd) in nets.items():
        res[name] = {}
        for sub, keep in subsets.items():
            if SMOKE and sub != "t1n+t2w+t2f":
                continue
            kp = torch.tensor(keep, device=DEV, dtype=torch.float32).view(1, 3, 1, 1, 1)
            cases = []
            for x, y in zip(xs, ys):
                xt = torch.from_numpy(x[STUDENT_IN]).to(DEV).float()[None] * kp
                cases.append(metrics(predict(fwd, xt).argmax(1)[0].cpu().numpy(), y))
            res[name][sub] = summarise(cases, rows)
            log(name, sub, {k: round(v, 3) for k, v in res[name][sub]["mean"].items() if not k.startswith("HD")})
    for name in ("baseline", "full"):                       # SITA only on scenario 2 (Sec. 2.6, Table 5)
        net, fwd = nets[name]
        cases = []
        for x, y in zip(xs, ys):
            xt = torch.from_numpy(x[STUDENT_IN]).to(DEV).float()[None]
            cases.append(metrics(sita(net, fwd, xt).argmax(1)[0].cpu().numpy(), y))
        res[f"{name}+sita"] = {"t1n+t2w+t2f": summarise(cases, rows)}
        log(f"{name}+sita", {k: round(v, 3) for k, v in res[f"{name}+sita"]["t1n+t2w+t2f"]["mean"].items()
                             if not k.startswith("HD")})
    cfg = {k: globals()[k] for k in ("MODE", "CROP", "SW", "BS", "LR", "WD", "EPOCHS", "P1_EPOCHS", "K_MC", "MC_P",
                                     "SITA_STEPS", "SITA_LR", "OVERLAP", "LAMBDA_COS", "LAMBDA_DISTILL", "LAMBDA_UNC")}
    json.dump({"config": cfg, "results": res}, open(f"{OUT}/uafaimm_results.json", "w"))
    log("results written to uafaimm_results.json")


if __name__ == "__main__":
    log(f"UAF-AIMM stage {STAGE} mode {MODE} on {DEV}", torch.cuda.get_device_name(0) if DEV == "cuda" else "")
    stage_a() if STAGE == "A" else stage_b()      # "B" and "C" share stage_b
