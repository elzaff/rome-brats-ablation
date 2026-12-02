"""Week 10 Tahap 2: RoME-BraTS V2.5 Progressive Scaling (12k 96^3 -> 4k 128^3) + Fair Scaled Baselines.

Key Empirical Adjustments from Week 9 Audit:
  1. Multi-Subset Heteroscedastic Pseudo-T1c active across ALL 7 T1c-free subsets (fixes -1.2 to -3.6 gap on 6 non-S2 subsets).
  2. Clean Shared-Init MAE Pretrain backbone (/out/ckpt/mae_romebrats_xd.pt) -> valid 1x Weight-Space Model Soup across seeds.
  3. Calibrated class weights: w_ET=1.5 (tames GLI 1.69x VolRatio & tiny-lesion FPs), w_NCR=2.0 (preserves NCR record).
  4. Lossless Cost Optimization:
       - Horizon-free Seed 0 Kill-Gate (0 -> 8k, verify KP val, then bit-exact resume 8k -> 12k 96^3 -> 16k 128^3).
       - Progressive 96^3 (12k) -> 128^3 (4k, grad_accum=2 -> effective BS=2) saves ~50% GPU vs full 128^3.
       - Fast val-only check during train (~45s); full 15-subset test + Soup + TTA + HD95 runs ONCE in src/eval_w10.py.
  5. Fair Scaled Baselines: 1-seed M3AE and 1-seed RFNet+wNCR at identical 12k 96^3 + 4k 128^3 budget.

Usage:
  MODAL_PROFILE=yaraxoaraal modal run src/romebrats_w10.py --smoke
  MODAL_PROFILE=yaraxoaraal modal run --detach src/romebrats_w10.py --gate-seed0
  MODAL_PROFILE=yaraxoaraal modal run --detach src/romebrats_w10.py --scale-all
  MODAL_PROFILE=yaraxoaraal modal run --detach src/romebrats_w10.py --baselines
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
VAL_EXTRA_SUBSETS = [(0, 3), (2, 3)]  # representative 2-mod no-T1c subsets for Kill-Gate check
P_FULL = 0.3
GPU = "A100-40GB"
KP_CSV = "/data/dataset.csv"
TEACHER_128_CKPT = "/out/ckpt/teacher_4seq_128_xd.pt"
TEACHER_96_CKPT = "/out/ckpt/teacher_4seq_xd.pt"
PSEUDO_MULTI_CKPT = "/out/ckpt/pseudo_t1c_multi_xd.pt"
MAE_CKPT = "/out/ckpt/mae_romebrats_xd.pt"

app = modal.App("brats3d-w10-romebrats")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "monai==1.4.0", "nibabel", "numpy<2.2", "pandas", "schedulefree")
    .add_local_file("brain_segmentation/dataset.csv", KP_CSV)
    .add_local_file("src/romebrats_w9.py", "/app/romebrats_w9.py")
    .add_local_file("src/pretrain_w10.py", "/app/pretrain_w10.py")
    .add_local_file("src/pipeline3d.py", "/app/pipeline3d.py")
)


def apply_pseudo_t1c_multi(x_in, avail, pseudo_model):
    """Fill T1c channel with mu_t1c for ALL 7 T1c-free subsets using 6ch (3 MRI + 3 avail masks)."""
    import torch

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


def eval_val_gate(model, pseudo_model, crop=96, n_val=0):
    """Fast KP val-only gate check (Full, S2, 2-mod no-T1c, GLI VolRatio) -> 0% test leakage."""
    import sys
    sys.path.insert(0, "/app")
    from romebrats_w9 import load_kp_split, region_dice
    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    xv, yv, df_v = load_kp_split("val", n=n_val)
    sw_bs = 2 if crop >= 128 else 4

    def infer_sub(x, s):
        keep = torch.zeros(1, 4, device="cuda")
        keep[:, list(s)] = 1.0
        xt = torch.from_numpy(x).cuda().float()[None] * keep[:, :, None, None, None]

        def pred_fn(patch):
            av = keep.expand(len(patch), -1)
            pin, lv = apply_pseudo_t1c_multi(patch, av, pseudo_model)
            return model(pin, avail=av, pseudo_lv=lv, return_aux=False, pure_rfm=True)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = sliding_window_inference(xt, (crop,) * 3, sw_bs, pred_fn, overlap=0.25, mode="gaussian").float()
        return lg[0].argmax(0).cpu().numpy()

    def run_subset(s):
        rows = [region_dice(infer_sub(x, s), y) for x, y in zip(xv, yv)]
        summary = {k: float(np.nanmean([r[k] for r in rows])) for k in ("NCR", "ED", "ET", "TC", "WT", "ET_rec", "ET_prec")}
        gli_rows = [r for r, c in zip(rows, df_v.category) if c == "GLI"]
        if gli_rows:
            vp = sum(r["ET_vol_pred"] for r in gli_rows)
            vg = sum(r["ET_vol_gt"] for r in gli_rows)
            summary["GLI_vol_ratio"] = float(vp / vg) if vg > 0 else float("nan")
        return summary

    full_d = run_subset(FULL_SUBSET)
    s2_d = run_subset(S2_SUBSET)
    extra_d = {"+".join(MODS[i] for i in s): run_subset(s)["ET"] for s in VAL_EXTRA_SUBSETS}
    val_obj = 0.70 * s2_d["ET"] + 0.15 * s2_d["NCR"] + 0.15 * s2_d["TC"]
    return {
        "val_obj_raw": float(val_obj),
        "val_full": full_d,
        "val_s2": s2_d,
        "val_2mod_et": extra_d,
    }


def _sample_patch_batch(xs, ys, wt_list, rng, crop, bs):
    import numpy as np
    import torch

    xb, yb = [], []
    for _ in range(bs):
        i = int(rng.integers(len(xs)))
        x, y = xs[i], ys[i]
        pad = [(0, max(0, crop - s)) for s in y.shape]
        if any(p[1] for p in pad):
            x, y = np.pad(x, [(0, 0)] + pad), np.pad(y, pad)
        fg = wt_list[i] if (rng.random() < 0.50 and len(wt_list[i])) else None
        if fg is not None and len(fg):
            c = fg[int(rng.integers(len(fg)))]
            lo = [int(np.clip(c[a] - crop // 2, 0, y.shape[a] - crop)) for a in range(3)]
        else:
            lo = [int(rng.integers(y.shape[a] - crop + 1)) for a in range(3)]
        sl = tuple(slice(a, a + crop) for a in lo)
        xb.append(x[(slice(None),) + sl])
        yb.append(y[sl])
    xb_t = torch.from_numpy(np.stack(xb)).cuda().float()
    yb_t = torch.from_numpy(np.stack(yb)).cuda().long()
    for a in (2, 3, 4):
        if torch.rand(1).item() < 0.5:
            xb_t, yb_t = xb_t.flip(a), yb_t.flip(a - 1)
    xb_t = xb_t * (1.0 + 0.1 * torch.randn(bs, 4, 1, 1, 1, device="cuda"))
    return xb_t, yb_t


def _drop_modalities(x_full):
    import torch

    bs = x_full.shape[0]
    keep = torch.ones(bs, 4, device="cuda")
    for j in range(bs):
        if torch.rand(1).item() > P_FULL:
            sub = SUBSETS[int(torch.randint(0, len(SUBSETS), (1,)).item())]
            keep[j] = 0.0
            keep[j, list(sub)] = 1.0
    return x_full * keep[:, :, None, None, None], keep


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=5 * 3600)
def train_v25_stage1(
    seed: int = 0,
    target_step: int = 12000,
    total_stage1_iters: int = 12000,
    resume_step: int = 0,
    w_et_max: float = 1.5,
    w_ncr_max: float = 2.0,
    pseudo_drop_p: float = 0.40,
    use_mae_init: bool = True,
    n_val: int = 0,
):
    """Stage 1 (96^3, BS=2): supports horizon-free Kill-Gate (0->8k) and bit-exact resume (8k->12k)."""
    import sys
    sys.path.insert(0, "/app")
    from pretrain_w10 import build_pseudo_t1c_multi
    from romebrats_w9 import build_romebrats, build_super_teacher, load_kp_split, prototype_kd_loss
    import numpy as np
    import schedulefree
    import torch
    import torch.nn.functional as F

    crop, bs = 96, 2
    vol.reload()
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, _ = load_kp_split("train")
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]

    model = build_romebrats(ds=True).cuda()
    n_params = sum(p.numel() for p in model.parameters())

    # Load Shared-Init MAE backbone on fresh start (linear-mode-connected basin for valid Model Soup!)
    if resume_step == 0 and use_mae_init:
        if os.path.exists(MAE_CKPT):
            mae_sd = torch.load(MAE_CKPT, map_location="cuda", weights_only=False)["state_dict"]
            miss, unexp = model.load_state_dict(mae_sd, strict=False)
            print(f"[V2.5 s{seed}] Loaded Shared-Init MAE ({len(mae_sd)} tensors, {len(miss)} head/router init fresh)", flush=True)
        elif n_val > 0:
            print(f"[V2.5 s{seed} SMOKE] MAE ckpt missing, proceeding with random init", flush=True)
        else:
            raise FileNotFoundError(f"Missing {MAE_CKPT}; sync from arasayang first!")

    opt = schedulefree.AdamWScheduleFree(
        model.parameters(), lr=1e-3, warmup_steps=max(1, int(0.05 * total_stage1_iters)), weight_decay=1e-4
    )
    opt.train()

    # Load frozen Super-Teacher (prefer 128^3 fine-tuned, fallback to Week 9 96^3)
    teacher = build_super_teacher(ds=True).cuda().eval()
    t_path = TEACHER_128_CKPT if os.path.exists(TEACHER_128_CKPT) else TEACHER_96_CKPT
    if os.path.exists(t_path):
        teacher.load_state_dict(torch.load(t_path, map_location="cuda", weights_only=True))
        print(f"[V2.5 s{seed}] Super-Teacher: {t_path}", flush=True)
    elif n_val > 0:
        print(f"[V2.5 s{seed} SMOKE] Random teacher", flush=True)
    else:
        raise FileNotFoundError(f"Missing teacher ckpt ({TEACHER_128_CKPT} / {TEACHER_96_CKPT})")
    teacher.requires_grad_(False)
    t_feats = {}
    t_hooks = [
        teacher.bottleneck.register_forward_hook(lambda m, i, o: t_feats.__setitem__("bot", o.float())),
        teacher.upsamples[-1].register_forward_hook(lambda m, i, o: t_feats.__setitem__("dec", o.float())),
    ]

    # Load frozen Multi-Subset Pseudo-T1c
    if os.path.exists(PSEUDO_MULTI_CKPT):
        pck = torch.load(PSEUDO_MULTI_CKPT, map_location="cuda", weights_only=False)
        pseudo_model = build_pseudo_t1c_multi(filters=pck.get("filters", (24, 48, 96, 192, 256))).cuda().eval()
        pseudo_model.load_state_dict(pck["state_dict"])
    elif n_val > 0:
        pseudo_model = build_pseudo_t1c_multi().cuda().eval()
    else:
        raise FileNotFoundError(f"Missing {PSEUDO_MULTI_CKPT}; sync from arasayang first!")
    pseudo_model.requires_grad_(False)

    os.makedirs("/out/ckpt/w10", exist_ok=True)
    os.makedirs("/out/runs/w10", exist_ok=True)
    start_step, history, prev_sec = 0, [], 0.0
    if resume_step > 0:
        rpath = f"/out/ckpt/w10/romebrats__V25__s1__seed{seed}__step{resume_step}.pt"
        assert os.path.exists(rpath), f"Missing resume checkpoint: {rpath}"
        st = torch.load(rpath, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        rng.bit_generator.state = st["numpy_rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda_rng"]])
        start_step, history, prev_sec = int(st["step"]), st["history"], float(st["train_sec"])
        print(f"[V2.5 s{seed}] Resumed Stage 1 step {start_step} -> {target_step}", flush=True)

    def seg_loss(logits, yb, w):
        t = F.one_hot(yb, 4).movedim(-1, 1).float()
        p = logits.softmax(1)
        vw = w.gather(1, yb.flatten(1)).view_as(yb)
        ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1)
        dice = 1.0 - (2.0 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
        return (ce + (dice * w).sum(1) / w.sum(1)).mean()

    t0 = time.time()
    t_fit = t0
    for it in range(start_step, target_step):
        model.train()
        opt.zero_grad(set_to_none=True)

        x_full, yb = _sample_patch_batch(xs, ys, wt_list, rng, crop=crop, bs=bs)
        x_drop, avail = _drop_modalities(x_full)
        use_p = torch.rand(1).item() >= pseudo_drop_p
        x_in, lv_in = apply_pseudo_t1c_multi(x_drop, avail, pseudo_model if use_p else None)

        # Calibrated w_ET=1.5 & protected w_NCR=2.0 ramped over first half of Stage 1
        frac = min(1.0, it / max(1.0, 0.5 * total_stage1_iters))
        w = torch.ones(bs, 4, device="cuda")
        off = avail[:, 1] < 0.5
        w[off, 3] = 1.0 + (w_et_max - 1.0) * frac
        w[off, 1] = 1.0 + (w_ncr_max - 1.0) * frac

        with torch.autocast("cuda", dtype=torch.bfloat16):
            aux = model(x_in.contiguous(), avail=avail, pseudo_lv=lv_in, return_aux=True, pure_rfm=True)

        logits = aux["logits"]
        l_main = seg_loss(logits, yb, w)
        l_rfm = seg_loss(aux["logits_rfm"], yb, w)
        l_uni = seg_loss(aux["logits_uni"], yb, w)
        if aux["ds_rfm"]:
            l_rfm = (l_rfm + sum(0.5 ** (h + 1) * seg_loss(d.float(), yb, w) for h, d in enumerate(aux["ds_rfm"]))) / 1.75
        if aux["ds_uni"]:
            l_uni = (l_uni + sum(0.5 ** (h + 1) * seg_loss(d.float(), yb, w) for h, d in enumerate(aux["ds_uni"]))) / 1.75
        loss = l_main + 0.25 * (l_rfm + l_uni)

        t_feats.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t_out = teacher(x_full.contiguous())
        t_logit = (t_out[:, 0] if t_out.dim() == 6 else t_out).float()
        t_logp = torch.log_softmax(t_logit / 2.0, dim=1)
        s_logp = torch.log_softmax(logits / 2.0, dim=1)
        tp = t_logit.softmax(1)
        kl = (t_logp.exp() * (t_logp - s_logp)).sum(1)
        amb = 2.0 * torch.minimum(tp[:, 1], tp[:, 3])
        kl_w = (1.0 + (w[:, 3] - 1.0)[:, None, None, None] * tp[:, 3]) * (1.0 + 2.0 * amb * off.float()[:, None, None, None])
        loss = loss + (kl * kl_w).mean() * 4.0
        if off.any():
            loss = loss + 0.15 * (
                prototype_kd_loss(aux["bot_proj"][off], t_feats["bot"][off], yb[off])
                + prototype_kd_loss(aux["dec_proj"][off], t_feats["dec"][off], yb[off])
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == start_step + 4 and (target_step - start_step) > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 250 == 0 or it + 1 == target_step:
            rec = {"iter": it + 1, "loss": float(loss.detach()), "main": float(l_main.detach())}
            history.append(rec)
            print(f"[V2.5 S1 s{seed}]", rec, flush=True)

    total_sec = prev_sec + (time.time() - t0)
    done = target_step - start_step
    sec_per_it = (time.time() - t_fit) / max(done - 5 if done > 5 else done, 1)
    for h in t_hooks:
        h.remove()

    # Save exact resumable state BEFORE opt.eval()
    ckpt_resume = f"/out/ckpt/w10/romebrats__V25__s1__seed{seed}__step{target_step}.pt"
    torch.save({
        "step": target_step, "model": model.state_dict(), "optimizer": opt.state_dict(),
        "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(), "history": history, "train_sec": total_sec,
    }, ckpt_resume)

    # Save eval (Schedule-Free averaged) weights + run fast KP val gate
    opt.eval()
    model.eval()
    ckpt_eval = f"/out/ckpt/w10/romebrats__V25__s1_eval__seed{seed}__step{target_step}.pt"
    torch.save(model.state_dict(), ckpt_eval)
    val_gate = eval_val_gate(model, pseudo_model, crop=crop, n_val=n_val)

    out = {
        "stage": "stage1_96", "seed": seed, "step": target_step, "n_params": n_params,
        "w_et_max": w_et_max, "w_ncr_max": w_ncr_max, "sec_per_it": sec_per_it,
        "train_sec": total_sec, "val_gate": val_gate, "ckpt_resume": ckpt_resume, "ckpt_eval": ckpt_eval,
    }
    with open(f"/out/runs/w10/romebrats__V25__s1__seed{seed}__step{target_step}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[V2.5 S1 s{seed} @{target_step}] val_obj={val_gate['val_obj_raw']*100:.2f}% "
          f"S2_ET={val_gate['val_s2']['ET']*100:.2f}% S2_NCR={val_gate['val_s2']['NCR']*100:.2f}% "
          f"Full={val_gate['val_full']['ET']*100:.2f}% 2mod={val_gate['val_2mod_et']} "
          f"GLI_vr={val_gate['val_s2'].get('GLI_vol_ratio', float('nan')):.2f}x", flush=True)
    return out


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=5 * 3600)
def train_v25_stage2_128(
    seed: int = 0,
    s1_step: int = 12000,
    extra_iters: int = 4000,
    w_et: float = 1.5,
    w_ncr: float = 2.0,
    pseudo_drop_p: float = 0.40,
    n_val: int = 0,
):
    """Stage 2 (128^3 fine-tune, BS=1 x grad_accum=2 -> eff BS=2, lr=3e-4): refines tiny lesions & global context."""
    import sys
    sys.path.insert(0, "/app")
    from pretrain_w10 import build_pseudo_t1c_multi
    from romebrats_w9 import build_romebrats, build_super_teacher, load_kp_split, prototype_kd_loss
    import numpy as np
    import schedulefree
    import torch
    import torch.nn.functional as F

    crop, micro_bs, grad_accum = 128, 1, 2
    vol.reload()
    torch.manual_seed(1000 + seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(1000 + seed)

    xs, ys, _ = load_kp_split("train")
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]

    model = build_romebrats(ds=True).cuda()
    s1_eval = f"/out/ckpt/w10/romebrats__V25__s1_eval__seed{seed}__step{s1_step}.pt"
    assert os.path.exists(s1_eval), f"Missing Stage 1 eval ckpt: {s1_eval}"
    model.load_state_dict(torch.load(s1_eval, map_location="cuda", weights_only=True))
    print(f"[V2.5 S2-128 s{seed}] Loaded Stage 1 EMA weights from {s1_eval}", flush=True)

    opt = schedulefree.AdamWScheduleFree(
        model.parameters(), lr=3e-4, warmup_steps=max(1, int(0.05 * extra_iters)), weight_decay=1e-4
    )
    opt.train()

    teacher = build_super_teacher(ds=True).cuda().eval()
    t_path = TEACHER_128_CKPT if os.path.exists(TEACHER_128_CKPT) else TEACHER_96_CKPT
    if os.path.exists(t_path):
        teacher.load_state_dict(torch.load(t_path, map_location="cuda", weights_only=True))
    elif n_val == 0:
        raise FileNotFoundError(f"Missing teacher ckpt: {t_path}")
    teacher.requires_grad_(False)
    t_feats = {}
    t_hooks = [
        teacher.bottleneck.register_forward_hook(lambda m, i, o: t_feats.__setitem__("bot", o.float())),
        teacher.upsamples[-1].register_forward_hook(lambda m, i, o: t_feats.__setitem__("dec", o.float())),
    ]

    if os.path.exists(PSEUDO_MULTI_CKPT):
        pck = torch.load(PSEUDO_MULTI_CKPT, map_location="cuda", weights_only=False)
        pseudo_model = build_pseudo_t1c_multi(filters=pck.get("filters", (24, 48, 96, 192, 256))).cuda().eval()
        pseudo_model.load_state_dict(pck["state_dict"])
    elif n_val > 0:
        pseudo_model = build_pseudo_t1c_multi().cuda().eval()
    else:
        raise FileNotFoundError(f"Missing {PSEUDO_MULTI_CKPT}")
    pseudo_model.requires_grad_(False)

    def seg_loss(logits, yb, w):
        t = F.one_hot(yb, 4).movedim(-1, 1).float()
        p = logits.softmax(1)
        vw = w.gather(1, yb.flatten(1)).view_as(yb)
        ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1)
        dice = 1.0 - (2.0 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
        return (ce + (dice * w).sum(1) / w.sum(1)).mean()

    history = []
    t0 = time.time()
    t_fit = t0
    for it in range(extra_iters):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            x_full, yb = _sample_patch_batch(xs, ys, wt_list, rng, crop=crop, bs=micro_bs)
            x_drop, avail = _drop_modalities(x_full)
            use_p = torch.rand(1).item() >= pseudo_drop_p
            x_in, lv_in = apply_pseudo_t1c_multi(x_drop, avail, pseudo_model if use_p else None)

            w = torch.ones(micro_bs, 4, device="cuda")
            off = avail[:, 1] < 0.5
            w[off, 3] = w_et
            w[off, 1] = w_ncr

            with torch.autocast("cuda", dtype=torch.bfloat16):
                aux = model(x_in.contiguous(), avail=avail, pseudo_lv=lv_in, return_aux=True, pure_rfm=True)

            logits = aux["logits"]
            l_main = seg_loss(logits, yb, w)
            l_rfm = seg_loss(aux["logits_rfm"], yb, w)
            l_uni = seg_loss(aux["logits_uni"], yb, w)
            if aux["ds_rfm"]:
                l_rfm = (l_rfm + sum(0.5 ** (h + 1) * seg_loss(d.float(), yb, w) for h, d in enumerate(aux["ds_rfm"]))) / 1.75
            if aux["ds_uni"]:
                l_uni = (l_uni + sum(0.5 ** (h + 1) * seg_loss(d.float(), yb, w) for h, d in enumerate(aux["ds_uni"]))) / 1.75
            loss = l_main + 0.25 * (l_rfm + l_uni)

            t_feats.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_out = teacher(x_full.contiguous())
            t_logit = (t_out[:, 0] if t_out.dim() == 6 else t_out).float()
            t_logp = torch.log_softmax(t_logit / 2.0, dim=1)
            s_logp = torch.log_softmax(logits / 2.0, dim=1)
            tp = t_logit.softmax(1)
            kl = (t_logp.exp() * (t_logp - s_logp)).sum(1)
            amb = 2.0 * torch.minimum(tp[:, 1], tp[:, 3])
            kl_w = (1.0 + (w[:, 3] - 1.0)[:, None, None, None] * tp[:, 3]) * (1.0 + 2.0 * amb * off.float()[:, None, None, None])
            loss = loss + (kl * kl_w).mean() * 4.0
            if off.any():
                loss = loss + 0.15 * (
                    prototype_kd_loss(aux["bot_proj"][off], t_feats["bot"][off], yb[off])
                    + prototype_kd_loss(aux["dec_proj"][off], t_feats["dec"][off], yb[off])
                )
            (loss / grad_accum).backward()
            loss_val += float(loss.detach()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == 4 and extra_iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 200 == 0 or it + 1 == extra_iters:
            rec = {"iter": it + 1, "loss": loss_val}
            history.append(rec)
            print(f"[V2.5 S2-128 s{seed}]", rec, flush=True)

    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(extra_iters - 5 if extra_iters > 5 else extra_iters, 1)
    for h in t_hooks:
        h.remove()

    opt.eval()
    model.eval()
    final_ckpt = f"/out/ckpt/w10/romebrats__V25__128__seed{seed}.pt"
    torch.save(model.state_dict(), final_ckpt)
    val_gate = eval_val_gate(model, pseudo_model, crop=crop, n_val=n_val)

    out = {
        "stage": "stage2_128", "seed": seed, "s1_step": s1_step, "extra_iters": extra_iters,
        "crop": crop, "sec_per_it": sec_per_it, "train_sec": train_sec,
        "val_gate": val_gate, "ckpt": final_ckpt,
    }
    with open(f"/out/runs/w10/romebrats__V25__128__seed{seed}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[V2.5 S2-128 s{seed} DONE] train={train_sec/60:.1f}m val_obj={val_gate['val_obj_raw']*100:.2f}% "
          f"S2_ET={val_gate['val_s2']['ET']*100:.2f}% S2_NCR={val_gate['val_s2']['NCR']*100:.2f}% "
          f"Full={val_gate['val_full']['ET']*100:.2f}%", flush=True)
    return out


@app.function(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/out": vol}, timeout=5 * 3600)
def train_fair_baseline(
    arch: str = "m3ae",
    seed: int = 0,
    s1_iters: int = 12000,
    s2_iters: int = 4000,
    n_val: int = 0,
):
    """Fair apples-to-apples scaled baseline (1-seed M3AE or RFNet+wNCR at identical 12k 96^3 + 4k 128^3)."""
    import sys
    sys.path.insert(0, "/app")
    from pipeline3d import build_model
    from romebrats_w9 import load_kp_split, region_dice
    import numpy as np
    import schedulefree
    import torch
    import torch.nn.functional as F
    from monai.inferers import sliding_window_inference

    assert arch in ("m3ae", "rfnet3d"), f"Unsupported baseline arch: {arch}"
    vol.reload()
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)

    xs, ys, _ = load_kp_split("train")
    wt_list = [np.argwhere(y > 0)[::50] for y in ys]

    model = build_model(arch, ds=True).cuda()
    n_params = sum(p.numel() for p in model.parameters())

    def seg_loss(logits, yb, w):
        t = F.one_hot(yb, 4).movedim(-1, 1).float()
        p = logits.softmax(1)
        vw = w.gather(1, yb.flatten(1)).view_as(yb)
        ce = (F.cross_entropy(logits, yb, reduction="none") * vw).flatten(1).sum(1) / vw.flatten(1).sum(1)
        dice = 1.0 - (2.0 * (p * t).sum((2, 3, 4)) + 1e-5) / ((p + t).sum((2, 3, 4)) + 1e-5)
        return (ce + (dice * w).sum(1) / w.sum(1)).mean()

    def run_phase(iters, crop, lr, bs, grad_accum, is_s2):
        opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=lr, warmup_steps=max(1, int(0.05 * iters)), weight_decay=1e-4)
        opt.train()
        t0 = time.time()
        for it in range(iters):
            model.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                x_full, yb = _sample_patch_batch(xs, ys, wt_list, rng, crop=crop, bs=bs)
                x_drop, avail = _drop_modalities(x_full)
                frac = 1.0 if is_s2 else min(1.0, it / max(1.0, 0.5 * iters))
                w = torch.ones(bs, 4, device="cuda")
                off = avail[:, 1] < 0.5
                w[off, 3] = 1.0 + 1.0 * frac
                w[off, 1] = 1.0 + 1.0 * frac  # wNCR protection
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x_drop.contiguous())
                    with torch.no_grad():
                        t_out = model(x_full.contiguous())
                raw_main = (out[:, 0] if out.dim() == 6 else out).float()
                logit = raw_main[:, :4]
                t_logit = (t_out[:, 0] if t_out.dim() == 6 else t_out).float()[:, :4]
                loss = seg_loss(logit, yb, w)
                if raw_main.shape[1] == 8:  # M3AE modality reconstruction auxiliary loss
                    loss = loss + 0.2 * F.l1_loss(raw_main[:, 4:], x_full)
                if out.dim() == 6:
                    loss = (loss + sum(0.5 ** h * seg_loss(out[:, h, :4].float(), yb, w) for h in range(1, out.shape[1]))) / sum(
                        0.5 ** h for h in range(out.shape[1])
                    )
                t_logp = torch.log_softmax(t_logit / 2.0, dim=1)
                s_logp = torch.log_softmax(logit / 2.0, dim=1)
                tp = t_logit.softmax(1)
                kl = (t_logp.exp() * (t_logp - s_logp)).sum(1)
                kl_w = 1.0 + (w[:, 3] - 1.0)[:, None, None, None] * tp[:, 3]
                loss = loss + (kl * kl_w).mean() * 4.0
                (loss / grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step()
            if (it + 1) % 500 == 0 or it + 1 == iters:
                print(f"[Baseline {arch} {'128' if is_s2 else '96'} s{seed}] it={it+1}/{iters} loss={float(loss.detach()):.4f}", flush=True)
        opt.eval()
        return time.time() - t0

    sec1 = run_phase(s1_iters, crop=96, lr=1e-3, bs=2, grad_accum=1, is_s2=False)
    sec2 = run_phase(s2_iters, crop=128, lr=3e-4, bs=1, grad_accum=2, is_s2=True)

    model.eval()
    os.makedirs("/out/ckpt/w10", exist_ok=True)
    os.makedirs("/out/runs/w10", exist_ok=True)
    ckpt = f"/out/ckpt/w10/{arch}__w10_16k__seed{seed}.pt"
    torch.save(model.state_dict(), ckpt)

    # Fast KP val check (Full + S2)
    xv, yv, _ = load_kp_split("val", n=n_val)
    val_s2, val_full = [], []
    for x, y in zip(xv, yv):
        for s, bucket in ((FULL_SUBSET, val_full), (S2_SUBSET, val_s2)):
            keep = torch.zeros(1, 4, device="cuda")
            keep[:, list(s)] = 1.0
            xt = torch.from_numpy(x).cuda().float()[None] * keep[:, :, None, None, None]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = sliding_window_inference(xt, (128, 128, 128), 2, lambda p: model(p)[:, :4], overlap=0.25, mode="gaussian").float()
            bucket.append(region_dice(lg[0].argmax(0).cpu().numpy(), y))

    out = {
        "arch": arch, "seed": seed, "s1_iters": s1_iters, "s2_iters": s2_iters, "n_params": n_params,
        "train_sec": sec1 + sec2, "ckpt": ckpt,
        "val_full_et": float(np.nanmean([r["ET"] for r in val_full])),
        "val_s2_et": float(np.nanmean([r["ET"] for r in val_s2])),
        "val_s2_ncr": float(np.nanmean([r["NCR"] for r in val_s2])),
    }
    with open(f"/out/runs/w10/{arch}__w10_16k__seed{seed}.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    print(f"[Baseline {arch} DONE] train={(sec1+sec2)/60:.1f}m val_full={out['val_full_et']*100:.2f}% val_s2={out['val_s2_et']*100:.2f}%", flush=True)
    return out


@app.local_entrypoint()
def main(
    smoke: bool = False,
    gate_seed0: bool = False,
    stage1_scale: bool = False,
    resume_remaining: bool = False,
    scale_all: bool = False,
    baselines: bool = False,
    stage2_only: bool = False,
    seeds: str = "0,1,2",
):
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    if smoke:
        print("Running 10-iter Stage 1 + bit-exact resume + Stage 2 smoke test for V2.5...", flush=True)
        r1 = train_v25_stage1.remote(seed=0, target_step=10, total_stage1_iters=20, n_val=3)
        r1b = train_v25_stage1.remote(seed=0, target_step=14, total_stage1_iters=20, resume_step=10, n_val=3)
        r2 = train_v25_stage2_128.remote(seed=0, s1_step=14, extra_iters=6, n_val=3)
        print("Stage 1 (0->10):", r1["val_gate"]["val_s2"])
        print("Stage 1 resume (10->14):", r1b["val_gate"]["val_s2"])
        print("Stage 2 (128^3):", r2["val_gate"]["val_s2"])
        return
    if gate_seed0:
        h = train_v25_stage1.spawn(seed=0, target_step=8000, total_stage1_iters=12000, resume_step=0)
        print(f"Spawned Seed 0 Kill-Gate (0->8k): {h.object_id}")
        return
    if stage1_scale:
        h0 = train_v25_stage1.spawn(seed=0, target_step=12000, total_stage1_iters=12000, resume_step=8000)
        h1 = train_v25_stage1.spawn(seed=1, target_step=12000, total_stage1_iters=12000, resume_step=0)
        h2 = train_v25_stage1.spawn(seed=2, target_step=12000, total_stage1_iters=12000, resume_step=0)
        print(f"Spawned Stage 1 detached (96^3 -> 12k): s0={h0.object_id}, s1={h1.object_id}, s2={h2.object_id}")
        return
    if resume_remaining:
        # Resume remaining jobs after s0_12k & m3ae completed: s0_128 + s1_12k + s2_12k + rfnet3d_16k
        hs0 = train_v25_stage2_128.spawn(seed=0, s1_step=12000, extra_iters=4000)
        hs1 = train_v25_stage1.spawn(seed=1, target_step=12000, total_stage1_iters=12000, resume_step=0)
        hs2 = train_v25_stage1.spawn(seed=2, target_step=12000, total_stage1_iters=12000, resume_step=0)
        hrf = train_fair_baseline.spawn(arch="rfnet3d", seed=0, s1_iters=12000, s2_iters=4000)
        print(f"Spawned Remaining: s0_128={hs0.object_id}, s1_12k={hs1.object_id}, s2_12k={hs2.object_id}, rfnet3d={hrf.object_id}")
        return
    if scale_all:
        h0 = train_v25_stage1.spawn(seed=0, target_step=12000, total_stage1_iters=12000, resume_step=8000)
        h1 = train_v25_stage1.spawn(seed=1, target_step=12000, total_stage1_iters=12000, resume_step=0)
        h2 = train_v25_stage1.spawn(seed=2, target_step=12000, total_stage1_iters=12000, resume_step=0)
        print(f"Spawned Stage 1 (96^3 -> 12k): s0={h0.object_id}, s1={h1.object_id}, s2={h2.object_id}", flush=True)
        h0.get(); h1.get(); h2.get()
        g = [train_v25_stage2_128.spawn(seed=s, s1_step=12000, extra_iters=4000) for s in (0, 1, 2)]
        print("Spawned Stage 2 (128^3 +4k):", [x.object_id for x in g], flush=True)
        for x in g:
            x.get()
        return
    if stage2_only:
        g = [train_v25_stage2_128.spawn(seed=s, s1_step=12000, extra_iters=4000) for s in seed_list]
        print("Spawned Stage 2 (128^3 +4k):", [x.object_id for x in g])
        return
    if baselines:
        hm = train_fair_baseline.spawn(arch="m3ae", seed=0, s1_iters=12000, s2_iters=4000)
        hr = train_fair_baseline.spawn(arch="rfnet3d", seed=0, s1_iters=12000, s2_iters=4000)
        print(f"Spawned Fair Scaled Baselines: m3ae={hm.object_id}, rfnet3d={hr.object_id}")
        return
    print("Pass --smoke, --gate-seed0, --stage1-scale, --stage2-only, --scale-all, or --baselines (with --detach).")
