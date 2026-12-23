"""Local RTX 5090 Runner for Stage 1 (Task-Driven Pseudo-T1c 128^3) & Stage 2 (RoME-BraTS V3).

Designed to run detached on pc-mci (D:\\fasel) with zero Modal dependency, strict 0% test leakage,
a configurable V3 GPU memory cap, and resumable checkpoints.

Usage:
  python src/train_v3_local.py --job smoke
  python src/train_v3_local.py --job task_pseudo --iters 4000
  python src/train_v3_local.py --job v3_full --seed 0 --s1-iters 16000 --s2-iters 8000
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import schedulefree
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference

from v3_core import (
    FULL_SUBSET,
    MODS,
    NO_T1C_PROBS,
    NO_T1C_SUBSETS,
    S2_SUBSET,
    VAL_EXTRA_SUBSETS,
    LocalKPVolumeStore,
    apply_pseudo_t1c_multi,
    augment_3d_gpu,
    build_pseudo_t1c_multi,
    build_romebrats_v3,
    build_super_teacher,
    drop_modalities_pair,
    grad3d_l1,
    hybrid_seg_loss,
    prototype_kd_loss,
    region_dice,
    ssim3d_loss,
)


def load_teacher(ckpt_path):
    teacher = build_super_teacher(ds=True).cuda().eval()
    teacher.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True))
    teacher.requires_grad_(False)
    return teacher


def load_pseudo(ckpt_path):
    pck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    model = build_pseudo_t1c_multi(filters=pck.get("filters", (24, 48, 96, 192, 256))).cuda().eval()
    model.load_state_dict(pck["state_dict"])
    model.requires_grad_(False)
    return model


def eval_pseudo_downstream(pseudo_model, teacher, val_store, crop=128):
    """Evaluate Pseudo-T1c strictly on KP val: MAE, calibration corr, AND downstream Teacher S2 ET Dice!"""
    idx_map = {0: 0, 2: 1, 3: 2}
    eval_subs = {"t1n+t2w+t2f": (0, 2, 3), "t2w+t2f": (2, 3), "t1n+t2f": (0, 3), "t2f": (3,)}
    sw_bs = 2 if crop >= 128 else 4
    out = {}

    for sname, sub in eval_subs.items():
        m3 = torch.zeros(1, 3, device="cuda")
        for m in sub:
            m3[0, idx_map[m]] = 1.0
        rows = []
        for idx in range(len(val_store)):
            x, y = val_store.get(idx)
            xt = torch.from_numpy(x).cuda().float()[None]
            brain = (xt.abs().amax(1, keepdim=True) > 0).float()
            mm = m3[:, :, None, None, None].expand(-1, -1, xt.shape[2], xt.shape[3], xt.shape[4])
            xin = torch.cat([xt[:, [0, 2, 3]] * mm, mm * brain], dim=1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred = sliding_window_inference(xin, (crop,) * 3, sw_bs, pseudo_model, overlap=0.25, mode="gaussian").float()
            mu = pred[:, 0:1] * brain
            sig = torch.exp(0.5 * pred[:, 1:2].clamp(-4.0, 4.0))

            mu_np = mu[0, 0].cpu().numpy()
            sig_np = sig[0, 0].cpu().numpy()
            gt_np = x[1].astype(np.float32)
            bm = brain[0, 0].cpu().numpy() > 0
            et = y == 3
            err = np.abs(mu_np - gt_np)
            corr = float(np.corrcoef(sig_np[bm].ravel(), err[bm].ravel())[0, 1]) if bm.sum() > 10 else float("nan")
            rec = {
                "mae_brain": float(err[bm].mean()),
                "mae_et": float(err[et].mean()) if et.any() else float("nan"),
                "sig_err_corr": corr,
            }

            # Downstream clinical utility check on S2: feed (T1n, mu_T1c, T2w, T2f) into Frozen Super-Teacher!
            if sname == "t1n+t2w+t2f":
                x_syn = xt.clone()
                x_syn[:, 1:2] = mu
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_lg = sliding_window_inference(x_syn, (crop,) * 3, sw_bs, teacher, overlap=0.25, mode="gaussian").float()
                t_seg = t_lg[0].argmax(0).cpu().numpy()
                rd = region_dice(t_seg, y)
                rec["teacher_et"] = rd["ET"]
                rec["teacher_ncr"] = rd["NCR"]
                rec["teacher_tc"] = rd["TC"]
            rows.append(rec)

        out[sname] = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    return out


def run_task_pseudo_t1c(args):
    """Stage 1: Task-Driven Perceptual Heteroscedastic Pseudo-T1c fine-tune at 128^3 with Val-Guard."""
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(args.seed)

    # Hard VRAM cap (50% of 31.8GB = 15.9GB) so Windows WDDM commit never exhausts
    torch.cuda.set_per_process_memory_fraction(0.50)
    tr_store = LocalKPVolumeStore(args.csv, args.prep_dir, "train", max_cache=16, limit=args.limit_train)
    va_store = LocalKPVolumeStore(args.csv, args.prep_dir, "val", max_cache=16, limit=args.limit_val)
    print(f"[{args.tag} s{args.seed}] Data mode: {'mmap_npy (zero-RAM)' if tr_store.use_mmap else 'npz_lru'}", flush=True)

    teacher = load_teacher(args.teacher_ckpt)
    t_feats = {}
    t_hooks = [
        teacher.bottleneck.register_forward_hook(lambda m, i, o: t_feats.__setitem__("bot", o.float())),
        teacher.upsamples[-1].register_forward_hook(lambda m, i, o: t_feats.__setitem__("dec", o.float())),
    ]

    # Baseline check before fine-tuning (strict Val-Guard)
    pck = torch.load(args.pseudo_init_ckpt, map_location="cuda", weights_only=False)
    model = build_pseudo_t1c_multi(filters=pck.get("filters", (24, 48, 96, 192, 256))).cuda()
    model.load_state_dict(pck["state_dict"])
    model.eval()
    base_val = eval_pseudo_downstream(model, teacher, va_store, crop=128)
    print(f"[Task-Pseudo BASE val] S2 teacher_et={base_val['t1n+t2w+t2f']['teacher_et']*100:.2f}% "
          f"mae_et={base_val['t1n+t2w+t2f']['mae_et']:.4f} corr={base_val['t1n+t2w+t2f']['sig_err_corr']:.3f}", flush=True)

    opt = schedulefree.AdamWScheduleFree(
        model.parameters(), lr=args.pseudo_lr, warmup_steps=max(1, int(0.08 * args.iters)), weight_decay=1e-4
    )
    opt.train()
    idx_map = {0: 0, 2: 1, 3: 2}
    crop, micro_bs, grad_accum = 128, 1, 2
    history = []
    t0 = time.time()
    t_fit = t0

    for it in range(args.iters):
        model.train()
        opt.zero_grad(set_to_none=True)
        acc_loss, acc_perc, acc_kl = 0.0, 0.0, 0.0

        for _ in range(grad_accum):
            xb, yb = tr_store.sample_batch(rng, crop=crop, bs=micro_bs, balanced=True, et_prob=0.25, wt_prob=0.60)
            xb, yb = augment_3d_gpu(xb, yb, full_aug=True)
            brain = (xb.abs().amax(1, keepdim=True) > 1e-4).float()
            x_non = xb[:, [0, 2, 3]]
            t1c = xb[:, 1:2]

            mask3 = torch.zeros(micro_bs, 3, device="cuda")
            for b in range(micro_bs):
                sub = NO_T1C_SUBSETS[int(rng.choice(len(NO_T1C_SUBSETS), p=NO_T1C_PROBS))]
                for m in sub:
                    mask3[b, idx_map[m]] = 1.0
            m_map = mask3[:, :, None, None, None].expand(-1, -1, crop, crop, crop)
            x_in = torch.cat([x_non * m_map * brain, m_map * brain], dim=1)

            w = torch.full_like(t1c, 0.05)
            w = torch.where(brain > 0, torch.ones_like(w), w)
            w = torch.where(yb[:, None] > 0, torch.full_like(w, 5.0), w)
            w = torch.where(yb[:, None] == 3, torch.full_like(w, 10.0), w)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x_in)
            mu = out[:, 0:1].float() * brain
            lv = out[:, 1:2].float().clamp(-4.0, 4.0)

            l1 = (w * (t1c - mu).abs()).sum() / w.sum().clamp(min=1.0)
            nll = 0.5 * (w * (torch.exp(-lv) * (t1c - mu) ** 2 + lv)).sum() / w.sum().clamp(min=1.0)
            g_loss = grad3d_l1(mu, t1c, w)
            s_loss = ssim3d_loss(mu, t1c, (yb[:, None] > 0).float() + 0.1 * brain)

            # Task-Driven Perceptual Loss via Frozen 4-Seq Super-Teacher
            t_feats.clear()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_real_out = teacher(xb.contiguous())
            t_real_lg = (t_real_out[:, 0] if t_real_out.dim() == 6 else t_real_out).float()
            t_real_bot = t_feats["bot"].detach()
            t_real_dec = t_feats["dec"].detach()

            x_syn = torch.cat([xb[:, 0:1], mu, xb[:, 2:4]], dim=1)
            t_feats.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t_syn_out = teacher(x_syn.contiguous())
            t_syn_lg = (t_syn_out[:, 0] if t_syn_out.dim() == 6 else t_syn_out).float()

            # Perceptual feature cosine + tumor-weighted L1
            p_bot = 1.0 - F.cosine_similarity(t_feats["bot"], t_real_bot, dim=1).mean()
            p_dec = (w * (t_feats["dec"] - t_real_dec).abs().mean(1, keepdim=True)).sum() / w.sum().clamp(min=1.0)
            perc_loss = p_bot + 0.5 * p_dec

            # Task segmentation consistency KL focused on ET & NCR
            tp = t_real_lg.softmax(1)
            t_logp = torch.log_softmax(t_real_lg / 2.0, dim=1)
            s_logp = torch.log_softmax(t_syn_lg / 2.0, dim=1)
            kl_map = (t_logp.exp() * (t_logp - s_logp)).sum(1)
            kl_w = 1.0 + 4.0 * tp[:, 3] + 2.0 * tp[:, 1]
            kl_loss = (kl_map * kl_w).mean() * 4.0

            loss = (l1 + 0.25 * nll + 0.5 * g_loss + 0.25 * s_loss + 0.35 * perc_loss + 0.30 * kl_loss) / grad_accum
            loss.backward()
            acc_loss += float(loss.detach())
            acc_perc += float(perc_loss.detach()) / grad_accum
            acc_kl += float(kl_loss.detach()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == 4 and args.iters > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
        if (it + 1) % 200 == 0 or it + 1 == args.iters:
            rec = {"iter": it + 1, "loss": round(acc_loss, 4), "perc": round(acc_perc, 4), "kl": round(acc_kl, 4)}
            history.append(rec)
            print("[Task-Pseudo]", rec, flush=True)

    train_sec = time.time() - t0
    sec_per_it = (time.time() - t_fit) / max(args.iters - 5 if args.iters > 5 else args.iters, 1)
    opt.eval()
    model.eval()
    new_val = eval_pseudo_downstream(model, teacher, va_store, crop=128)
    for h in t_hooks:
        h.remove()

    base_et = base_val["t1n+t2w+t2f"]["teacher_et"]
    new_et = new_val["t1n+t2w+t2f"]["teacher_et"]
    promoted = bool(new_et >= base_et)
    print(f"[Task-Pseudo DONE] sec/it={sec_per_it:.3f}s train={train_sec/60:.1f}m | "
          f"Teacher S2 ET: {base_et*100:.2f}% -> {new_et*100:.2f}% | promoted={promoted}", flush=True)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.runs_dir, exist_ok=True)
    out_ckpt = os.path.join(args.ckpt_dir, f"pseudo_t1c_task_v3{'_smoke' if args.limit_train else ''}.pt")
    torch.save({
        "state_dict": model.state_dict(), "filters": [24, 48, 96, 192, 256], "in_channels": 6,
        "iters": args.iters, "seed": args.seed, "base_val": base_val, "new_val": new_val, "promoted": promoted,
    }, out_ckpt)
    with open(os.path.join(args.runs_dir, f"pseudo_t1c_task_v3{'_smoke' if args.limit_train else ''}.json"), "w") as f:
        json.dump({
            "job": "task_pseudo_v3", "iters": args.iters, "sec_per_it": sec_per_it, "train_sec": train_sec,
            "base_val": base_val, "new_val": new_val, "promoted": promoted, "ckpt": out_ckpt, "history": history,
        }, f, indent=2)
    return out_ckpt, promoted


def eval_val_gate_v3(model, pseudo_model, val_store, crop=128, pure_rfm=True):
    """Strict KP val-only gate check (Full, S2, 2-mod no-T1c, GLI VolRatio) -> 0% test leakage."""
    sw_bs = 2 if crop >= 128 else 4

    def infer_sub(x, s):
        keep = torch.zeros(1, 4, device="cuda")
        keep[:, list(s)] = 1.0
        xt = torch.from_numpy(np.array(x, dtype=np.float32)).cuda()[None] * keep[:, :, None, None, None]

        def pred_fn(patch):
            av = keep.expand(len(patch), -1)
            pin, lv = apply_pseudo_t1c_multi(patch, av, pseudo_model)
            return model(pin, avail=av, pseudo_lv=lv, return_aux=False, pure_rfm=pure_rfm)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = sliding_window_inference(xt, (crop,) * 3, sw_bs, pred_fn, overlap=0.25, mode="gaussian").float()
        return lg[0].argmax(0).cpu().numpy()

    def run_subset(s):
        rows = []
        for i in range(len(val_store)):
            x, y = val_store.get(i)
            rows.append(region_dice(infer_sub(x, s), y))
        summary = {k: float(np.nanmean([r[k] for r in rows])) for k in ("NCR", "ED", "ET", "TC", "WT", "ET_rec", "ET_prec")}
        gli_rows = [r for r, c in zip(rows, val_store.categories) if c == "GLI"]
        if gli_rows:
            vp = sum(r["ET_vol_pred"] for r in gli_rows)
            vg = sum(r["ET_vol_gt"] for r in gli_rows)
            summary["GLI_vol_ratio"] = float(vp / vg) if vg > 0 else float("nan")
        return summary

    full_d = run_subset(FULL_SUBSET)
    s2_d = run_subset(S2_SUBSET)
    extra_d = {"+".join(MODS[i] for i in s): run_subset(s)["ET"] for s in VAL_EXTRA_SUBSETS}
    val_obj = 0.70 * s2_d["ET"] + 0.15 * s2_d["NCR"] + 0.15 * s2_d["TC"]
    return {"val_obj_raw": float(val_obj), "val_full": full_d, "val_s2": s2_d, "val_2mod_et": extra_d}


def _train_v3_stage(
    model, opt, tr_store, teacher, t_feats, pseudo_model, rng,
    iters, crop, micro_bs, grad_accum, w_et_max, w_ncr_max, ramp_steps,
    region_w, mofe_w, proto_w, pseudo_drop_p, full_aug, pure_rfm, tag,
    resume_path="", save_every=4000, ncr_reg_w=0.0,
):
    start_step, history, prev_sec = 0, [], 0.0
    if resume_path and os.path.exists(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        start_step, history, prev_sec = int(st["step"]), st.get("history", []), float(st.get("train_sec", 0.0))
        if "numpy_rng" in st:
            rng.bit_generator.state = st["numpy_rng"]
            torch.set_rng_state(st["torch_rng"])
            torch.cuda.set_rng_state(st["cuda_rng"])
        else:
            # Old checkpoints lack RNG states. Don't replay the first crops and augmentations.
            resume_seed = torch.initial_seed() + start_step
            rng = np.random.default_rng(resume_seed)
            torch.manual_seed(resume_seed)
            print(f"[{tag}] Legacy checkpoint: new sampling seed {resume_seed}", flush=True)
        del st
        print(f"[{tag}] Resumed from step {start_step}/{iters} ({resume_path})", flush=True)

    t0 = time.time()
    t_fit = t0
    mofe_win_sum, mofe_win_cnt = 0.0, 0

    for it in range(start_step, iters):
        model.train()
        opt.zero_grad(set_to_none=True)
        frac = min(1.0, it / max(1.0, float(ramp_steps))) if ramp_steps > 0 else 1.0
        acc_loss, acc_main, acc_mofe = 0.0, 0.0, 0.0

        do_mofe = (mofe_w > 0.0) and ((it % 4) == 0)

        for _ in range(grad_accum):
            x_full, yb = tr_store.sample_batch(rng, crop=crop, bs=micro_bs, balanced=False, et_prob=0.10, wt_prob=0.55)
            x_full, yb = augment_3d_gpu(x_full, yb, full_aug=full_aug)

            if do_mofe:
                x_drop, avail, x_sup, avail_sup, has_sup = drop_modalities_pair(x_full, p_full=0.30, sample_superset=True)
            else:
                x_drop, avail = drop_modalities_pair(x_full, p_full=0.30, sample_superset=False)
                has_sup = None

            use_p = (pseudo_model is not None) and (torch.rand(1).item() >= pseudo_drop_p)
            x_in, lv_in = apply_pseudo_t1c_multi(x_drop, avail, pseudo_model if use_p else None)

            w = torch.ones(micro_bs, 4, device="cuda")
            off = avail[:, 1] < 0.5
            w[off, 3] = 1.0 + (w_et_max - 1.0) * frac
            w[off, 1] = 1.0 + (w_ncr_max - 1.0) * frac

            with torch.autocast("cuda", dtype=torch.bfloat16):
                aux = model(x_in.contiguous(), avail=avail, pseudo_lv=lv_in, return_aux=True, pure_rfm=pure_rfm)

            logits = aux["logits"]
            l_main = hybrid_seg_loss(logits, yb, w, region_weight=region_w, ncr_reg_w=ncr_reg_w)
            l_rfm = hybrid_seg_loss(aux["logits_rfm"], yb, w, region_weight=region_w, ncr_reg_w=ncr_reg_w)
            l_uni = hybrid_seg_loss(aux["logits_uni"], yb, w, region_weight=region_w, ncr_reg_w=ncr_reg_w)
            if aux["ds_rfm"]:
                l_rfm = (l_rfm + sum(0.5 ** (h + 1) * hybrid_seg_loss(d.float(), yb, w, region_weight=0.0) for h, d in enumerate(aux["ds_rfm"]))) / 1.75
            if aux["ds_uni"]:
                l_uni = (l_uni + sum(0.5 ** (h + 1) * hybrid_seg_loss(d.float(), yb, w, region_weight=0.0) for h, d in enumerate(aux["ds_uni"]))) / 1.75
            loss = l_main + 0.25 * (l_rfm + l_uni)

            # Super-Teacher Margin-Aware Logit KL + Multi-Scale Prototype KD (bot, dec1, dec0)
            if teacher is not None:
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
                if proto_w > 0.0 and off.any():
                    loss = loss + proto_w * (
                        prototype_kd_loss(aux["bot_proj"][off], t_feats["bot"][off], yb[off])
                        + 0.5 * prototype_kd_loss(aux["dec1_proj"][off], t_feats["dec1"][off], yb[off])
                        + prototype_kd_loss(aux["dec_proj"][off], t_feats["dec"][off], yb[off])
                    )

            # Backward primary graph FIRST to free ~50% VRAM before optional MoFe pass (bit-exact gradients)
            logits_ref_det = logits.detach() if (do_mofe and has_sup is not None and has_sup.any()) else None
            (loss / grad_accum).backward()
            acc_loss += float(loss.detach()) / grad_accum
            acc_main += float(l_main.detach()) / grad_accum
            del aux, logits, loss, l_main, l_rfm, l_uni

            # SimMLM-Inspired MoFe Modality Monotonicity Penalty: Loss(superset) <= Loss(subset)
            l_mofe_val = 0.0
            if logits_ref_det is not None:
                with torch.no_grad():
                    l_sub_ref = hybrid_seg_loss(logits_ref_det[has_sup], yb[has_sup], w[has_sup], region_weight=region_w, ncr_reg_w=ncr_reg_w)
                x_sup_in, lv_sup = apply_pseudo_t1c_multi(x_sup[has_sup], avail_sup[has_sup], pseudo_model if use_p else None)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg_sup = model(x_sup_in.contiguous(), avail=avail_sup[has_sup], pseudo_lv=lv_sup, return_aux=False, pure_rfm=pure_rfm)
                l_sup = hybrid_seg_loss(lg_sup.float(), yb[has_sup], w[has_sup], region_weight=region_w, ncr_reg_w=ncr_reg_w)
                l_mofe = F.relu(l_sup - l_sub_ref + 0.01)
                if float(l_mofe.detach()) > 0.0:
                    (mofe_w * l_mofe / grad_accum).backward()
                l_mofe_val = float(l_mofe.detach())
                acc_loss += (mofe_w * l_mofe_val) / grad_accum
                mofe_win_sum += l_mofe_val
                mofe_win_cnt += 1
            acc_mofe += l_mofe_val / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        opt.step()

        if it == start_step + 4 and (iters - start_step) > 5:
            torch.cuda.synchronize()
            t_fit = time.time()
            print(f"[{tag}] Step {it + 1}/{iters} loss={acc_loss:.4f} "
                  f"peak_reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)
        if (it + 1) % 250 == 0 or it + 1 == iters:
            mofe_avg = mofe_win_sum / max(mofe_win_cnt, 1)
            rec = {"iter": it + 1, "loss": round(acc_loss, 4), "main": round(acc_main, 4), "mofe": round(mofe_avg, 4)}
            mofe_win_sum, mofe_win_cnt = 0.0, 0
            history.append(rec)
            print(f"[{tag}]", rec, flush=True)
        if (it + 1) % 500 == 0:
            gc.collect()
            torch.cuda.empty_cache()
        if resume_path and save_every > 0 and ((it + 1) % save_every == 0) and (it + 1) < iters:
            tmp_p = resume_path + ".tmp"
            torch.save({
                "step": it + 1, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "history": history, "train_sec": prev_sec + (time.time() - t0),
                "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            }, tmp_p)
            os.replace(tmp_p, resume_path)
            print(f"[{tag}] Saved resume ckpt @ step {it + 1}", flush=True)

    train_sec = prev_sec + (time.time() - t0)
    done = iters - start_step
    sec_per_it = (time.time() - t_fit) / max(done - 5 if done > 5 else done, 1)
    return history, train_sec, sec_per_it


def run_v3_full(args):
    """Stage 2: RoME-BraTS V3 Progressive Training (S1 96^3 -> S2 128^3) + KP Val Kill-Gate."""
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(args.seed)

    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    print(f"[{args.tag}] CUDA memory cap: {args.vram_fraction:.0%}", flush=True)
    tr_store = LocalKPVolumeStore(args.csv, args.prep_dir, "train", max_cache=16, limit=args.limit_train)
    va_store = LocalKPVolumeStore(args.csv, args.prep_dir, "val", max_cache=16, limit=args.limit_val)
    print(f"[{args.tag} s{args.seed}] Data mode: {'mmap_npy (zero-RAM)' if tr_store.use_mmap else 'npz_lru'}", flush=True)

    model = build_romebrats_v3(
        ds=True,
        use_rope_cross=not args.no_rope,
        use_unc_bridge=not args.no_bridge,
        use_s_router=not args.no_srouter,
    ).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.tag} s{args.seed}] RoME-BraTS V3 params={n_params/1e6:.2f}M", flush=True)

    # Warm-start compatible weights from Shared-Init MAE backbone (V3 new modules stay zero-init!)
    if args.mae_ckpt and os.path.exists(args.mae_ckpt):
        mae_sd = torch.load(args.mae_ckpt, map_location="cuda", weights_only=False)["state_dict"]
        miss, unexp = model.load_state_dict(mae_sd, strict=False)
        print(f"[{args.tag} s{args.seed}] Loaded MAE init ({len(mae_sd)} tensors, {len(miss)} fresh V3/head tensors)", flush=True)

    teacher, t_feats, t_hooks = None, {}, []
    if args.teacher_ckpt and os.path.exists(args.teacher_ckpt) and not args.no_teacher:
        teacher = load_teacher(args.teacher_ckpt)
        t_hooks = [
            teacher.bottleneck.register_forward_hook(lambda m, i, o: t_feats.__setitem__("bot", o.float())),
            teacher.upsamples[-2].register_forward_hook(lambda m, i, o: t_feats.__setitem__("dec1", o.float())),
            teacher.upsamples[-1].register_forward_hook(lambda m, i, o: t_feats.__setitem__("dec", o.float())),
        ]

    # Pick Task-Driven Pseudo-T1c if promoted, else fallback to Week 10 multi-subset Pseudo-T1c
    pseudo_path = args.pseudo_ckpt
    task_ckpt = os.path.join(args.ckpt_dir, "pseudo_t1c_task_v3.pt")
    if args.auto_pseudo and os.path.exists(task_ckpt):
        meta = torch.load(task_ckpt, map_location="cpu", weights_only=False)
        if meta.get("promoted", False):
            pseudo_path = task_ckpt
            print(f"[{args.tag} s{args.seed}] Auto-selected PROMOTED Task-Pseudo-T1c: {task_ckpt}", flush=True)
    pseudo_model = None if args.no_pseudo else load_pseudo(pseudo_path)
    print(f"[{args.tag} s{args.seed}] Pseudo-T1c: {pseudo_path if pseudo_model else 'DISABLED'}", flush=True)

    os.makedirs(os.path.join(args.ckpt_dir, "v3"), exist_ok=True)
    os.makedirs(os.path.join(args.runs_dir, "v3"), exist_ok=True)

    # --- Stage 1: 96^3 (BS=2, lr=1e-3 Schedule-Free AdamW) ---
    s1_ckpt = args.init_s1_ckpt if args.init_s1_ckpt else os.path.join(args.ckpt_dir, "v3", f"{args.tag}__s1__seed{args.seed}.pt")
    s1_res = os.path.join(args.ckpt_dir, "v3", f"{args.tag}__s1_resume__seed{args.seed}.pt")
    if os.path.exists(s1_ckpt) and not args.limit_train:
        model.load_state_dict(torch.load(s1_ckpt, map_location="cuda", weights_only=True))
        hist1, sec1, spit1 = [], 0.0, 0.0
        val1 = eval_val_gate_v3(model, pseudo_model, va_store, crop=96, pure_rfm=not args.no_pure_rfm)
        print(f"[{args.tag} S1 s{args.seed} CACHED from {s1_ckpt}] val_obj={val1['val_obj_raw']*100:.2f}%", flush=True)
    else:
        opt1 = schedulefree.AdamWScheduleFree(
            model.parameters(), lr=1e-3, warmup_steps=max(1, int(0.05 * args.s1_iters)), weight_decay=1e-4
        )
        opt1.train()
        hist1, sec1, spit1 = _train_v3_stage(
            model, opt1, tr_store, teacher, t_feats, pseudo_model, rng,
            iters=args.s1_iters, crop=96, micro_bs=1, grad_accum=2,
            w_et_max=args.w_et, w_ncr_max=args.w_ncr, ramp_steps=int(0.5 * args.s1_iters),
            region_w=args.region_w, mofe_w=args.mofe_w, proto_w=args.proto_w,
            pseudo_drop_p=0.40, full_aug=not args.no_aug, pure_rfm=not args.no_pure_rfm,
            tag=f"{args.tag} S1 s{args.seed}", resume_path="" if args.limit_train else s1_res,
            ncr_reg_w=args.ncr_reg_w,
        )
        opt1.eval()
        model.eval()
        torch.save(model.state_dict(), s1_ckpt)
        if os.path.exists(s1_res):
            os.remove(s1_res)
        val1 = eval_val_gate_v3(model, pseudo_model, va_store, crop=96, pure_rfm=not args.no_pure_rfm)
        del opt1
        print(f"[{args.tag} S1 s{args.seed} DONE] {spit1:.3f}s/it ({sec1/60:.1f}m) | "
              f"val_obj={val1['val_obj_raw']*100:.2f}% S2_ET={val1['val_s2']['ET']*100:.2f}% "
              f"S2_NCR={val1['val_s2']['NCR']*100:.2f}% Full={val1['val_full']['ET']*100:.2f}% "
              f"peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    # --- Stage 2: 128^3 fine-tune (micro_bs=1 x grad_accum=2 -> eff BS=2, lr=3e-4) ---
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(1000 + args.seed)
    rng2 = np.random.default_rng(1000 + args.seed)
    s2_res = os.path.join(args.ckpt_dir, "v3", f"{args.tag}__s2_resume__seed{args.seed}.pt")
    opt2 = schedulefree.AdamWScheduleFree(
        model.parameters(), lr=3e-4, warmup_steps=max(1, int(0.05 * args.s2_iters)), weight_decay=1e-4
    )
    opt2.train()
    hist2, sec2, spit2 = _train_v3_stage(
        model, opt2, tr_store, teacher, t_feats, pseudo_model, rng2,
        iters=args.s2_iters, crop=128, micro_bs=1, grad_accum=2,
        w_et_max=args.w_et_s2, w_ncr_max=args.w_ncr_s2, ramp_steps=0,
        region_w=args.region_w, mofe_w=args.mofe_w, proto_w=args.proto_w,
        pseudo_drop_p=0.40, full_aug=not args.no_aug, pure_rfm=not args.no_pure_rfm,
        tag=f"{args.tag} S2-128 s{args.seed}", resume_path="" if args.limit_train else s2_res,
        save_every=1000, ncr_reg_w=args.ncr_reg_w,
    )
    opt2.eval()
    model.eval()
    s2_ckpt = os.path.join(args.ckpt_dir, "v3", f"{args.tag}__128__seed{args.seed}.pt")
    torch.save(model.state_dict(), s2_ckpt)
    if os.path.exists(s2_res):
        os.remove(s2_res)
    val2 = eval_val_gate_v3(model, pseudo_model, va_store, crop=128, pure_rfm=not args.no_pure_rfm)

    for h in t_hooks:
        h.remove()

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[{args.tag} S2-128 s{args.seed} DONE] {spit2:.3f}s/it ({sec2/60:.1f}m) | "
          f"val_obj={val2['val_obj_raw']*100:.2f}% S2_ET={val2['val_s2']['ET']*100:.2f}% "
          f"S2_NCR={val2['val_s2']['NCR']*100:.2f}% S2_TC={val2['val_s2']['TC']*100:.2f}% "
          f"Full={val2['val_full']['ET']*100:.2f}% 2mod={val2['val_2mod_et']} peak_VRAM={peak_gb:.2f}GB", flush=True)

    summary = {
        "tag": args.tag, "seed": args.seed, "n_params": n_params,
        "s1_iters": args.s1_iters, "s2_iters": args.s2_iters,
        "s1_sec_per_it": spit1, "s1_train_sec": sec1, "s1_val": val1,
        "s2_sec_per_it": spit2, "s2_train_sec": sec2, "s2_val": val2,
        "peak_vram_gb": peak_gb, "pseudo_ckpt": pseudo_path if pseudo_model else None,
        "ckpt_s1": s1_ckpt, "ckpt_s2": s2_ckpt, "hist1": hist1, "hist2": hist2,
    }
    with open(os.path.join(args.runs_dir, "v3", f"{args.tag}__seed{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", choices=["smoke", "task_pseudo", "v3_full"], required=True)
    p.add_argument("--tag", default="romebrats_V3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--s1-iters", type=int, default=16000)
    p.add_argument("--s2-iters", type=int, default=8000)
    p.add_argument("--vram-fraction", type=float, default=0.50, help="V3 per-process CUDA memory fraction")
    p.add_argument("--pseudo-lr", type=float, default=3e-4)
    p.add_argument("--region-w", type=float, default=0.35)
    p.add_argument("--ncr-reg-w", type=float, default=0.0)
    p.add_argument("--w-et", type=float, default=1.5)
    p.add_argument("--w-ncr", type=float, default=2.0)
    p.add_argument("--w-et-s2", type=float, default=1.5)
    p.add_argument("--w-ncr-s2", type=float, default=2.0)
    p.add_argument("--init-s1-ckpt", default="")
    p.add_argument("--mofe-w", type=float, default=0.25)
    p.add_argument("--proto-w", type=float, default=0.15)
    p.add_argument("--csv", default=r"D:\fasel\repo\brain_segmentation\dataset.csv")
    p.add_argument("--prep-dir", default=r"D:\fasel\data\prep")
    p.add_argument("--ckpt-dir", default=r"D:\fasel\ckpt")
    p.add_argument("--runs-dir", default=r"D:\fasel\runs")
    p.add_argument("--teacher-ckpt", default=r"D:\fasel\ckpt\teacher_4seq_xd.pt")
    p.add_argument("--pseudo-init-ckpt", default=r"D:\fasel\ckpt\pseudo_t1c_multi_xd.pt")
    p.add_argument("--pseudo-ckpt", default=r"D:\fasel\ckpt\pseudo_t1c_multi_xd.pt")
    p.add_argument("--mae-ckpt", default=r"D:\fasel\ckpt\mae_romebrats_xd.pt")
    p.add_argument("--auto-pseudo", action="store_true", default=True)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    # Ablation switches
    p.add_argument("--no-rope", action="store_true")
    p.add_argument("--no-bridge", action="store_true")
    p.add_argument("--no-srouter", action="store_true")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--no-pseudo", action="store_true")
    p.add_argument("--no-teacher", action="store_true")
    p.add_argument("--no-pure-rfm", action="store_true")
    args = p.parse_args()

    if args.job == "smoke":
        args.limit_train, args.limit_val = 6, 2
        args.iters = 10
        print("=== SMOKE [1/2]: Task-Driven Pseudo-T1c ===", flush=True)
        run_task_pseudo_t1c(args)
        args.s1_iters, args.s2_iters = 12, 8
        args.tag = "romebrats_V3_smoke"
        print("=== SMOKE [2/2]: RoME-BraTS V3 (S1 96^3 + S2 128^3) ===", flush=True)
        run_v3_full(args)
        print("=== ALL SMOKE TESTS PASSED ===", flush=True)
    elif args.job == "task_pseudo":
        run_task_pseudo_t1c(args)
    elif args.job == "v3_full":
        run_v3_full(args)


if __name__ == "__main__":
    main()
