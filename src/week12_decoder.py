"""Paired S2 decoder fine-tuning from Week 11 V3. No test data or model selection.

python src/week12_decoder.py --root D:\\fasel
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from v3_core import (LocalKPVolumeStore, apply_pseudo_t1c_multi, augment_3d_gpu,
                     hybrid_seg_loss, region_dice)
from v3_light_heads import SPLIT_HASH, check_gpu, load_models, summarize

STEPS = 1200
BATCH = 2
SEED = 12
ARMS = {'control': 0.0, 'ncr': 1.0}
REGIONS = ('ET', 'NCR', 'TC', 'WT')


class TrainingStore(LocalKPVolumeStore):
    """Count unique patients actually sampled, not just eligible patients."""
    def __init__(self, manifest, prep):
        super().__init__(manifest, prep, 'train')
        self.seen = set()

    def get(self, idx):
        self.seen.add(idx)
        return super().get(idx)


def decoder_copy(base):
    model = deepcopy(base).train()
    for module in (model.rfm_up, model.rfm_dec, model.rfm_head,
                   model.uni_up, model.uni_dec, model.uni_head,
                   model.bridges, model.g_router, model.s_router):
        module.requires_grad_(True)
    return model


def train(models, pseudo, store, out, *, seed, et_prob=0.10, steps=STEPS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = {k: [p for p in net.parameters() if p.requires_grad] for k, net in models.items()}
    opts = {k: torch.optim.AdamW(p, lr=3e-5, weight_decay=1e-4) for k, p in params.items()}
    sched = {k: torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-6)
             for k, opt in opts.items()}
    avail = torch.tensor([[1., 0., 1., 1.]], device='cuda').expand(BATCH, -1)
    weights = torch.tensor([[1., 2., 1., 1.5]], device='cuda').expand(BATCH, -1)
    history = []
    losses = {k: torch.zeros((), device='cuda') for k in models}
    start = time.monotonic()
    for step in range(1, steps + 1):
        x, y = store.sample_batch(rng, crop=96, bs=BATCH, et_prob=et_prob, wt_prob=0.55)
        x[:, 1].zero_()
        x, y = augment_3d_gpu(x, y)
        x[:, 1].zero_()
        filled, lv = apply_pseudo_t1c_multi(x, avail, pseudo)
        # Both optimizers see the same patch, transform and synthetic contrast.
        for key, net in models.items():
            opt = opts[key]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = net(filled, avail=avail, pseudo_lv=lv, pure_rfm=True)
            loss = hybrid_seg_loss(logits.float(), y, weights, region_weight=0.35,
                                   ncr_reg_w=ARMS[key])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params[key], 1., error_if_nonfinite=True)
            opt.step()
            sched[key].step()
            losses[key] += loss.detach()
            del logits, loss
        if step % 100 == 0 or step == steps:
            window = (step - 1) % 100 + 1
            row = {'step': step, 'patients_seen': len(store.seen),
                   'seconds': round(time.monotonic() - start, 2),
                   **{k: float(v) / window for k, v in losses.items()}}
            history.append(row)
            print(json.dumps(row), flush=True)
            for v in losses.values():
                v.zero_()
    for key, model in models.items():
        model.eval()
        torch.save(model.state_dict(), out / f'{key}.pt')
    return history


@torch.no_grad()
def validate(models, pseudo, store, *, ensemble_members=()):
    rows = []
    keep = torch.tensor([[1., 0., 1., 1.]], device='cuda')

    def predict(patch):
        avail = keep.expand(len(patch), -1)
        filled, lv = apply_pseudo_t1c_multi(patch, avail, pseudo)
        return torch.cat([net(filled, avail=avail, pseudo_lv=lv, pure_rfm=True)
                          for net in models.values()], dim=1)

    for i in range(len(store)):
        x, truth = store.get(i)
        image = torch.from_numpy(np.array(x, dtype=np.float32)).cuda()[None]
        image[:, 1].zero_()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = sliding_window_inference(image, (128,) * 3, 2, predict,
                                              overlap=0.25, mode='gaussian')
        predictions = dict(zip(models, logits[0].split(4), strict=True))
        if ensemble_members:
            # Equal weights after Gaussian window reconstruction, before argmax.
            fused = torch.zeros_like(predictions[ensemble_members[0]])
            for member in ensemble_members:
                fused.add_(predictions[member])
            predictions['ensemble'] = fused.div_(len(ensemble_members))
        row = {}
        for k, pred in predictions.items():
            scores = region_dice(pred.argmax(0).byte().cpu().numpy(), truth)
            row[k] = {r: scores[r] for r in REGIONS if np.isfinite(scores[r])}
        rows.append(row)
        del logits, predictions, pred
        if (i + 1) % 14 == 0:
            print(f'Validation {i + 1}/{len(store)}', flush=True)
    return rows


def main(root):
    started = time.monotonic()
    manifest = root / 'repo/brain_segmentation/dataset.csv'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError('Unexpected patient split')
    prep = str(root / 'data/prep')
    tr = TrainingStore(manifest, prep)
    va = LocalKPVolumeStore(manifest, prep, 'val')
    if len(tr) != 270 or len(va) != 56 or not set(tr.prefixes).isdisjoint(va.prefixes):
        raise ValueError('Invalid train/validation split')
    check_gpu()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.55)
    base, pseudo = load_models(root)
    models = {k: decoder_copy(base) for k in ARMS}
    out = root / 'runs/week12_decoder'
    out.mkdir(parents=True, exist_ok=True)
    trained = sum(p.numel() for p in models['control'].parameters() if p.requires_grad)
    print(f'Trainable parameters per arm: {trained:,}', flush=True)
    history = train(models, pseudo, tr, out, seed=SEED)
    variants = {'v3': base, **models}
    rows = validate(variants, pseudo, va)
    means = {k: {r: float(np.mean([row[k][r] for row in rows if r in row[k]]))
                 for r in REGIONS} for k in variants}
    report = dict(base='romebrats_V3__128__seed0', seed=SEED, subset='t1n+t2w+t2f',
                  steps_per_arm=STEPS, batch=BATCH, ncr_reg_w=ARMS, trainable=trained,
                  train_patients_seen=len(tr.seen), validation_patients=len(va),
                  n={r: sum(r in row['v3'] for row in rows) for r in REGIONS},
                  training_loss_per_100_steps=history, dice=means,
                  ncr_vs_control=summarize(rows, 'control', 'ncr'),
                  control_vs_v3=summarize(rows, 'v3', 'control'),
                  ncr_vs_v3=summarize(rows, 'v3', 'ncr'),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                  elapsed_seconds=round(time.monotonic() - started, 2))
    (out / 'summary.json').write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    print('Validation Dice:', means, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    main(parser.parse_args().root)
