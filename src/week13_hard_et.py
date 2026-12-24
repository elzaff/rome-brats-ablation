"""Week 13: paired 128³ S2 decoder refinement with and without hard ET mining.

Run from the lab checkout with --root D:\\fasel --until <ISO timestamp with offset>.
Use --smoke first. A STOP file under the run directory requests a clean stop.
The lab run directory retains its original name, week14_hard_et.
"""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

from v3_core import LocalKPVolumeStore, apply_pseudo_t1c_multi, augment_3d_gpu, hybrid_seg_loss
from v3_light_heads import SPLIT_HASH, check_gpu, load_models, summarize
from week12_decoder import REGIONS, TrainingStore, decoder_copy, validate

SEEDS = (12, 13, 14)
STEPS = 4000
ACCUM = 2
TOP_K = 4096
HARD_WEIGHT = 0.05


def hard_et_loss(logits, truth):
    """Balanced binary ET loss on the hardest positives and negatives in one patch."""
    margin = logits[:, 3] - torch.logsumexp(logits[:, :3], dim=1)
    positive = truth == 3

    def worst(loss, mask):
        values = loss.masked_fill(~mask, 0).flatten().topk(min(TOP_K, mask.numel()), sorted=False).values
        return values.sum() / mask.sum().clamp(1, TOP_K)

    # No annotated ET: the positive term is zero, negatives still penalize false alarms.
    return 0.5 * (worst(F.softplus(-margin), positive) + worst(F.softplus(margin), ~positive))


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def checkpoint(models, folder, step):
    # Replace the pair together so an interrupted write never mixes training steps.
    tmp = folder / 'pair.tmp'
    torch.save({'step': step, **{k: m.state_dict() for k, m in models.items()}}, tmp)
    tmp.replace(folder / 'pair.pt')


def check_slot():
    info = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu,memory.free',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15)
    temp, free = map(int, info.strip().split(','))
    others = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-compute-apps=pid,process_name',
                                      '--format=csv,noheader'], text=True, timeout=15)
    for line in others.splitlines():
        pid, _, path = line.partition(',')
        if pid.strip() != str(os.getpid()) and Path(path.strip()).stem.lower() in {'python', 'pythonw', 'vmmemwsl'}:
            raise InterruptedError('Another compute job is using the GPU')
    if temp >= 83 or free < 4096:
        raise InterruptedError(f'GPU safety limit: {temp} C, {free} MiB free')


class Run:
    def __init__(self, folder, until):
        self.folder = folder
        self.until = until
        self.progress = {'pid': os.getpid(), 'until': until.isoformat()}

    def update(self, phase, **values):
        self.progress.update(phase=phase, updated=datetime.now().astimezone().isoformat(timespec='seconds'),
                             **values)
        write_json(self.folder / 'status.json', self.progress)
        print(json.dumps(self.progress), flush=True)

    def guard(self):
        if (self.folder / 'STOP').exists():
            raise InterruptedError('STOP file received')
        if time.time() >= self.until.timestamp() - 60:
            raise InterruptedError('Time budget reached')


class ValidationStore(LocalKPVolumeStore):
    def __init__(self, manifest, prep, run, smoke):
        super().__init__(manifest, prep, 'val', limit=20 if smoke else 0)
        self.run = run

    def get(self, idx):
        self.run.guard()
        if idx % 7 == 0:
            check_slot()
            self.run.update('validation', cases_done=idx)
        return super().get(idx)


def fit_pair(run, seed, base, pseudo, store, folder, steps):
    torch.manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    store.seen.clear()
    models = {k: decoder_copy(base) for k in ('control', 'hard_et')}
    params = {k: [p for p in m.parameters() if p.requires_grad] for k, m in models.items()}
    opts = {k: torch.optim.AdamW(p, lr=1.5e-5, weight_decay=1e-4) for k, p in params.items()}
    sched = {k: torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.5e-6)
             for k, opt in opts.items()}
    avail = torch.tensor([[1., 0., 1., 1.]], device='cuda')
    weights = torch.tensor([[1., 2., 1., 1.5]], device='cuda')
    start = time.monotonic()
    last = 0
    losses = {k: torch.zeros((), device='cuda') for k in models}
    for step in range(1, steps + 1):
        run.guard()
        if step % 100 == 1:
            check_slot()
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        for _ in range(ACCUM):
            x, y = store.sample_batch(rng, crop=128, bs=1, et_prob=0.10, wt_prob=0.55)
            x[:, 1].zero_()
            x, y = augment_3d_gpu(x, y)
            x[:, 1].zero_()
            filled, lv = apply_pseudo_t1c_multi(x, avail, pseudo)
            for k, net in models.items():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = net(filled, avail=avail, pseudo_lv=lv, pure_rfm=True)
                loss = hybrid_seg_loss(logits.float(), y, weights)
                if k == 'hard_et':
                    loss = loss + HARD_WEIGHT * hard_et_loss(logits.float(), y)
                (loss / ACCUM).backward()
                losses[k] += loss.detach() / ACCUM
                del loss, logits
        for k, opt in opts.items():
            torch.nn.utils.clip_grad_norm_(params[k], 1., error_if_nonfinite=True)
            opt.step()
            sched[k].step()
        if step % 500 == 0 or step == steps:
            checkpoint(models, folder, step)
        if step in (1, 10, 50, steps) or step % 100 == 0:
            elapsed = time.monotonic() - start
            run.update('training', seed=seed, step=step, steps_per_seed=steps,
                       patients=len(store.seen), seconds_per_pair=round(elapsed / step, 3),
                       peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                       loss={k: float(v) / (step - last) for k, v in losses.items()})
            last = step
            for v in losses.values():
                v.zero_()
    return {k: net.eval().requires_grad_(False) for k, net in models.items()}


def aggregate(runs):
    # The validation order is fixed. Pool repeated measurements within each patient.
    rows = []
    for cases in zip(*runs, strict=True):
        rows.append({k: {r: float(np.mean([c[k][r] for c in cases])) for r in scores}
                     for k, scores in cases[0].items()})
    means = {k: {r: float(np.mean([row[k][r] for row in rows if r in row[k]]))
                 for r in REGIONS} for k in rows[0]}
    return dict(dice=means, n={r: sum(r in row['start'] for row in rows) for r in REGIONS},
                hard_vs_control=summarize(rows, 'control', 'hard_et'),
                hard_vs_start=summarize(rows, 'start', 'hard_et'),
                control_vs_start=summarize(rows, 'start', 'control'))


def execute(root, run, smoke):
    run.guard()
    manifest = root / 'repo/brain_segmentation/dataset.csv'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError('Unexpected patient split')
    prep = str(root / 'data/prep')
    tr = TrainingStore(manifest, prep)
    va = ValidationStore(manifest, prep, run, smoke)
    if len(tr) != 270 or len(va) != (20 if smoke else 56) or not set(tr.prefixes).isdisjoint(va.prefixes):
        raise ValueError('Invalid train/validation split')
    starts = {12: root / 'runs/week12_decoder/control.pt',
              **{s: root / f'runs/week13_ensemble/seed{s}/control.pt' for s in (13, 14)}}
    if not all(p.is_file() for p in starts.values()) or shutil.disk_usage(root).free < 5 * 2**30:
        raise RuntimeError('Missing checkpoints or insufficient disk space')
    check_gpu()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.50)
    base, pseudo = load_models(root)
    steps = 2 if smoke else STEPS
    rows = []
    completed = []
    for seed in (SEEDS[:1] if smoke else SEEDS):
        run.guard()
        folder = run.folder / f'seed{seed}'
        folder.mkdir()
        base.load_state_dict(torch.load(starts[seed], map_location='cpu', weights_only=True))
        run.update('starting', seed=seed, step=0, cases_done=0, completed=completed)
        pair = fit_pair(run, seed, base, pseudo, tr, folder, steps)
        rows.append(validate({'start': base, **pair}, pseudo, va))
        del pair
        completed.append(seed)
        write_json(folder / 'validation.json', dict(seed=seed, train_patients=len(tr.seen),
                                                   **aggregate(rows[-1:])))
        write_json(run.folder / 'summary.json', dict(smoke=smoke, completed_seeds=completed,
                   subset='t1n+t2w+t2f', steps_per_seed=steps, patches_per_step=ACCUM,
                   top_k=TOP_K, hard_weight=HARD_WEIGHT, **aggregate(rows)))
        run.update('validated', completed=completed, cases_done=len(va))
    run.update('complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--until', type=datetime.fromisoformat, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.until.utcoffset() is None or args.until <= datetime.now().astimezone() + timedelta(minutes=1):
        parser.error('Supply a future deadline with UTC offset and at least one minute left')
    folder = args.root / 'runs' / ('week14_smoke' if args.smoke else 'week14_hard_et')
    folder.mkdir(exist_ok=False)
    run = Run(folder, args.until)
    # Hard backstop independent of training/validation progress; only this worker exits.
    watchdog = threading.Timer(args.until.timestamp() - time.time(), os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    try:
        run.update('initializing', smoke=args.smoke)
        execute(args.root, run, args.smoke)
    except InterruptedError as exc:
        run.update('stopped', reason=str(exc))
    except Exception as exc:
        run.update('failed', reason=str(exc))
        raise
    finally:
        watchdog.cancel()


if __name__ == '__main__':
    main()
