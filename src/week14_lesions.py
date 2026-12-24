"""Week 14: compare ET patch sampling and eight-view inference without T1c.

Run with --root D:\\fasel --until <ISO timestamp with UTC offset>. Use --smoke first.
"""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import itertools
import os
from pathlib import Path
import shutil
import threading
import time

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from scipy import ndimage

from v3_core import LocalKPVolumeStore, apply_pseudo_t1c_multi, region_dice
from v3_light_heads import SPLIT_HASH, check_gpu, load_models, summarize
from week12_decoder import REGIONS, STEPS, TrainingStore, decoder_copy, train
from week13_hard_et import Run, SEEDS, check_slot, write_json

VIEWS = tuple(axes for n in range(4) for axes in itertools.combinations((2, 3, 4), n))
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
ET_PROB = 0.35
SMALL = 1000


def component_voxels(y):
    labels, n = ndimage.label(y == 3, CONNECTIVITY)
    if n == 0:
        return ()
    flat = np.flatnonzero(labels).astype(np.int32)
    ids = labels.ravel()[flat]
    ends = np.cumsum(np.bincount(ids)[1:])
    return np.split(flat[np.argsort(ids, kind='stable')], ends[:-1])


class PatchStore(TrainingStore):
    def __init__(self, manifest, prep, run, arm, seed):
        super().__init__(manifest, prep)
        self.run = run
        self.arm = arm
        self.components = {}
        self.rng = np.random.default_rng(seed + 14000)
        self.step = 0
        self.start = time.monotonic()

    def _get_fg(self, idx, y):
        wt, et = super()._get_fg(idx, y)
        if self.arm == 'voxel' or not len(et):
            return wt, et
        if idx not in self.components:
            self.components[idx] = component_voxels(y)
        lesions = self.components[idx]
        lesion = lesions[self.rng.integers(len(lesions))]
        center = np.unravel_index(lesion[self.rng.integers(len(lesion))], y.shape)
        # Keep the original index range: both arms consume identical sampler RNG
        # draws for patients, crop types and background positions. No array copy.
        return wt, np.broadcast_to(center, et.shape)

    def sample_batch(self, rng, **kwargs):
        self.run.guard()
        if self.step % 100 == 0:
            check_slot()
        if self.step in (0, 10, 50) or self.step % 100 == 0:
            self.run.update('training', arm=self.arm, step=self.step,
                            seconds=round(time.monotonic() - self.start, 2))
        self.step += 1
        return super().sample_batch(rng, **kwargs)


def score(pred, truth, small):
    dice = region_dice(pred, truth)
    row = {r: dice[r] for r in REGIONS if np.isfinite(dice[r])}
    et = pred == 3
    row['small_hits'] = sum(10 * np.count_nonzero(et.ravel()[v]) >= len(v) for v in small)
    row['small_total'] = len(small)
    row['false_positive_voxels'] = int(np.count_nonzero(et & (truth != 3)))
    return row


@torch.no_grad()
def evaluate(models, pseudo, val, run):
    avail = torch.tensor([[1., 0., 1., 1.]], device='cuda')

    def predict(patch):
        keep = avail.expand(len(patch), -1)
        filled, lv = apply_pseudo_t1c_multi(patch, keep, pseudo)
        return torch.cat([m(filled, avail=keep, pseudo_lv=lv, pure_rfm=True)
                          for m in models.values()], dim=1)

    rows = []
    start = time.monotonic()
    for i in range(len(val)):
        if i % 4 == 0:
            check_slot()
            run.update('validation', cases_done=i, seconds=round(time.monotonic() - start, 2))
        x, y = val.get(i)
        small = [v for v in component_voxels(y) if len(v) <= SMALL]
        image = torch.from_numpy(np.array(x, dtype=np.float32)).cuda()[None]
        image[:, 1].zero_()
        row = {}
        for axes in VIEWS:
            run.guard()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = sliding_window_inference(image.flip(axes) if axes else image,
                                                  (128,) * 3, 2, predict, overlap=0.25,
                                                  mode='gaussian').float()
            if not axes:
                for key, block in zip(models, logits[0].split(4), strict=True):
                    row[key] = score(block.argmax(0).byte().cpu().numpy(), y, small)
                total = logits
            else:
                total.add_(logits.flip(axes))
            del logits
        # Dividing all logits by eight would not change the winning class.
        for key, block in zip(models, total[0].split(4), strict=True):
            row[key + '_tta'] = score(block.argmax(0).byte().cpu().numpy(), y, small)
        del block, total
        rows.append(row)
    return rows


def aggregate(runs):
    rows = []
    for cases in zip(*runs, strict=True):
        rows.append({k: {r: float(np.mean([c[k][r] for c in cases])) for r in scores}
                     for k, scores in cases[0].items()})
    n = {r: sum(r in row['base'] for row in rows) for r in REGIONS}
    dice, small_recall, fp = {}, {}, {}
    total = int(sum(row['base']['small_total'] for row in rows))
    for k in rows[0]:
        dice[k] = {r: float(np.mean([row[k][r] for row in rows if r in row[k]]))
                   for r in REGIONS if n[r]}
        small_recall[k] = sum(row[k]['small_hits'] for row in rows) / total if total else None
        fp[k] = float(np.mean([row[k]['false_positive_voxels'] for row in rows]))
    pairs = [('voxel', 'base'), ('lesion', 'voxel'), ('lesion', 'base'),
             ('lesion_tta', 'base'), ('lesion_tta', 'voxel_tta')]
    pairs.extend((k + '_tta', k) for k in ('base', 'voxel', 'lesion'))
    paired = {f'{a}_vs_{b}': summarize(rows, b, a) for a, b in pairs} if n['NCR'] and n['ET'] else {}
    return dict(n=n, dice=dice, small_et_count=total, small_et_recall_10pct=small_recall,
                mean_false_positive_et_voxels=fp, paired=paired)


def execute(root, run, smoke):
    run.guard()
    manifest = root / 'repo/brain_segmentation/dataset.csv'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError('Unexpected patient split')
    prep = str(root / 'data/prep')
    val = LocalKPVolumeStore(manifest, prep, 'val', limit=2 if smoke else 0)
    starts = {12: root / 'runs/week12_decoder/control.pt',
              **{s: root / f'runs/week13_ensemble/seed{s}/control.pt' for s in (13, 14)}}
    if not all(p.is_file() for p in starts.values()) or shutil.disk_usage(root).free < 5 * 2**30:
        raise RuntimeError('Missing reference checkpoints or insufficient disk space')
    check_gpu()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.50)
    base, pseudo = load_models(root)
    steps = 2 if smoke else STEPS
    runs, completed = [], []
    for seed in (SEEDS[:1] if smoke else SEEDS):
        run.guard()
        folder = run.folder / f'seed{seed}'
        folder.mkdir()
        run.update('starting', seed=seed, steps_per_arm=steps, completed=completed, cases_done=0)
        reference = deepcopy(base)
        reference.load_state_dict(torch.load(starts[seed], map_location='cpu', weights_only=True))
        models = {'base': reference}
        for arm in ('voxel', 'lesion'):
            store = PatchStore(manifest, prep, run, arm, seed)
            if len(store) != 270 or not set(store.prefixes).isdisjoint(val.prefixes):
                raise ValueError('Invalid train/validation split')
            model = decoder_copy(base)
            dest = folder / arm
            dest.mkdir()
            history = train({'control': model}, pseudo, store, dest, seed=seed,
                            et_prob=ET_PROB, steps=steps)
            write_json(dest / 'history.json', history)
            models[arm] = model.requires_grad_(False)
            run.update('trained', step=steps, patients=len(store.seen))
        runs.append(evaluate(models, pseudo, val, run))
        del models, reference, model, store
        completed.append(seed)
        write_json(folder / 'validation.json', aggregate(runs[-1:]))
        write_json(run.folder / 'summary.json', dict(smoke=smoke, completed_seeds=completed,
                   subset='t1n+t2w+t2f', steps_per_arm=steps, et_probability=ET_PROB,
                   views=len(VIEWS), max_small_voxels=SMALL, **aggregate(runs)))
        run.update('validated', completed=completed, cases_done=len(val))
    run.update('complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--until', type=datetime.fromisoformat, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.until.utcoffset() is None or args.until.timestamp() <= time.time() + 60:
        parser.error('Supply a deadline with UTC offset more than one minute ahead')
    folder = args.root / 'runs' / ('week14_lesions_smoke' if args.smoke else 'week14_lesions')
    folder.mkdir(exist_ok=False)
    run = Run(folder, args.until)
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
