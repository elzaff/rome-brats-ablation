"""Week 12: repeat control fine-tuning and average three decoders' S2 logits.

Run after week12_decoder.py: python src/week12_ensemble.py --root D:\\fasel
The lab checkpoint directory retains its original name, week13_ensemble.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from v3_core import LocalKPVolumeStore
from v3_light_heads import SPLIT_HASH, check_gpu, load_models, summarize
from week12_decoder import (BATCH, REGIONS, SEED, STEPS, TrainingStore,
                            decoder_copy, train, validate)

SEEDS = (SEED, 13, 14)
MEMBERS = tuple(f'seed{s}' for s in SEEDS)


def results(rows):
    # Average metrics within each patient first. Replicates are not new patients.
    for row in rows:
        row['mean_seed'] = {r: float(np.mean([row[k][r] for k in MEMBERS]))
                            for r in row['v3']}
    dice = {name: {r: float(np.mean([row[name][r] for row in rows if r in row[name]]))
                   for r in REGIONS} for name in rows[0]}
    sd = {r: float(np.std([dice[k][r] for k in MEMBERS], ddof=1)) for r in REGIONS}
    return dict(n={r: sum(r in row['v3'] for row in rows) for r in REGIONS},
                dice=dice, seed_sd=sd,
                mean_seed_vs_v3=summarize(rows, 'v3', 'mean_seed'),
                ensemble_vs_mean_seed=summarize(rows, 'mean_seed', 'ensemble'),
                ensemble_vs_seed12=summarize(rows, MEMBERS[0], 'ensemble'),
                ensemble_vs_v3=summarize(rows, 'v3', 'ensemble'))


def main(root):
    start = time.monotonic()
    manifest = root / 'repo/brain_segmentation/dataset.csv'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError('Unexpected patient split')
    prep = str(root / 'data/prep')
    tr = TrainingStore(manifest, prep)
    va = LocalKPVolumeStore(manifest, prep, 'val')
    if len(tr) != 270 or len(va) != 56 or not set(tr.prefixes).isdisjoint(va.prefixes):
        raise ValueError('Invalid train/validation split')
    previous = root / 'runs/week12_decoder'
    prior = json.loads((previous / 'summary.json').read_text())
    if (prior['seed'] != SEED or prior['steps_per_arm'] != STEPS or prior['batch'] != BATCH
            or prior['ncr_reg_w']['control'] != 0 or prior['base'] != 'romebrats_V3__128__seed0'):
        raise ValueError('Expected the Week 12 control protocol')
    check_gpu()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.55)
    base, pseudo = load_models(root)
    first = deepcopy(base)
    first.load_state_dict(torch.load(previous / 'control.pt', map_location='cpu', weights_only=True))
    models = {'v3': base, MEMBERS[0]: first}
    history = {}
    out = root / 'runs/week13_ensemble'
    for seed, key in zip(SEEDS[1:], MEMBERS[1:], strict=True):
        print(f'Fine-tuning {key} from frozen Week 11 V3', flush=True)
        tr.seen.clear()
        folder = out / key
        folder.mkdir(parents=True, exist_ok=True)
        model = decoder_copy(base)
        history[key] = train({'control': model}, pseudo, tr, folder, seed=seed)
        models[key] = model.requires_grad_(False)
    rows = validate(models, pseudo, va, ensemble_members=MEMBERS)
    summary = results(rows)
    report = dict(base=prior['base'], subset='t1n+t2w+t2f', seeds=SEEDS,
                  reused='week12_decoder/control.pt', trainable=prior['trainable'],
                  steps_per_seed=STEPS, batch=BATCH, ncr_reg_w=0,
                  training_loss_per_100_steps=history, validation_patients=len(rows),
                  aggregation='mean of reconstructed logits before argmax',
                  bootstrap_seed=12, bootstrap_samples=5000, **summary,
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                  elapsed_seconds=round(time.monotonic() - start, 2))
    (out / 'summary.json').write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    print('Validation Dice:', summary['dice'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    main(parser.parse_args().root)
