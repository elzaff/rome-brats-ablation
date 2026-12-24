"""Week 12 pilots: train two small ET/NCR heads on frozen V3, S2 only.

The original JSON keys week12 and week13 denote the voxel and spatial comparisons.

Run: python src/v3_light_heads.py --root D:\\fasel
The two heads share one pass over train and validation. No test inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from torch import nn
from torch.nn import functional as F

from v3_core import (LocalKPVolumeStore, apply_pseudo_t1c_multi,
                     build_pseudo_t1c_multi, build_romebrats_v3)

SEED = 12
HEADS = {'voxel': 4, 'spatial': 8}
SPLIT_HASH = 'fac1e2f19d332529aed7bc6edd508daa747e156cdc559566b8899691c83ab78d'


def check_gpu():
    clients = subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-compute-apps=process_name',
        '--format=csv,noheader'], text=True)
    if any(Path(p.strip()).stem.lower() in {'python', 'pythonw', 'vmmemwsl'}
           for p in clients.splitlines()):
        raise RuntimeError('GPU already in use by another compute job')
    free, util = map(int, subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).strip().split(','))
    if free < 20000 or util > 20:
        raise RuntimeError('Insufficient free GPU capacity')


def load_models(root):
    net = build_romebrats_v3()
    net.load_state_dict(torch.load(root / 'ckpt/v3/romebrats_V3__128__seed0.pt',
                                  map_location='cpu', weights_only=True))
    ck = torch.load(root / 'ckpt/pseudo_t1c_task_v3.pt', map_location='cpu', weights_only=True)
    if not ck['promoted']:
        raise ValueError('Expected Week 11 promoted pseudo-T1c')
    pseudo = build_pseudo_t1c_multi(filters=ck['filters'])
    pseudo.load_state_dict(ck['state_dict'])
    return net.eval().requires_grad_(False).cuda(), pseudo.eval().requires_grad_(False).cuda()


@torch.no_grad()
def extract(volume, net, pseudo):
    # Never transfer real T1c to the model. Use the Week 11 validation window.
    x = torch.zeros((1, 4, *volume.shape[1:]), device='cuda')
    for k in (0, 2, 3):
        x[0, k].copy_(torch.from_numpy(np.array(volume[k], dtype=np.float32)))
    keep = x.new_tensor([[1., 0., 1., 1.]])

    def predict(patch):
        avail = keep.expand(len(patch), -1)
        filled, lv = apply_pseudo_t1c_multi(patch, avail, pseudo)
        return net(filled, avail=avail, pseudo_lv=lv, pure_rfm=True)

    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = sliding_window_inference(x, (128,) * 3, 2, predict, overlap=0.25,
                                          mode='gaussian').float()
    label = logits[0].argmax(0)
    core = (label == 1) | (label == 3)
    prob = logits.softmax(1)
    local = F.avg_pool3d(prob, 5, stride=1, padding=2, count_include_pad=False)
    features = torch.cat([prob[0, :, core], local[0, :, core]]).T.contiguous()
    margin = logits[0, 3, core] - logits[0, 1, core]
    return core.cpu().numpy(), features.cpu(), margin.cpu()


def fit_head(features, offset, target, width):
    # Zero residual starts both experiments at exactly the V3 decision rule.
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(width, 8), nn.SiLU(), nn.Linear(8, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    rng = torch.Generator().manual_seed(SEED)
    for _ in range(300):
        idx = torch.randint(len(target), (2048,), generator=rng)
        logits = offset[idx] + model(features[idx, :width]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        score = offset + model(features[:, :width]).squeeze(1)
        return model.eval(), float(F.binary_cross_entropy_with_logits(score, target))


def score(core_truth, pred_et, counts):
    # All variants keep V3's core fixed. Count missed voxels outside it in Dice.
    scores = {}
    for region, cls, mask in [('ET', 3, pred_et), ('NCR', 1, ~pred_et)]:
        if counts[cls]:
            tp = np.count_nonzero((core_truth == cls) & mask)
            scores[region] = 2 * tp / (counts[cls] + mask.sum())
    return scores


def summarize(rows, reference, variant):
    result = {}
    for region in ('ET', 'NCR'):
        pairs = np.array([[r[reference][region], r[variant][region]] for r in rows
                          if region in r[reference]])
        delta = pairs[:, 1] - pairs[:, 0]
        rng = np.random.default_rng(SEED)
        boot = rng.choice(delta, size=(5000, len(delta))).mean(axis=1)
        result[region] = dict(n=len(delta), reference=float(pairs[:, 0].mean()),
                              variant=float(pairs[:, 1].mean()), delta=float(delta.mean()),
                              ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                              better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                              unchanged=int((delta == 0).sum()))
    return result


def main(root):
    start = time.monotonic()
    manifest = root / 'repo/brain_segmentation/dataset.csv'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError('Unexpected patient split')
    prep = str(root / 'data/prep')
    train = LocalKPVolumeStore(manifest, prep, 'train')
    val = LocalKPVolumeStore(manifest, prep, 'val')
    if len(val) != 56 or not set(train.prefixes).isdisjoint(val.prefixes):
        raise ValueError('Invalid validation split')
    check_gpu()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.45)
    net, pseudo = load_models(root)
    rng = np.random.default_rng(SEED)
    selected = np.concatenate([rng.choice(np.flatnonzero(np.array(train.categories) == c),
                                           size=8, replace=False) for c in ('GLI', 'MEN', 'MET')])
    samples = []
    for i in selected:
        x, y = train.get(i)
        core, features, margin = extract(x, net, pseudo)
        truth = y[core]
        valid = np.flatnonzero((truth == 1) | (truth == 3))
        if len(valid):
            idx = rng.choice(valid, size=4096, replace=True)
            samples.append((features[idx], margin[idx], torch.from_numpy(truth[idx] == 3).float()))
    if not samples:
        raise ValueError('No annotated voxels inside predicted cores')
    data = tuple(torch.cat(group) for group in zip(*samples))
    base_loss = float(F.binary_cross_entropy_with_logits(data[1], data[2]))
    print(f'Train: {len(samples)}/24 cases, {len(data[2])} voxels; V3 BCE={base_loss:.5f}', flush=True)
    out = root / 'runs/light_heads'
    out.mkdir(exist_ok=True, parents=True)
    models, losses = {}, {'v3': base_loss}
    for name, width in HEADS.items():
        models[name], losses[name] = fit_head(*data, width)
        torch.save(models[name].state_dict(), out / f'{name}.pt')
        print(f'{name}: BCE={losses[name]:.5f}', flush=True)
    rows = []
    with torch.no_grad():
        for i in range(len(val)):
            x, y = val.get(i)
            core, features, margin = extract(x, net, pseudo)
            truth = y[core]
            counts = np.bincount(y.ravel(), minlength=4)
            row = {'v3': score(truth, margin.numpy() > 0, counts)}
            for name, model in models.items():
                pred = margin + model(features[:, :HEADS[name]]).squeeze(1)
                row[name] = score(truth, pred.numpy() > 0, counts)
            rows.append(row)
            if (i + 1) % 14 == 0:
                print(f'Validation: {i+1}/{len(val)}', flush=True)
    report = dict(seed=SEED, base='romebrats_V3__128__seed0', subset='t1n+t2w+t2f',
                  train_selected=len(selected), train_used=len(samples), train_samples=len(data[2]),
                  train_bce=losses, validation=len(rows),
                  parameters={k: sum(p.numel() for p in m.parameters()) for k, m in models.items()},
                  week12=summarize(rows, 'v3', 'voxel'), week13=summarize(rows, 'voxel', 'spatial'),
                  spatial_vs_v3=summarize(rows, 'v3', 'spatial'),
                  elapsed_seconds=round(time.monotonic() - start, 2),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root)
