"""Kaggle CPU kernel: build prep/<prefix>.npz for the 387 dataset.csv patients from the public BraTS 2023 mirrors.

Identical to pipeline3d.prep: crop to the non-zero brain box, z-score each modality over brain voxels,
x float16 [4, D, H, W] in order t1n, t1c, t2w, t2f; y uint8 labels 0-3. SPLIT is filled in by build_kernels.py.
"""
import csv
import io
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SPLIT = "__SPLIT__"
MODS = ["t1n", "t1c", "t2w", "t2f"]
OUT = "/kaggle/working/prep"


def index_files(root="/kaggle/input"):
    """(prefix, modality) -> path. Some mirrors store x.nii as a directory holding the file; handle both."""
    files = {}
    for d, dirs, fs in os.walk(root):
        for name in fs + dirs:
            if not (name.startswith("BraTS-") and name.endswith((".nii", ".nii.gz"))):
                continue
            path = os.path.join(d, name)
            if os.path.isdir(path):
                inner = [f for f in os.listdir(path) if f.endswith((".nii", ".nii.gz"))]
                if not inner:
                    continue
                path = os.path.join(path, inner[0])
            stem = name.removesuffix(".gz").removesuffix(".nii")
            parts = stem.split("-")
            files.setdefault(("-".join(parts[:4]), parts[4]), path)
    return files


def prep(job):
    import nibabel as nib
    prefix, paths = job
    x = np.stack([nib.load(paths[m]).get_fdata(dtype=np.float32) for m in MODS])
    y = np.asarray(nib.load(paths["seg"]).dataobj).astype(np.uint8)
    nz = np.argwhere((x != 0).any(0) | (y > 0))
    sl = tuple(slice(a, b) for a, b in zip(nz.min(0), nz.max(0) + 1))
    x, y = x[(slice(None),) + sl], y[sl]
    brain = (x != 0).any(0)
    for m in range(4):
        v = x[m][brain]
        x[m] = np.where(brain, (x[m] - v.mean()) / (v.std() + 1e-6), 0)
    np.savez(f"{OUT}/{prefix}.npz", x=x.astype(np.float16), y=y)
    return prefix, tuple(y.shape), sorted(np.unique(y).tolist())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(io.StringIO(SPLIT)))
    files = index_files()
    print(f"indexed {len(files)} nii files under /kaggle/input", flush=True)
    jobs, missing = [], []
    for r in rows:
        paths = {m: files.get((r["prefix"], m)) for m in MODS + ["seg"]}
        if None in paths.values():
            missing.append((r["prefix"], [m for m, p in paths.items() if p is None]))
        else:
            jobs.append((r["prefix"], paths))
    assert not missing, f"{len(missing)} patients incomplete: {missing[:10]}"
    with ProcessPoolExecutor(4) as ex:
        for i, (p, shape, labels) in enumerate(ex.map(prep, jobs)):
            if i % 25 == 0:
                print(i, p, shape, labels, flush=True)
    with open(f"{OUT}/split.csv", "w") as f:
        f.write(SPLIT)
    size = sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT)) / 1e9
    print(f"done: {len(jobs)} patients, {size:.1f} GB in {OUT}", flush=True)
