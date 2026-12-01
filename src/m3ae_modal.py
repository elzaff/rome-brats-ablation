"""Official M3AE (Liu et al., AAAI 2023) on BraTS 2023 with the same 387-patient split as pipeline3d.py, on Modal.

Code: github.com/ccarliu/m3ae @ fdb2800, vendored in third_party/m3ae. Changes there: BRATS_ROOT env var
(dataset/brats.py), M3AE_PRETRAIN_CKPT env var (train_18.py), split files = brain_segmentation/dataset.csv.
Training commands are pre.sh / run.sh with only --epochs/--val/--workers changed; evaluation mirrors
test_18_smu.py (model build, strict=False load, mask_modal, utils.inference, post_trans) and scores with the
same region rules as pipeline3d.py so the result drops into web/results3d.json.

Data: volume brats3d must exist in the workspace first (MODAL_PROFILE=<p> modal run download_brats3d.py).
Run:  MODAL_PROFILE=akun1gta5 modal run --detach m3ae_modal.py --pre-epochs 2 --ft-epochs 3 --n-test 2 --tag smoke
      MODAL_PROFILE=akun1gta5 modal run --detach m3ae_modal.py --pre-epochs 30 --ft-epochs 30 --tag hemat30
Fetch: MODAL_PROFILE=akun1gta5 modal volume get brats3d-ablation runs/m3ae_official__<tag>.json web/ --force
"""
import itertools
import json
import os
import subprocess
import sys
import time

import modal

MODS = ["t1n", "t1c", "t2w", "t2f"]
OFFICIAL = ["t1", "t1ce", "t2", "flair"]  # same channel order as MODS: t1n->t1, t1c->t1ce, t2w->t2, t2f->flair
SUBSETS = sorted((c for k in range(1, 5) for c in itertools.combinations(range(4), k)), key=lambda c: (-len(c), c))
GPU = "A100-40GB"
ROOT = "/out/m3ae_data"  # BraTS2018-style tree the official loader globs: HGG/Brats18_<id>/Brats18_<id>_<mod>.nii.gz
RUNS = "/out/m3ae_runs"

app = modal.App("brats3d-m3ae")
raw = modal.Volume.from_name("brats3d")
vol = modal.Volume.from_name("brats3d-ablation", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.10")  # oldest Modal allows; torch 1.12 / monai 0.8 have cp310 wheels
    .pip_install("setuptools==59.5.0")  # torch 1.12 tensorboard import needs distutils.version
    .pip_install("torch==1.12.1+cu113", extra_index_url="https://download.pytorch.org/whl/cu113")
    .pip_install("monai==0.8.1", "numpy==1.21.6", "scipy==1.7.3", "SimpleITK==2.2.1", "nibabel==4.0.2",
                 "scikit-learn==1.0.2", "medpy==0.4.0", "pandas==1.3.5", "pyyaml", "tensorboard==2.11.2",
                 "matplotlib==3.5.3", "einops", "yacs")
    .add_local_file("brain_segmentation/dataset.csv", "/data/dataset.csv")
    .add_local_dir("third_party/m3ae", "/m3ae")
)


@app.function(image=image, volumes={"/raw": raw, "/out": vol}, cpu=2, memory=4096, timeout=1800)
def prep(prefix: str):
    """Copy the 4 sequences under official names; seg relabelled ET 3 -> 4 (BraTS 2023 -> 2018 convention)."""
    import shutil

    import nibabel as nib
    import numpy as np

    d = f"{ROOT}/HGG/Brats18_{prefix}"
    if os.path.exists(f"{d}/Brats18_{prefix}_seg.nii.gz"):  # seg is written last, so its presence = patient done
        return
    src = f"/raw/{prefix.split('-')[1]}/{prefix}/{prefix}"
    os.makedirs(d, exist_ok=True)
    for m, o in zip(MODS, OFFICIAL):
        shutil.copyfile(f"{src}-{m}.nii.gz", f"{d}/Brats18_{prefix}_{o}.nii.gz")
    seg = nib.load(f"{src}-seg.nii.gz")
    y = np.asarray(seg.dataobj).astype(np.uint8)
    y[y == 3] = 4
    hdr = seg.header.copy()
    hdr.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(y, seg.affine, hdr), f"{d}/Brats18_{prefix}_seg.nii.gz")
    vol.commit()


def _run(cmd, env):
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd="/m3ae", env=env, check=True)
    return time.time() - t0


@app.function(image=image, gpu=GPU, cpu=16, memory=65536, volumes={"/out": vol}, timeout=24 * 3600)
def train(tag: str, pre_epochs: int, ft_epochs: int):
    """pre.sh then run.sh. Fine-tune runs with --val ft_epochs: the official 4-scenario validation runs once, at
    the last epoch, which also saves that checkpoint (--val 0 calls an undefined get_datasets_train upstream).
    So it is scored at its last epoch like every pipeline3d.py run; the paper keeps the best of many validations."""
    assert ft_epochs >= 3, "official validation only runs when epoch > 1"
    vol.reload()
    os.makedirs(RUNS, exist_ok=True)
    if not os.path.lexists("/m3ae/runs"):
        os.symlink(RUNS, "/m3ae/runs")  # official code saves under ./runs/<exp_name>/
    env = {**os.environ, "BRATS_ROOT": ROOT, "PYTHONUNBUFFERED": "1"}
    pre, ft = f"{tag}_pre", f"{tag}_ft"
    py = [sys.executable, "-u"]
    pre_val = 50 if pre_epochs % 50 == 0 else pre_epochs  # pretrain only checkpoints when (epoch+1) % val == 0
    env["M3AE_PRETRAIN_CKPT"] = f"{RUNS}/{pre}/model_1model_best_{pre_epochs - 1}.pth.tar"
    pre_sec = 0.0
    if not os.path.exists(env["M3AE_PRETRAIN_CKPT"]):  # rerun of the same tag reuses the finished pretrain
        pre_sec = _run(py + ["pretrain.py", "--dataset", "brats18", "--mdp", "3", "--mask_ratio", "0.875", "--batch-size", "2",
                             "--lr", "0.0003", "--exp_name", pre, "--epochs", str(pre_epochs), "--val", str(pre_val),
                             "--workers", "16"], env)  # official loader decodes 5 full nii.gz per sample: CPU-bound
        vol.commit()
    ft_sec = _run(py + ["train_18.py", "--batch-size", "2", "--lr", "0.0003", "--model_type", "cnnnet", "--seed", "500",
                        "--weight_kl", "0.1", "--feature_level", "2", "--epochs", str(ft_epochs), "--mdp", "3",
                        "--val", str(ft_epochs), "--wd", "0.0001", "--deep_supervised", "True", "--patch_shape", "128",
                        "--exp_name", ft, "--workers", "16"], env)  # official loader decodes 5 full nii.gz per sample: CPU-bound
    vol.commit()
    return {"ckpt": f"{RUNS}/{ft}/model_1model_best_{ft_epochs - 1}.pth.tar", "pre_sec": pre_sec, "ft_sec": ft_sec}


def region_dice(pred, gt):
    """pred/gt: bool (3, Z, Y, X) official channels ET, TC, WT. NCR = TC minus ET, ED = WT minus TC.
    NaN when the region is absent in GT, as in pipeline3d.region_dice."""
    et, tc, wt = pred
    get, gtc, gwt = gt
    pairs = {"NCR": (tc & ~et, gtc & ~get), "ED": (wt & ~tc, gwt & ~gtc), "ET": (et, get), "TC": (tc, gtc), "WT": (wt, gwt)}
    return {k: float("nan") if g.sum() == 0 else float(2 * (p & g).sum() / (p.sum() + g.sum())) for k, (p, g) in pairs.items()}


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, volumes={"/out": vol}, timeout=6 * 3600)
def evaluate(ckpt: str, n_test: int = 0, tag: str = "smoke"):
    """test_18_smu.py inference on the test patients for all 15 subsets."""
    os.chdir("/m3ae")
    sys.path.insert(0, "/m3ae")
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from monai.data import decollate_batch

    from dataset.brats import Brats
    from model.Unet import Unet_missing
    from utils import inference, post_trans

    vol.reload()
    model = nn.DataParallel(Unet_missing(input_shape=[128, 128, 128], out_channels=3, mdp=3, init_channels=16,
                                         pre_train=False, patch_shape=128))
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"], strict=False)
    print("missing keys", len(res.missing_keys), "unexpected keys", len(res.unexpected_keys), flush=True)
    model = model.cuda().eval()

    df = pd.read_csv("/data/dataset.csv")
    df = df[df.split == "test"].reset_index(drop=True)
    if n_test:
        df = df.head(n_test)
    ds = Brats([Path(f"{ROOT}/HGG/Brats18_{p}") for p in df.prefix], training=False, normalisation="minmax")
    t0 = time.time()
    results = []
    for s in SUBSETS:
        model.module.mask_modal = [i for i in range(4) if i not in s]  # official: indices of the MISSING modalities
        cases = []
        for i in range(len(ds)):
            d = ds[i]
            with torch.no_grad():
                out = inference(d["image"][None].cuda(), model)
            pred = post_trans(decollate_batch(out)[0]).cpu().numpy().astype(bool)
            cases.append(region_dice(pred, d["label"].numpy().astype(bool)))
        keys = list(cases[0])
        results.append({
            "subset": "+".join(MODS[i] for i in s), "n_mods": len(s),
            "dice": {k: float(np.nanmean([c[k] for c in cases])) for k in keys},
            "per_category": {cat: {k: float(np.nanmean([c[k] for c, cc in zip(cases, df.category) if cc == cat]))
                                   for k in keys} for cat in sorted(df.category.unique())},
            "per_case": [{"prefix": p, **c} for p, c in zip(df.prefix, cases)],
        })
        print(results[-1]["subset"], {k: round(v, 3) for k, v in results[-1]["dice"].items()}, flush=True)
    full = results[0]["dice"]
    for r in results:
        r["rel_drop"] = {k: (full[k] - r["dice"][k]) / full[k] * 100 if full[k] else float("nan") for k in full}
    out = {"results": results, "eval_sec": time.time() - t0}
    os.makedirs("/out/runs", exist_ok=True)
    with open(f"/out/runs/m3ae_official__{tag}.eval.json", "w") as f:  # survives a dead local client
        f.write(json.dumps(out).replace("NaN", "null"))
    vol.commit()
    return out


@app.function(image=image, volumes={"/out": vol}, timeout=24 * 3600)
def run_all(tag: str, pre_epochs: int, ft_epochs: int, n_test: int = 0):
    """Whole experiment server-side, so a dead laptop client cannot cancel it (hemat30 on endercreeper7590 was
    cancelled at pretrain epoch 23/30 when the local client was killed). Writes /out/runs/m3ae_official__<tag>.json."""
    import pandas as pd

    list(prep.map(list(pd.read_csv("/data/dataset.csv").prefix)))  # skips patients already prepared
    t = train.remote(tag, pre_epochs, ft_epochs)
    print("trained", t, flush=True)
    ev = evaluate.remote(t["ckpt"], n_test, tag)
    run = {"model": "m3ae_official", "mode": tag, "iters": None, "n_test": n_test, "crop": 128, "gpu": GPU,
           "pre_epochs": pre_epochs, "ft_epochs": ft_epochs, "sec_per_it": None,
           "train_sec": t["pre_sec"] + t["ft_sec"], "pre_sec": t["pre_sec"], "ft_sec": t["ft_sec"],
           "eval_sec": ev["eval_sec"], "history": [], "results": ev["results"]}
    vol.reload()
    with open(f"/out/runs/m3ae_official__{tag}.json", "w") as f:
        f.write(json.dumps(run).replace("NaN", "null"))  # ponytail: no string field contains "NaN"
    vol.commit()
    print(f"pretrain {t['pre_sec'] / pre_epochs:.0f} s/epoch, finetune {t['ft_sec'] / ft_epochs:.0f} s/epoch, "
          f"eval {ev['eval_sec']:.0f} s", flush=True)
    print("full:", {k: round(v, 3) for k, v in ev["results"][0]["dice"].items()}, flush=True)


@app.local_entrypoint()
def main(tag: str = "smoke", pre_epochs: int = 2, ft_epochs: int = 3, n_test: int = 0):
    """Use with `modal run --detach`: spawns run_all and exits at once, nothing stays on the laptop."""
    call = run_all.spawn(tag, pre_epochs, ft_epochs, n_test)
    print(f"spawned run_all {call.object_id}; fetch: modal volume get brats3d-ablation runs/m3ae_official__{tag}.json web/ --force")
