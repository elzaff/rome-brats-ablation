"""Wrap train.py into m3ae_curriculum.ipynb (+ kernel-metadata.json). Run after editing train.py:  python build_notebook.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

INTRO = """# M3AE + kurikulum skenario (missing modality, BraTS 2023 3D)

Dua run dengan model, data, augmentasi, loss, LR, dan jumlah iterasi yang **sama**. Satu-satunya beda: cara sequence dibuang saat fine-tune.

| Run | Modality dropout saat fine-tune (8.000 iterasi) |
|---|---|
| `uniform` (kontrol) | Seperti `pipeline3d.py`: 30% input lengkap, sisanya acak dari 15 kombinasi, sejak iterasi pertama |
| `curriculum` | Kombinasi yang boleh muncul bertambah mengikuti tabel skenario |

Jadwal kurikulum (persen iterasi fine-tune). Arahan mentor: T1c hilang = level tersulit.

| Iterasi | Kombinasi yang boleh muncul | Skenario yang mulai muncul |
|---|---|---|
| 0–10% | 4 sequence saja | Baseline |
| 10–30% | semua kombinasi yang masih memuat T1c (8) | S1 (tanpa T2f), S3 (T1n+T1c) |
| 30–50% | + T1n+T2w+T2f (9) | S2 (tanpa T1c) |
| 50–100% | semua 15, sama dengan kontrol | S4 (T1n+T2f), S5 (T1n) |

Pretrain M3AE (2.000 iterasi masked autoencoder) identik untuk kedua run.

**Sebelum Run All**
1. *Add Input → Notebooks →* `kp-uafaimm-prep` (output-nya berisi `prep/split.csv` + 387 file `.npz`, split 270/56/61 yang sama).
2. *Settings → Accelerator →* **GPU T4 x2** (dua run jalan paralel, satu per GPU). Dengan 1 GPU kedua run jalan berurutan.
3. *Settings → Internet →* On (untuk `pip install monai`).

Pembanding lama (Modal A100, bf16, satu seed): M3AE ringkas ET 4 sequence 71,9; ET skenario 2 35,9. Run `uniform` di sini mengulang setup itu di T4 (fp16), jadi pembanding yang adil untuk `curriculum` adalah run `uniform` di notebook ini.
"""

LAUNCH = """import os, subprocess, time
import torch

ITERS, N_TEST = 8000, 0          # smoke test dulu kalau mau: ITERS, N_TEST = 40, 2
MODES = ["uniform", "curriculum"]
n_gpu = torch.cuda.device_count()
print("GPU:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu, "aktifkan GPU di Settings -> Accelerator"


def launch(mode, gpu):
    log = open(f"/kaggle/working/{mode}.log", "w")
    return subprocess.Popen(["python", "train.py", mode, str(ITERS), str(N_TEST)], stdout=log,
                            stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})


def tail(mode, n=1):
    return "".join(open(f"/kaggle/working/{mode}.log").readlines()[-n:]).rstrip()


def watch(procs):
    while any(p.poll() is None for p in procs.values()):
        time.sleep(60 if N_TEST else 600)
        for m in procs:
            print(f"{m:10s} | {tail(m)}", flush=True)
    for m, p in procs.items():
        assert p.returncode == 0, f"{m} gagal:\\n{tail(m, 40)}"


if n_gpu >= 2:
    watch({m: launch(m, i) for i, m in enumerate(MODES)})
else:
    for m in MODES:
        watch({m: launch(m, 0)})
print("selesai")
"""

SUMMARY = """import json
import pandas as pd

SCEN = {"Baseline": "t1n+t1c+t2w+t2f", "S1 (-T2f)": "t1n+t1c+t2w", "S2 (-T1c)": "t1n+t2w+t2f",
        "S3 (T1n+T1c)": "t1n+t1c", "S4 (T1n+T2f)": "t1n+t2f", "S5 (T1n)": "t1n"}
runs = {m: json.load(open(f"/kaggle/working/runs/m3ae__{m}.json")) for m in MODES}
rows = []
for m, r in runs.items():
    by = {x["subset"]: x["dice"] for x in r["results"]}
    no_t1c = [x["dice"]["ET"] for x in r["results"] if "t1c" not in x["subset"]]
    for name, s in SCEN.items():
        rows.append({"run": m, "skenario": name, **{k: round(v * 100, 1) for k, v in by[s].items()}})
    rows.append({"run": m, "skenario": "rata2 ET 7 kombinasi tanpa T1c", "ET": round(sum(no_t1c) / 7 * 100, 1)})
    print(m, f"train {r['train_sec'] / 3600:.2f} h, {r['sec_per_it']:.3f} s/it, eval {r['eval_sec'] / 60:.0f} min")
df = pd.DataFrame(rows)
display(df.pivot(index="skenario", columns="run", values=["ET", "TC", "WT"]).reindex(list(SCEN) + ["rata2 ET 7 kombinasi tanpa T1c"]))
df.to_csv("/kaggle/working/summary.csv", index=False)
"""


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c |= {"execution_count": None, "outputs": []}
    return c


train = open(os.path.join(HERE, "train.py"), encoding="utf-8").read()
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [cell("markdown", INTRO),
                cell("code", "!pip install -q --no-deps monai==1.5.2"),
                cell("code", "%%writefile train.py\n" + train),
                cell("code", LAUNCH),
                cell("markdown", "## Hasil (Dice %, 61 pasien uji)"),
                cell("code", SUMMARY)]}
json.dump(nb, open(os.path.join(HERE, "m3ae_curriculum.ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
meta = {"id": "elzaff/kp-m3ae-curriculum", "title": "kp-m3ae-curriculum", "code_file": "m3ae_curriculum.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["elzaff/kp-uafaimm-prep"], "model_sources": []}
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=2)
print("wrote m3ae_curriculum.ipynb + kernel-metadata.json")
