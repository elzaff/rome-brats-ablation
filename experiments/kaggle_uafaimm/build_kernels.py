"""Write the three Kaggle kernel folders (prep, train-a, train-b) into kaggle_uafaimm/build/.

Usage:  python build_kernels.py smoke|full
Push:   kaggle kernels push -p build/prep
        kaggle kernels push -p build/train-a --accelerator NvidiaTeslaT4   (after prep finished)
        kaggle kernels push -p build/train-b --accelerator NvidiaTeslaT4   (after train-a finished)
        kaggle kernels push -p build/train-c --accelerator NvidiaTeslaT4   (after train-b finished)
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
USER = "elzaff"
MIRRORS = ["aiocta/brats2023-part-1", "aiocta/brats2023-part-2zip", "nicozoro56/brats2023",
           "anjaneyaprawin/meningits-part1", "maprawin/meningits-part2", "rishisaiteja/brats-men"]


def kernel(slug, code_name, code, gpu, sources=(), datasets=()):
    d = os.path.join(HERE, "build", slug.removeprefix("kp-uafaimm-"))
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, code_name), "w", encoding="utf-8").write(code)
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": code_name, "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": list(datasets), "competition_sources": [],
            "kernel_sources": [f"{USER}/{s}" for s in sources], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print("wrote", d)


def main(mode):
    assert mode in ("smoke", "full")
    rows = csv.DictReader(open(os.path.join(HERE, "..", "brain_segmentation", "dataset.csv"), encoding="utf-8"))
    split = "prefix,category,split\n" + "".join(f"{r['prefix']},{r['category']},{r['split']}\n" for r in rows)
    prep = open(os.path.join(HERE, "prep.py"), encoding="utf-8").read().replace('"__SPLIT__"', repr(split))
    kernel("kp-uafaimm-prep", "prep.py", prep, False, datasets=MIRRORS)
    body = open(os.path.join(HERE, "uafaimm.py"), encoding="utf-8").read()
    stages = (("A", ["kp-uafaimm-prep"]),
              ("B", ["kp-uafaimm-prep", "kp-uafaimm-train-a"]),
              ("C", ["kp-uafaimm-prep", "kp-uafaimm-train-a", "kp-uafaimm-train-b"]))
    for stage, sources in stages:
        code = body.replace('os.environ.get("UAF_STAGE", "A")', repr(stage)).replace(
            'os.environ.get("UAF_MODE", "smoke")', repr(mode))
        kernel(f"kp-uafaimm-train-{stage.lower()}", f"uafaimm_{stage.lower()}.py", code, True, sources=sources)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")
