"""Validation-only RFNet C readiness check, not an accuracy run.

On PC-D, run under nice + taskset with the project venv. Use --steps 1 first,
then --steps 100. The workspace supplies dataset.csv and data/brats2023/.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

S2 = (0, 2, 3)
VRAM_LIMIT_MIB = 16 * 1024
MODE = "x_w2_kd_ds_ema_sf_n"


def gpu_query(field: str, *, gpu: str | None = None, apps: bool = False) -> list[str]:
    query = "compute-apps" if apps else "gpu"
    result = subprocess.run(
        ["nvidia-smi", *(["-i", gpu] if gpu else []),
         f"--query-{query}={field}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    return result.stdout.splitlines()


def check_gpu_clients(gpu: str, idle_pid: int | None) -> None:
    allowed = {os.getpid(), idle_pid}
    if any(int(pid) not in allowed for pid in gpu_query("pid", gpu=gpu, apps=True)):
        raise RuntimeError("Another CUDA process is present; wait for an available slot.")


def read_case(root: Path, row: dict[str, str], subset: tuple[int, ...]):
    import nibabel as nib
    import numpy as np

    from pipeline3d import MODS

    prefix = row["prefix"]
    source = root / row["category"] / prefix
    images = [nib.load(source / f"{prefix}-{MODS[m]}.nii.gz") for m in subset]
    seg = nib.load(source / f"{prefix}-seg.nii.gz")
    ref = images[0]
    if len(ref.shape) != 3 or any(
        img.shape != ref.shape or not np.allclose(img.affine, ref.affine, rtol=0, atol=1e-4)
        for img in (*images[1:], seg)
    ):
        raise ValueError(f"MRI and mask must share a 3D grid in {prefix}")
    inputs = [img.get_fdata(dtype=np.float32) for img in images]
    if not all(np.isfinite(vol).all() for vol in inputs):
        raise ValueError(f"Nonfinite MRI intensity in {prefix}")
    brain = np.logical_or.reduce([x != 0 for x in inputs])
    if not brain.any():
        raise ValueError(f"No foreground signal in {prefix}")
    bounds = [np.flatnonzero(brain.any(axis=tuple(d for d in range(3) if d != axis)))
              for axis in range(3)]
    crop = tuple(slice(int(a[0]), int(a[-1]) + 1) for a in bounds)
    mask = brain[crop]
    x = np.zeros((4, *mask.shape), dtype=np.float16)
    for m, vol in zip(subset, inputs, strict=True):
        values = vol[crop][mask]
        x[m][mask] = (values - values.mean()) / (values.std() + 1e-6)
    y = np.asarray(seg.dataobj[crop])
    if not np.isin(y, (0, 1, 2, 3)).all():
        raise ValueError(f"Unexpected segmentation labels in {prefix}")
    return x, y.astype(np.uint8, copy=False)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, default=Path.cwd())
    cli.add_argument("--steps", type=int, choices=(1, 100, 200), default=1)
    cli.add_argument("--idle-service-pid", type=int)
    args = cli.parse_args()

    devices = gpu_query("uuid")
    if len(devices) != 1:
        raise RuntimeError("The pilot expects exactly one physical GPU")
    gpu = devices[0].strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    def check_admission() -> None:
        check_gpu_clients(gpu, args.idle_service_pid)
        utilization, free_mib = map(int, gpu_query("utilization.gpu,memory.free", gpu=gpu)[0].split(","))
        if utilization > 5 or free_mib < VRAM_LIMIT_MIB + 2048:
            raise RuntimeError(f"GPU not idle enough: utilization {utilization}%, free {free_mib} MiB")

    check_admission()

    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    from pipeline3d import CROP, _fit_model, build_model

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The pilot requires a BF16 CUDA device")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(VRAM_LIMIT_MIB * 1024**2 / total, device=0)

    root = args.workspace / "data/brats2023"
    with (args.workspace / "dataset.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] in ("train", "val")]
    train = [row for group in ("GLI", "MEN", "MET")
             for row in [r for r in rows if r["split"] == "train" and r["category"] == group][:4]]
    val = next(row for row in rows if row["split"] == "val")
    if len(train) != 12:
        raise ValueError("Expected four training cases per tumor group for the pilot")
    begin = time.perf_counter()
    xs, ys = zip(*(read_case(root, row, (0, 1, 2, 3)) for row in train))
    load_sec = time.perf_counter() - begin
    check_admission()

    def check_train_slot(step: int) -> None:
        if step % 10 == 0:
            check_gpu_clients(gpu, args.idle_service_pid)

    model, history, sec_per_step, train_sec = _fit_model(
        "rfnet3d", MODE, 8000, 0, xs, ys, None,
        microbatch=1, max_steps=args.steps, on_step=check_train_slot,
    )
    if history[-1]["iter"] != args.steps or not math.isfinite(history[-1]["loss"]):
        raise RuntimeError(f"Incomplete or nonfinite training result: {history[-1]}")
    check_gpu_clients(gpu, args.idle_service_pid)

    with tempfile.TemporaryDirectory(dir=args.workspace) as tmp:
        checkpoint = Path(tmp) / "rfnet.pt"
        torch.save(model.state_dict(), checkpoint)
        checkpoint_mib = checkpoint.stat().st_size / 1024**2
        del model
        model = build_model("rfnet3d", ds=True).eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        model.cuda()
        x, y = read_case(root, val, S2)
        if np.count_nonzero(x[1]):
            raise RuntimeError("S2 input must not contain T1c")
        last_slot_check = 0.0

        def predict(patch):
            nonlocal last_slot_check
            now = time.monotonic()
            if now - last_slot_check >= 2:
                check_gpu_clients(gpu, args.idle_service_pid)
                last_slot_check = now
            return model(patch)

        start = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logit = sliding_window_inference(
                torch.from_numpy(x)[None].float(), (CROP,) * 3, 1,
                predict, overlap=0.25, mode="gaussian", sw_device="cuda", device="cpu",
            )
            if logit.shape != (1, 4, *y.shape) or not torch.isfinite(logit).all().item():
                raise RuntimeError("Invalid validation logits after checkpoint reload")
        eval_sec = time.perf_counter() - start

    print(json.dumps({
        "mode": MODE, "gpu": torch.cuda.get_device_name(0), "crop": CROP,
        "cpu_affinity": len(os.sched_getaffinity(0)), "microbatch": 1, "accumulation": 2,
        "train_cases": len(train), "optimizer_steps": args.steps, "load_sec": load_sec,
        "loss": history[-1]["loss"], "train_sec": train_sec, "sec_per_step": sec_per_step,
        "validation_cases": 1, "validation_subset": "t1n+t2w+t2f", "eval_sec": eval_sec,
        "checkpoint_reloaded": True, "checkpoint_mib": checkpoint_mib,
        "cuda_allocator_limit_mib": VRAM_LIMIT_MIB,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
