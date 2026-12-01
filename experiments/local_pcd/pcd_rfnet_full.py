"""Full local RFNet ablation run for PC-D; never starts unless GPU/RAM guards pass.

One model, one seed, 8,000 optimizer steps, all train patients, validation-only
ET calibration, then all 61 test patients across all 15 modality subsets. No TTA.
Run from pcd-rfnet-full-run/ in tmux; --workspace defaults to its parent.
Pilot runner remains separate.
"""

import argparse
import csv
import io
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

MODE_B = "x_w2_kd_ds_ema_sf"
MODE_C = "x_w2_kd_ds_ema_sf_n"
MODES = (MODE_B, MODE_C)
EXPECTED_CSV_SHA256 = "fac1e2f19d332529aed7bc6edd508daa747e156cdc559566b8899691c83ab78d"
VRAM_LIMIT_MIB = 16 * 1024
MIN_FREE_VRAM_MIB = VRAM_LIMIT_MIB + 2 * 1024
MIN_START_RAM_MIB = 14 * 1024
MIN_REMAINING_RAM_MIB = 4 * 1024
MIN_FREE_DISK_MIB = 5 * 1024
TRAIN_STEPS = 8000


def nvidia_query(query: str, *, gpu: str | None = None, compute_apps: bool = False) -> list[list[str]]:
    kind = "compute-apps" if compute_apps else "gpu"
    result = subprocess.run(
        ["nvidia-smi", *( ["-i", gpu] if gpu else []), f"--query-{kind}={query}",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    return [next(csv.reader([line], skipinitialspace=True)) for line in result.stdout.splitlines()
            if line.strip() and "no running processes" not in line.lower()]


def gpu_clients(gpu: str) -> dict[int, int | None]:
    rows = nvidia_query("pid,used_memory", gpu=gpu, compute_apps=True)
    return {int(row[0]): int(row[1]) if row[1].strip().isdigit() else None
            for row in rows if row[0].strip().isdigit()}


def memory_available_mib() -> int:
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("Cannot read MemAvailable from /proc/meminfo")


def admission(gpu: str) -> tuple[list[str], dict[str, object]]:
    row = nvidia_query("uuid,name,utilization.gpu,memory.free,memory.total,temperature.gpu", gpu=gpu)[0]
    uuid, name, util, free, total, temp = [v.strip() for v in row]
    clients = gpu_clients(uuid)
    unexpected = sorted(set(clients) - {os.getpid()})
    info = {
        "gpu": name, "gpu_uuid": uuid, "gpu_utilization_pct": int(util),
        "gpu_free_mib": int(free), "gpu_total_mib": int(total),
        "gpu_temperature_c": int(temp), "gpu_clients": clients,
        "ram_available_mib": memory_available_mib(),
    }
    failures = []
    if int(util) > 5:
        failures.append(f"GPU utilization {util}% exceeds 5% idle limit")
    if int(free) < MIN_FREE_VRAM_MIB:
        failures.append(f"GPU free memory {free} MiB is below {MIN_FREE_VRAM_MIB} MiB")
    if unexpected:
        failures.append(f"CUDA client(s) already present: {unexpected}")
    return failures, info


def check_training_slot(gpu: str) -> None:
    clients = gpu_clients(gpu)
    unexpected = sorted(set(clients) - {os.getpid()})
    if unexpected:
        raise RuntimeError(f"Another CUDA process appeared: PID(s) {unexpected}; stopping safely")
    free = int(nvidia_query("memory.free", gpu=gpu)[0][0])
    if free < 2 * 1024:
        raise RuntimeError(f"GPU reserve fell below 2 GiB ({free} MiB); stopping safely")
    if memory_available_mib() < 2 * 1024:
        raise RuntimeError("Host RAM reserve fell below 2 GiB; stopping safely")
def prepare_case(root: Path, row: dict[str, str], subset=(0, 1, 2, 3), crop_from_labels=False):
    import nibabel as nib
    import numpy as np

    from pipeline3d import CROP, MODS

    if not subset or len(set(subset)) != len(subset) or any(m not in range(4) for m in subset):
        raise ValueError(f"Invalid modality subset: {subset}")
    prefix = row["prefix"]
    base = root / row["category"] / prefix / prefix
    images = {m: nib.load(str(base.with_name(f"{prefix}-{MODS[m]}.nii.gz"))) for m in subset}
    seg_img = nib.load(str(base.with_name(f"{prefix}-seg.nii.gz")))
    ref = images[subset[0]]
    if len(ref.shape) != 3 or any(
        image.shape != ref.shape or not np.allclose(image.affine, ref.affine, rtol=0, atol=1e-4)
        for image in (*images.values(), seg_img)
    ):
        raise ValueError(f"MRI and segmentation grids differ: {prefix}")

    x = np.zeros((4, *ref.shape), dtype=np.float32)
    for m, image in images.items():
        x[m] = image.get_fdata(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite MRI intensity: {prefix}")
    y = np.asarray(seg_img.dataobj)
    if not np.isin(y, (0, 1, 2, 3)).all():
        raise ValueError(f"Unexpected segmentation labels: {prefix}")

    brain = (x != 0).any(0)
    if not brain.any():
        raise ValueError(f"No nonzero MRI voxels in available modalities: {prefix}")
    for m in subset:
        mask = x[m] != 0
        values = x[m][mask]
        if values.size:
            x[m][mask] = (values - values.mean()) / (values.std() + 1e-6)

    tumor = y > 0
    use_label_crop = crop_from_labels and tumor.any()
    crop_source = tumor if use_label_crop else brain
    bounds = [np.flatnonzero(crop_source.any(axis=tuple(d for d in range(3) if d != axis)))
              for axis in range(3)]
    if any(not len(b) for b in bounds):
        raise ValueError(f"Cannot derive crop bounds: {prefix}")
    if use_label_crop:
        margin = CROP // 2
        lo = [max(int(b[0]) - margin, 0) for b in bounds]
        hi = [min(int(b[-1]) + 1 + margin, y.shape[i]) for i, b in enumerate(bounds)]
    else:
        lo, hi = [int(b[0]) for b in bounds], [int(b[-1]) + 1 for b in bounds]
        tumor_bounds = [np.flatnonzero(tumor.any(axis=tuple(d for d in range(3) if d != axis)))
                        for axis in range(3)]
        if not crop_from_labels and any(
            len(b) and (b[0] < lo[i] or b[-1] >= hi[i]) for i, b in enumerate(tumor_bounds)
        ):
            raise ValueError(f"Segmentation extends outside MRI-derived crop: {prefix}")
    crop = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    return x[(slice(None),) + crop].astype(np.float16, order="C"), y[crop].astype(
        np.uint8, order="C", copy=True
    )


def read_manifest(workspace: Path) -> tuple[list[dict[str, str]], str]:
    csv_path = workspace / "dataset.csv"
    raw = csv_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_CSV_SHA256:
        raise ValueError(f"dataset.csv SHA-256 mismatch: {digest}")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")}
    if counts != {"train": 270, "val": 56, "test": 61}:
        raise ValueError(f"Unexpected split counts: {counts}")
    return rows, digest


def validate_files(root: Path, rows: list[dict[str, str]]) -> int:
    missing = []
    for row in rows:
        prefix = row["prefix"]
        base = root / row["category"] / prefix / prefix
        for suffix in ("t1n", "t1c", "t2w", "t2f", "seg"):
            path = base.with_name(f"{prefix}-{suffix}.nii.gz")
            if not path.is_file():
                missing.append(str(path))
                if len(missing) == 5:
                    break
        if missing:
            break
    if missing:
        raise FileNotFoundError("Missing dataset file(s): " + ", ".join(missing))
    return len(rows) * 5




def load_split(root: Path, rows: list[dict[str, str]], split: str):
    selected = [row for row in rows if row["split"] == split]
    xs, ys = [], []
    for i, row in enumerate(selected, 1):
        x, y = prepare_case(root, row, crop_from_labels=(split == "train"))
        xs.append(x)
        ys.append(y)
        if i % 25 == 0 or i == len(selected):
            print(f"loaded {split}: {i}/{len(selected)}", flush=True)
    return selected, xs, ys


def training_data_sha256(xs, ys) -> str:
    digest = hashlib.sha256()
    for x, y in zip(xs, ys, strict=True):
        for array in (x, y):
            if not array.flags.c_contiguous:
                raise ValueError("Training arrays must be C-contiguous before fingerprinting")
            digest.update(array.dtype.str.encode("ascii") + b"\0")
            digest.update(",".join(map(str, array.shape)).encode("ascii") + b"\0")
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()



def finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else float("nan")


def score_case(logit, y, bias: float, decode, region_dice) -> dict[str, float]:
    return region_dice(decode(logit, False, bias).numpy(), y)


def summarize(cases: list[dict[str, float]], rows: list[dict[str, str]]) -> dict[str, object]:
    keys = list(cases[0])
    return {
        "dice": {key: finite_mean([case[key] for case in cases]) for key in keys},
        "per_category": {
            category: {key: finite_mean([case[key] for case, row in zip(cases, rows, strict=True)
                                         if row["category"] == category]) for key in keys}
            for category in sorted({row["category"] for row in rows})
        },
        "per_case": [{"prefix": row["prefix"], **case} for row, case in zip(rows, cases, strict=True)],
    }


def sanitize(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
        json.dump(sanitize(payload), f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def save_checkpoint_atomic(torch, model, path: Path) -> None:
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    temp = Path(temp_name)
    try:
        torch.save(model.state_dict(), temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd().parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "full-runs")
    parser.add_argument("--mode", choices=MODES, default=MODE_C,
                        help="B=ET weighting; C=ET+NCR weighting. One run per invocation.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Check files/resources only; never train.")
    parser.add_argument("--resume", action="store_true", help="Resume from the saved optimizer checkpoint.")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("This runner requires Linux CPU affinity support")
    import fcntl
    if len(os.sched_getaffinity(0)) > 4:
        raise RuntimeError("Launch with taskset limiting this process to at most 4 CPUs")

    workspace = args.workspace.resolve()
    rows, dataset_sha = read_manifest(workspace)
    data_root = workspace / "data" / "brats2023"
    file_count = validate_files(data_root, rows)
    output_dir = args.output_dir.resolve()
    disk_path = output_dir
    while not disk_path.exists() and disk_path != disk_path.parent:
        disk_path = disk_path.parent
    free_disk_mib = shutil.disk_usage(disk_path).free // 1024**2

    devices = nvidia_query("uuid,name,utilization.gpu,memory.free,memory.total,temperature.gpu")
    if len(devices) != 1:
        raise RuntimeError(f"Expected one physical GPU, found {len(devices)}")
    gpu_uuid = devices[0][0].strip()
    failures, info = admission(gpu_uuid)
    if free_disk_mib < MIN_FREE_DISK_MIB:
        failures.append(f"Free disk {free_disk_mib} MiB is below {MIN_FREE_DISK_MIB} MiB")
    if info["ram_available_mib"] < MIN_START_RAM_MIB:
        failures.append(f"Available RAM {info['ram_available_mib']} MiB is below {MIN_START_RAM_MIB} MiB")
    report = {"mode": args.mode, "seed": args.seed, "steps": TRAIN_STEPS,
              "splits": {split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")},
              "dataset_csv_sha256": dataset_sha, "data_files_checked": file_count,
              "free_disk_mib": free_disk_mib, "admission_failures": failures, **info}
    print(json.dumps(report, sort_keys=True), flush=True)
    if args.dry_run:
        return
    if failures:
        raise RuntimeError("Admission denied; no training started: " + "; ".join(failures))
    run_name = f"rfnet3d__{args.mode}__seed{args.seed}"
    lock_file = (workspace / ".pcd-rfnet-full.lock").open("a")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        raise RuntimeError("Another full RFNet run holds the workspace lock") from None
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / f"{run_name}__training.pt"
    checkpoint_path = output_dir / f"{run_name}.pt"
    result_path = output_dir / f"{run_name}.json"
    if args.resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"No resumable training checkpoint: {state_path}")
        if result_path.exists():
            raise FileExistsError(f"Run is already complete: {result_path}")
    elif any(path.exists() for path in (state_path, checkpoint_path, result_path)):
        raise FileExistsError(f"Run artifacts already exist for {run_name}; use --resume or choose a new seed")

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    import numpy as np
    import torch
    from monai.inferers import sliding_window_inference

    from pipeline3d import CROP, SUBSETS, _fit_model, build_model, decode, region_dice

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("A30 must support BF16 for this run")
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(VRAM_LIMIT_MIB * 1024**2 / total_memory, device=0)

    if memory_available_mib() < MIN_START_RAM_MIB:
        raise RuntimeError("Available RAM fell below startup reserve before data loading")
    start_load = time.perf_counter()
    train_rows, xs, ys = load_split(data_root, rows, "train")
    load_sec = time.perf_counter() - start_load
    data_mib = sum(x.nbytes + y.nbytes for x, y in zip(xs, ys, strict=True)) / 1024**2
    hash_start = time.perf_counter()
    training_data_sha = training_data_sha256(xs, ys)
    fingerprint_sec = time.perf_counter() - hash_start
    available_after_load = memory_available_mib()
    print(
        f"train arrays {data_mib:.0f} MiB; hash {training_data_sha[:12]} in "
        f"{fingerprint_sec:.1f}s; RAM available {available_after_load} MiB",
        flush=True,
    )
    if available_after_load < MIN_REMAINING_RAM_MIB:
        raise RuntimeError("Training data loaded, but <4 GiB RAM remains; aborting before GPU training")

    failures, _ = admission(gpu_uuid)
    if failures:
        raise RuntimeError("GPU slot changed during data loading; no training started: " + "; ".join(failures))

    def train_slot(step: int) -> None:
        if step % 10 == 0:
            check_training_slot(gpu_uuid)

    model, history, sec_per_step, train_sec = _fit_model(
        "rfnet3d", args.mode, TRAIN_STEPS, args.seed, xs, ys, None,
        microbatch=1, on_step=train_slot, checkpoint_path=str(state_path),
        resume=args.resume, checkpoint_every=250,
        checkpoint_identity={
            "dataset_csv_sha256": dataset_sha,
            "training_data_sha256": training_data_sha,
        },
    )
    if not history or history[-1]["iter"] != TRAIN_STEPS or not math.isfinite(history[-1]["loss"]):
        raise RuntimeError(f"Training ended without a finite 8,000-step result: {history[-1:]}")
    check_training_slot(gpu_uuid)

    save_checkpoint_atomic(torch, model, checkpoint_path)
    del model, xs, ys

    model = build_model("rfnet3d", ds=True).cuda().eval()
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location="cpu"))
    last_slot_check = 0.0

    def infer(x, subset):
        nonlocal last_slot_check
        keep = torch.zeros(1, 4, 1, 1, 1, device="cuda")
        keep[:, list(subset)] = 1
        xt = torch.from_numpy(x).float()[None] * keep.cpu()

        def predict(patch):
            nonlocal last_slot_check
            now = time.monotonic()
            if now - last_slot_check >= 10:
                check_training_slot(gpu_uuid)
                last_slot_check = now
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                return model(patch)[:, :4]

        logits = sliding_window_inference(
            xt, (CROP,) * 3, 1, predict, overlap=0.25, mode="gaussian",
            sw_device="cuda", device="cpu",
        )
        if logits.shape != (1, 4, *x.shape[1:]) or not torch.isfinite(logits).all().item():
            raise RuntimeError("Invalid full-volume inference logits")
        return logits[0]

    t_eval = time.perf_counter()
    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]
    bias_grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    val_et = {bias: [] for bias in bias_grid}
    for i, row in enumerate(val_rows, 1):
        x, y = prepare_case(data_root, row, (0, 2, 3))
        logits = infer(x, (0, 2, 3))
        for bias in bias_grid:
            val_et[bias].append(score_case(logits, y, bias, decode, region_dice)["ET"])
        if i % 10 == 0 or i == len(val_rows):
            print(f"validation S2: {i}/{len(val_rows)}", flush=True)
    val_means = {str(bias): finite_mean(values) for bias, values in val_et.items()}
    best_bias = max(bias_grid, key=lambda bias: (val_means[str(bias)], -bias))
    del val_et

    results, results_cal = [], []

    for subset in SUBSETS:
        cases, cases_cal = [], []
        for i, row in enumerate(test_rows, 1):
            x, y = prepare_case(data_root, row, subset)
            logits = infer(x, subset)
            raw = score_case(logits, y, 0.0, decode, region_dice)
            calibrated = raw if 1 in subset or best_bias == 0 else score_case(
                logits, y, best_bias, decode, region_dice
            )
            cases.append(raw)
            cases_cal.append(calibrated)
            if i % 20 == 0 or i == len(test_rows):
                label = "+".join(("t1n", "t1c", "t2w", "t2f")[m] for m in subset)
                print(f"test {label}: {i}/{len(test_rows)}", flush=True)
        name = "+".join(("t1n", "t1c", "t2w", "t2f")[m] for m in subset)
        for out, values in ((results, cases), (results_cal, cases_cal)):
            out.append({"subset": name, "n_mods": len(subset), **summarize(values, test_rows)})

    for out in (results, results_cal):
        full = out[0]["dice"]
        for entry in out:
            entry["rel_drop"] = {
                key: (full[key] - entry["dice"][key]) / full[key] * 100
                if full[key] not in (0, None) else float("nan")
                for key in full
            }
    payload = {
        "run": run_name, "model": "rfnet3d", "mode": args.mode, "seed": args.seed,
        "iters": TRAIN_STEPS, "n_test": len(test_rows), "crop": CROP,
        "gpu": torch.cuda.get_device_name(0), "cpu_affinity": len(os.sched_getaffinity(0)),
        "microbatch": 1, "accumulation": 2, "cuda_allocator_limit_mib": VRAM_LIMIT_MIB,
        "preprocessing": "train crop from training labels + 48-voxel margin; validation/test crop from available MRI only; per-modality z-score",
        "dataset_csv_sha256": dataset_sha, "training_data_sha256": training_data_sha,
        "train_cases": len(train_rows), "validation_cases": len(val_rows),
        "load_sec": load_sec, "fingerprint_sec": fingerprint_sec, "data_mib": data_mib,
        "sec_per_it": sec_per_step, "train_sec": train_sec, "eval_sec": time.perf_counter() - t_eval,
        "history": history, "checkpoint": str(checkpoint_path),
        "training_state_checkpoint": str(state_path),
        "results": results, "results_cal": results_cal,
        "cal": {"val_et_s2": val_means, "b_star": best_bias},
    }
    write_json_atomic(result_path, payload)
    s2_et = next(entry["dice"]["ET"] for entry in results if entry["subset"] == "t1n+t2w+t2f")
    print(json.dumps({"result": str(result_path), "checkpoint": str(checkpoint_path),
                      "sec_per_it": sec_per_step, "train_sec": train_sec,
                      "eval_sec": payload["eval_sec"], "s2_et": s2_et},
                     allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
