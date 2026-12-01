"""Download BraTS 2023 3D (GLI/MEN/MET) from public Kaggle mirrors straight into a Modal Volume.

Run:   MODAL_PROFILE=endercreeper7590 modal run download_brats3d.py
       MODAL_PROFILE=endercreeper7590 modal run download_brats3d.py --only anjaneyaprawin/meningits-part1
Out:   volume brats3d -> /{GLI,MEN,MET}/<prefix>/<prefix>-{t1n,t1c,t2w,t2f,seg}.nii.gz

Each .nii is gzipped on the way in (~10x smaller, nibabel reads .nii.gz directly).
Re-running skips files already in the volume.
"""
import os

import modal

GROUPS = [  # one container per group; both MEN mirrors share one so duplicate patients never race
    ["aiocta/brats2023-part-1"],
    ["aiocta/brats2023-part-2zip"],
    ["nicozoro56/brats2023"],
    ["maprawin/meningits-part2", "rishisaiteja/brats-men", "anjaneyaprawin/meningits-part1"],
]

app = modal.App("brats3d-download")
vol = modal.Volume.from_name("brats3d", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.11")


def compress(zip_path, member, out):
    import gzip
    import shutil
    import zipfile

    tmp = out + ".partial"  # rename at the end so a crash never leaves a half file that gets skipped
    with zipfile.ZipFile(zip_path) as z, z.open(member) as src:
        if member.endswith(".gz"):
            with open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
        else:
            with gzip.open(tmp, "wb", compresslevel=1) as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
    os.replace(tmp, out)


@app.function(image=image, volumes={"/vol": vol}, cpu=8, memory=8192, timeout=6 * 3600)
def fetch(refs):
    import shutil
    import urllib.request
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    for ref in refs:
        zip_path = "/tmp/archive.zip"
        print(f"[{ref}] downloading")
        with urllib.request.urlopen(f"https://www.kaggle.com/api/v1/datasets/download/{ref}") as r, open(zip_path, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
        print(f"[{ref}] {os.path.getsize(zip_path) / 1e9:.1f} GB zip, compressing into volume")

        jobs = []
        with zipfile.ZipFile(zip_path) as z:
            for m in z.namelist():
                name = os.path.basename(m)
                if not (name.startswith("BraTS-") and name.endswith((".nii", ".nii.gz"))):
                    continue
                prefix = "-".join(name.split("-")[:4])  # BraTS-GLI-00000-000
                out_dir = f"/vol/{prefix.split('-')[1]}/{prefix}"
                out = f"{out_dir}/{name.removesuffix('.gz')}.gz"
                if os.path.exists(out):
                    continue
                os.makedirs(out_dir, exist_ok=True)
                jobs.append((m, out))
        # zlib releases the GIL, so threads use all cores
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(lambda j: compress(zip_path, *j), jobs))
        os.remove(zip_path)
        vol.commit()
        print(f"[{ref}] done, {len(jobs)} files written")


@app.function(image=image, volumes={"/vol": vol})
def summary():
    total = 0
    for cat in ("GLI", "MEN", "MET"):
        root = f"/vol/{cat}"
        pats = sorted(os.listdir(root)) if os.path.isdir(root) else []
        incomplete = [p for p in pats if len(os.listdir(f"{root}/{p}")) != 5]
        size = sum(os.path.getsize(f"{root}/{p}/{f}") for p in pats for f in os.listdir(f"{root}/{p}"))
        total += size
        print(f"{cat}: {len(pats)} patients, {size / 1e9:.1f} GB, incomplete={incomplete[:5]}{'...' if len(incomplete) > 5 else ''}")
    print(f"TOTAL {total / 1e9:.1f} GB")


@app.local_entrypoint()
def main(skip_download: bool = False, only: str = ""):
    """--only a/b,c/d downloads just those refs (skips re-downloading zips already in the volume)."""
    groups = GROUPS
    if only:
        wanted = set(only.split(","))
        groups = [g for g in ([r for r in g if r in wanted] for g in GROUPS) if g]
    if not skip_download:
        list(fetch.map(groups))
    summary.remote()
