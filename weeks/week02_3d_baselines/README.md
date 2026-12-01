# Week 2 — 3D Volumetric Missing-Modality Benchmark

**Periode:** Awal Oktober 2026 (s/d 6 Okt)  
**Fokus:** Migrasi penuh dari 2D ke volume 3D BraTS 2023 (`96³` patch, 8.000 iterasi) dan benchmark 8 konfigurasi 3D.

---

## Ringkasan & Tujuan

- Mengunduh volume 3D BraTS 2023 (GLI/MEN/MET) ke Modal volume `brats3d` dan membuat preprocessing z-score per sekuens dalam brain mask (`src/download_brats3d.py`, `src/pipeline3d.py`).
- Membandingkan 6 arsitektur 3D populer secara adil pada split identik (`270 train / 56 val / 61 test`, 15 kombinasi sekuens, seed 0).
- Membangun viewer 3D (`web/index3d.html`) beserta contoh visualisasi per pasien (`web/examples3d.json`).

---

## Hasil Utama (3D, 61 Pasien Uji, Dice %)

Sumber terverifikasi: [`web/results3d.json`](../../web/results3d.json) (8 run, 8.000 iterasi, seed 0).

| Model 3D | Mode | 4-Seq ET | 4-Seq TC | 4-Seq WT | S2 ET (no T1c) | S2 TC | S2 WT | S2 NCR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unet3d` | `baseline` | 71.0 | 73.7 | 80.1 | 6.3 | 18.2 | 69.1 | 19.6 |
| `unet3d` | `adaptive` | 69.7 | 71.2 | 78.9 | 33.5 | 42.4 | 71.8 | 28.2 |
| `unet3d` | `kd` | 69.9 | 71.3 | 79.4 | 31.2 | 39.7 | 71.8 | 26.4 |
| `hemis3d` | `adaptive` | 69.5 | 71.8 | 78.8 | 35.8 | 44.6 | 72.4 | **28.4** |
| `rfnet3d` | `adaptive` | 69.2 | 71.8 | 77.6 | **36.6** | **44.9** | 70.9 | 27.8 |
| `mmformer3d` | `adaptive` | 69.9 | 71.8 | 79.2 | 34.9 | 43.9 | 71.4 | 27.7 |
| `shaspec3d` | `adaptive` | 71.8 | **73.9** | **80.1** | 34.8 | 43.3 | 71.5 | 28.0 |
| `m3ae` | `adaptive` | **71.9** | 72.9 | 79.0 | 35.9 | 44.3 | **73.2** | 28.1 |

---

## Notes & Temuan

- **Gap 2D vs 3D sangat nyata:** Pada evaluasi volume 3D penuh, S2 ET berada di kisaran **33.5–36.6%** (vs ~48–50% di slice 2D), menegaskan bahwa segmentasi ET tanpa T1c di 3D jauh lebih menantang karena ukuran lesi kecil dan rasio kelas ekstrem.
- **Kandidat arsitektur terbaik:** `m3ae` (4-seq ET 71.9%, S2 WT 73.2%, S2 ET 35.9%) dan `rfnet3d` (S2 ET 36.6%, S2 TC 44.9%) menjadi dua tulang punggung utama.
- **KD naif (`unet3d:kd`) gagal menaikkan S2 ET** (turun 33.5 → 31.2%) — konsisten dengan temuan literatur HAD-Net bahwa distilasi logit tanpa fokus kelas tidak membantu ET.

---

## Artefak & Kode

- Catatan Belajar 3D: [`BELAJAR_3D.md`](BELAJAR_3D.md)
- Pipeline 3D & Downloader: [`src/pipeline3d.py`](../../src/pipeline3d.py), [`src/download_brats3d.py`](../../src/download_brats3d.py)
- Hasil JSON: [`web/results3d.json`](../../web/results3d.json)
- Web Viewer 3D: [`web/index3d.html`](../../web/index3d.html)

---

## Plan Next Week

Lanjut ke **[Week 3 — Official M3AE Reproduction & Audit](../week03_official_m3ae/README.md)**:
1. Sesuai arahan mentor, fokus ke satu model SOTA (`M3AE`, AAAI 2023) dan jalankan kode resmi penulis (`github.com/ccarliu/m3ae`) pada split BraTS 2023 yang sama.
2. Bandingkan secara ketat performa kode resmi vs implementasi ringkas `pipeline3d.py` pada anggaran komputasi terbatas.
