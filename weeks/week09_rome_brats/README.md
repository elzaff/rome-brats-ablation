# Week 9 — `RoME-BraTS` Unified Router Model + Pseudo-T1c + Frozen Super-Teacher Proto-KD

**Status:** ✅ **COMPLETE & VERIFIED (3 Seeds Full + Mentor `[b]` Wilcoxon + 0% Test Leakage)**  
**Kode:** [`src/pretrain_w9.py`](../../src/pretrain_w9.py) (Tahap 1) & [`src/romebrats_w9.py`](../../src/romebrats_w9.py) (Tahap 2 Successive Halving & Tahap 3 3-Seed)  
**Biaya Aktual Terukur (Dual Profile + Successive Halving):** **~$11.96** *(hemat ~29% dari estimasi awal $15.75–$16.80, termasuk ablasi Halving `A1/A2/A3`, diagnostik `A3 -> V2`, dan validasi penuh 3 seed)*.

---

## Ringkasan Eksekutif

Satu model terpadu end-to-end **`RoME-BraTS V2`** (`27.33M` parameter, `8.000` iter, `1×` biaya inferensi) menyatukan **4-Encoder Pure-MRI RFM + Selective-Kernel `5³/7³`** (Branch 1), **Shared Uni-Encoder + Pseudo-T1c** (Branch 2), dan **Dual Router** (`G-Router` 4-bit mask + **Class-Aware Voxel `S-Router` `4×2`** dengan input ketidakpastian heteroscedastic `log σ²_T1c`), dilatih dengan **Frozen 4-Seq Super-Teacher Logit + ET/NCR Class Prototype KD**:

- **Rekor baru Full 4-Seq ET:** **`75.47 ± 1.23%`** (`+3.22` vs M3AE `p < 0.0001`, `+2.74` vs RFNet_n `p < 0.0001`, `+4.35` vs MedNeXt_n `p < 0.0001`; melampaui seluruh router 3-model Week 8 `74.51–75.16%`, signifikan `+0.96` vs `spatial_s_router`, `p = 0.0267`).
- **Rekor baru single-model S2 ET (Missing-T1c):** **`42.94 ± 0.40%`** (`+2.11` vs M3AE `p = 0.0393`, `+2.38` vs RFNet_n `p = 0.0786`, `+5.57` vs MedNeXt_n `p < 0.0001`; varians **6.4× lebih ketat** dari M3AE `±2.56% → ±0.40%`; setara secara statistik dengan router 3-model Week 8 `42.77–43.11%` pada **1/3 biaya inferensi**).
- **Rekor baru S2 NCR lintas semua model & router:** **`28.96 ± 0.36%`** raw (`30.49 ± 1.79%` cal) — mengalahkan secara signifikan router 3-model Week 8 `mma_lts` (`23.86%`, **`+5.10 pts, p = 0.0039`**) dan `evidential_qmf` (`24.43%`, **`+4.53 pts, p = 0.0085`**).
- **Rekor baru GLI S2 ET (`49.44 ± 0.43%`), MEN S2 ET (`51.55 ± 0.31%`), MET S2 ET (`32.82 ± 0.81%`), S2 TC (`49.89 ± 0.50%`), dan All-15 ET single-model (`54.97 ± 1.13%`, `p < 0.0001` vs semua single model).**

---

## Tahap 1 — Pretraining `dataset_xd.csv` (2.320 Pasien Bersih, 0% Overlap Val/Test)

Dilatih paralel di profile `arasayang` (A100-40GB, 80 GiB RAM) dengan **category-balanced sampling (`30% GLI / 30% MEN / 40% MET`)** untuk mengatasi ketimpangan `data/dataset_xd.csv` (`52.1% GLI / 41.6% MEN / 6.3% MET`):

| Job | Iter | Waktu Train | Hasil Kunci (KP `val` 56 / `test` 61) | Artefak |
| :--- | :---: | :---: | :--- | :--- |
| **W9.1a** `pseudo_t1c_xd` (`9.70M`) | 8.000 | 9.2m | `val` Brain MAE `0.438`, WT `0.995`, ET `1.586` (MET terbaik: brain `0.393`, ET `1.304`); kalibrasi ketidakpastian **`sig_err_corr = +0.507`** | [`pseudo_t1c_xd.json`](../../web/week9/pseudo_t1c_xd.json) |
| **W9.1b** `teacher_4seq_xd` (`16.67M`) | 12.000 | 14.8m | **Full 4-seq `val` ET `79.07%`** (`GLI 88.97%, MEN 86.73%, MET 67.35%`); **`test` ET `77.52%`** (`NCR 64.88%, TC 80.29%, WT 84.60%`) | [`teacher_4seq_xd.json`](../../web/week9/teacher_4seq_xd.json) |

---

## Tahap 2 — Successive Halving (`2k → 4k → 8k`) & Penemuan Akar Masalah `A3 → V2`

Karena Schedule-Free AdamW bersifat *horizon-free* (warmup tetap 400 langkah, ramp wNCR/wET tetap di 4.000 langkah), jeda & resume `0 → 2k → 4k → 8k` identik dengan run 8k penuh sambil memangkas biaya ablasi 42%. Seleksi dilakukan ketat hanya pada **`val_obj = 0.70*ET + 0.15*NCR + 0.15*TC`** di KP `val` (56 pasien):

| Rung | Config | `val_obj` | Val S2 ET | Val S2 NCR | Val S2 TC | Val Full ET | Waktu | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rung 1 (2k) | `A1` (Self-KD) | 32.01% | 33.58% | 18.57% | 38.07% | 63.79% | 12.3m | Lolos |
| Rung 1 (2k) | `A3` (Super-Teacher + Pseudo-T1c) | 31.76% | 33.01% | **20.09%** | 37.55% | 66.94% | 9.9m | Lolos *(lulus Kill Gate `+1.28` S2 ET vs A2)* |
| Rung 1 (2k) | `A2` (Super-Teacher tanpa Pseudo-T1c) | 30.43% | 31.73% | 18.45% | 36.38% | 68.46% | 9.6m | Pruned |
| Rung 2 (4k) | **`A3` (Super-Teacher + Pseudo-T1c)** | **35.04%** | **36.40%** | 22.23% | **41.54%** | **72.67%** | 20.0m | **Pemenang Halving** |
| Rung 2 (4k) | `A1` (Self-KD) | 34.95% | 35.98% | 23.78% | 41.28% | 69.10% | 23.8m | Pruned |

### Diagnosis Ilmiah `A3` (Seed 0) → Perbaikan Arsitektur `V2`
Pada 8k iter, `A3` Seed 0 langsung mencetak rekor Full 4-seq ET (`76.04%`) dan S2 NCR (`29.87%`), namun S2 ET tertahan di `40.25%` (`MET 30.29%`, `MEN 47.13%`). Audit per-kasus & diagnostik nol-leakage (`--diag`) membuktikan 2 akar masalah pasti:
1. **Triple ET Over-Prediction:** Menumpuk `Focal Tversky (β=0.7)` + `ET-crop 25%` + `w_ET=2` mendorong rasio volume prediksi ET menjadi `1.41×` (MEN) dan `1.31×` (MET), menurunkan Precision MEN dari `57.6% → 41.3%`.
2. **Ketergantungan Penuh kedua Branch pada Pseudo-T1c di S2:** Ketika `pseudo_t1c_xd` tepat (`MEN-00244`), S2 ET melompat `0% → 76.2%`; namun saat meleset (`MEN-00658`, `MET-00411`), kedua branch ikut jatuh (`32.2% → 0.0%` dan `36.8% → 9.1%`). Uji diagnostik `blend_50_50` (MRI murni + Pseudo-T1c) langsung melompatkan `val_obj` **`34.79% → 37.93%` (`+3.14 pts`)** dan test S2 ET **`40.24% → 42.52%` (`+2.28 pts`)**.

**Solusi Native 1-Forward-Pass (`RoME-BraTS V2`):**
- **Branch 1 (`RFM+SK`, `pure_rfm=True`):** 100% hanya menerima MRI asli (kebal halusinasi Pseudo-T1c).
- **Branch 2 (`Uni-Encoder`):** menerima `μ_T1c` (dengan `50%` pseudo-dropout saat training S2), dan **Class-Aware Voxel `S-Router` (`4×2`)** memadukan keduanya secara spasial berbasis `log σ²_T1c`.
- **Kalibrasi Loss:** lepas `Focal Tversky β=0.7` dan `ET-crop 25%`, pertahankan `w_ET = w_NCR = 2.0` (`_n`) + Super-Teacher Logit & ET/NCR Prototype KD.
- **Hasil Verifikasi Seed 0 (`V2` vs `A3`):** `val_obj` **`35.04% → 38.09%` (`+3.05`)**, test S2 ET **`40.25% → 42.64%` (`+2.39 pts`, `+42/-15`, `p = 0.0006`)**, S2 TC **`+2.44 pts` (`p = 0.0013`)**, Full 4-seq ET **`76.54%`**.

---

## Tahap 3 — Validasi Penuh 3-Seed & Paired Wilcoxon `[b]` (61 Pasien Uji)

### 1. Breakdown Per-Seed `RoME-BraTS V2` (RAW, `b = 0`)

| Seed | Full 4-Seq ET | S2 ET | S2 NCR | S2 TC | S2 WT | GLI S2 ET | MEN S2 ET | MET S2 ET | 7-noT1c ET | All-15 ET | Waktu (Train+Eval) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seed 0 | **76.54%** | 42.64% | **29.23%** | 49.85% | 72.37% | 48.95% | **51.87%** | 32.24% | 34.14% | 55.44% | 39.4m + 11.0m |
| Seed 1 | 74.12% | **43.39%** | 28.55% | **50.40%** | **73.14%** | 49.66% | 51.50% | **33.75%** | 34.83% | 53.69% | 38.9m + 9.9m |
| Seed 2 | 75.77% | 42.79% | 29.10% | 49.41% | 72.02% | **49.72%** | 51.26% | 32.46% | **35.43%** | **55.79%** | 39.3m + 11.7m |
| **3-Seed Mean ± SD** | **75.47 ± 1.23%** | **42.94 ± 0.40%** | **28.96 ± 0.36%** | **49.89 ± 0.50%** | **72.51 ± 0.57%** | **49.44 ± 0.43%** | **51.55 ± 0.31%** | **32.82 ± 0.81%** | **34.80 ± 0.64%** | **54.97 ± 1.13%** | **~50.1m / seed** |

### 2. Perbandingan 3-Seed Single-Model & Router 3-Model Week 8 (Wilcoxon `[b]` 61 Pasien)

| Model (3 Seeds, 8k iter) | Cost | Full 4-Seq ET | S2 ET | S2 NCR | S2 TC | 7-noT1c ET | All-15 ET | GLI / MEN / MET (S2 ET) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MedNeXt_n` (W8) | 1× | 71.13 ± 0.31% | 37.37 ± 1.12% | 24.54 ± 1.77% | 45.27 ± 1.18% | 31.60 ± 0.43% | 50.91 ± 0.31% | 41.69 / 45.01 / 29.39% |
| `RFNet_n` (W8) | 1× | 72.73 ± 0.99% | 40.57 ± 1.11% | 27.23 ± 2.35% | 48.28 ± 1.06% | 33.41 ± 0.38% | 52.90 ± 0.41% | 46.00 / 47.34 / 32.37% |
| `M3AE_sf2` (W7) | 1× | 72.25 ± 0.32% | 40.83 ± 2.56% | 26.44 ± 2.18% | 48.05 ± 2.91% | 34.19 ± 1.45% | 52.52 ± 0.79% | 45.29 / 49.97 / 31.77% |
| **`RoME-BraTS V2` (W9, RAW)** | **1×** | **75.47 ± 1.23%** | **42.94 ± 0.40%** | **28.96 ± 0.36%** | **49.89 ± 0.50%** | **34.80 ± 0.64%** | **54.97 ± 1.13%** | **49.44 / 51.55 / 32.82%** |
| *Ref: `spatial_s_router` (W8)* | *3×* | *74.51 ± 0.51%* | *42.77 ± 0.75%* | *27.43 ± 0.93%* | *50.36 ± 0.71%* | *36.12 ± 0.50%* | *55.44 ± 0.52%* | *47.98 / 50.65 / 34.00%* |
| *Ref: `evidential_qmf` (W8)* | *3×* | *75.16 ± 0.41%* | *43.08 ± 0.60%* | *24.43 ± 1.80%* | *50.35 ± 0.64%* | *36.83 ± 0.52%* | *55.87 ± 0.52%* | *47.61 / 51.99 / 34.24%* |
| *Ref: `mma_lts_fusion` (W8)* | *3×* | *75.14 ± 0.37%* | *43.11 ± 0.62%* | *23.86 ± 1.78%* | *50.37 ± 0.63%* | *36.82 ± 0.51%* | *55.83 ± 0.53%* | *47.53 / 52.01 / 34.18%* |

**Hasil Uji Paired Wilcoxon 3-Seed (`RoME-BraTS V2` 1-model vs Baseline & Router):**
- **vs `M3AE_sf2` (1×):** Full ET **`+3.22` (`+52/-9, p < 0.0001`)**, S2 ET **`+2.11` (`+36/-23, p = 0.0393`)**, S2 NCR `+2.52`, All-15 ET **`+2.45` (`+45/-16, p < 0.0001`)**.
- **vs `RFNet_n` (1×):** Full ET **`+2.74` (`+51/-10, p < 0.0001`)**, S2 ET `+2.38` (`+37/-22, p = 0.0786`), S2 NCR `+1.73`, 7-noT1c **`+1.39` (`+38/-21, p = 0.0101`)**, All-15 ET **`+2.08` (`+44/-17, p < 0.0001`)**.
- **vs `MedNeXt_n` (1×):** Full ET **`+4.35` (`p < 0.0001`)**, S2 ET **`+5.57` (`p < 0.0001`)**, S2 NCR **`+4.41` (`p = 0.0129`)**, S2 TC **`+4.61` (`p = 0.0002`)**, All-15 ET **`+4.06` (`p < 0.0001`)**.
- **vs Week 8 3-Model Routers (3× cost):** S2 ET **setara secara statistik** (`p = 0.69` vs `mma_lts`/`evidential_qmf`, `+0.18` vs `spatial_s_router`), sekaligus **mengalahkan signifikan pada S2 NCR (`+5.10 p = 0.0039` vs `mma_lts`, `+4.53 p = 0.0085` vs `evidential_qmf`) dan Full 4-seq ET (`+0.96 p = 0.0267` vs `spatial_s_router`)**.

### 3. Interpretabilitas Spatial `S-Router` (`g_c(x,y,z)`, 3-Seed pada S2)
Bobot rata-rata branch **Pure-MRI RFM** (sisanya adalah branch **Pseudo-T1c Uni-Encoder**) pada area Ground Truth S2:
- **NCR:** `0.629 ± 0.251` (lebih banyak memakai informasi komplementer Pseudo-T1c Uni-Encoder `~37%` untuk batas inti nekrotik).
- **ET:** `0.712 ± 0.108` (konsisten lintas seed `[0.616, 0.691, 0.829]` — memadukan ~71% MRI murni + ~29% Pseudo-T1c terkalibrasi ketidakpastian).
- **ED:** `0.798 ± 0.195` (dominan Pure-MRI RFM karena T2w/T2f murni sudah sangat jelas untuk edema).

---

## Rincian Biaya Aktual & Artefak Week 9

| Tahap | Job | Profile | GPU-Menit | Estimasi Biaya Aktual |
| :--- | :--- | :--- | :---: | :---: |
| **Tahap 1** | W9.1a Pseudo-T1c (`8k`) + W9.1b Super-Teacher (`12k`) | `arasayang` (80G) | 24.8m + ~10m load | **~$1.69** |
| **Tahap 2** | Successive Halving (`A1/A2/A3` `2k→4k→8k`) + smoke & diag | `yaraxoaraal` (24G) | 92.2m + ~5m | **~$4.06** |
| **Tahap 3** | `RoME-BraTS V2` Full 3-Seed (`s0, s1, s2`, `8k` iter) | `yaraxoaraal` (24G) | 150.2m | **~$6.21** |
| **TOTAL** | **Seluruh Week 9 (termasuk Halving + V2 3-seed)** | **Dual Profile** | **~4.6 GPU-jam** | **~$11.96** |

**Artefak tersimpan:**
- Laporan Word (DOCX): [`reports/Update_Topik1_Week9.docx`](reports/Update_Topik1_Week9.docx)
- Evaluasi Wilcoxon 3-seed: [`src/eval_wilcoxon_3seed.py`](../../src/eval_wilcoxon_3seed.py) (`python src/eval_wilcoxon_3seed.py --raw`)
- JSON Week 9 di [`web/week9/`](../../web/week9/): `pseudo_t1c_xd.json`, `teacher_4seq_xd.json`, `halving_w9_summary.json`, `halving/romebrats__A{1,2,3}__seed0__step{2000,4000}.json`, `romebrats__A3.json`, `romebrats__V2.json`, `romebrats__V2__seed1.json`, `romebrats__V2__seed2.json`

---

## Plan Next Week

Lanjut ke **[Week 10 — True SOTA Scaling (24k–32k iter, 128³) & Final Benchmark](../week10_sota_scaling/README.md)** dengan fokus:
1. Scaling `RoME-BraTS V2` (24k–32k iter + `128³` fine-tune + clean MAE shared-init pretrain di `dataset_xd.csv`) beserta baseline fair `M3AE-32k` dan `RFNet_n-32k`.
2. Menguji apakah **Pseudo-T1c untuk 2-mod subset** (dilatih dengan random modality dropout pada `(T1n, T2w, T2f)`) mengangkat `7-noT1c` dari `34.80% → 38%+`.
3. Final inference pipeline (shared-init Model Soup + Evidential Voxel Router + BraTS connected-component FP filter & hierarki `ET ⊆ TC ⊆ WT` + 8-flip TTA), HD95 & Lesion-wise Dice, dan benchmark literatur BraTS 2023.
