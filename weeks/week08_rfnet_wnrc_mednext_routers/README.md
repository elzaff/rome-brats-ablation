# Week 8 — Fix `[a]` & `[b]`, Expert Ke-3 (`MedNeXt3D-FiLM`), & Zero-Leakage Routers

**Periode:** 1 Desember 2026  
**Status:** ✅ **SELESAI & TERVERIFIKASI (3 SEED PENUH)**  
**Fokus:** Menutup seluruh catatan mentor Mba Sabrina (`[a]` + `[b]`), menambah Expert ke-3 berarsitektur kontras (`MedNeXt3D`), dan mem-benchmark 6 strategi Router/Merging nol-leakage terhadap Case & Voxel Oracle pada seluruh 15 kombinasi sekuens.

---

## Ringkasan & Capaian Utama

1. **Fix Mentor `[a]` (`RFNet+wNCR` 3 seed):** Menambahkan weight NCR (`x_w2_kd_ds_ema_sf_n`) memulihkan S2 NCR RFNet sebesar **+3.56 poin (`23.67% → 27.23 ± 1.92%`, `+26/-10`, Wilcoxon `p < 0.001`)** tanpa menurunkan S2 ET (`40.57%` vs `40.67%`, `p = 0.99`), sambil menaikkan S2 TC (`48.28%`), S2 WT (`72.48%`), dan Full 4-seq ET (`72.73%`).
2. **Fix Mentor `[b]` (3-Seed Per-Patient Wilcoxon):** Dibangun [`src/eval_wilcoxon_3seed.py`](../../src/eval_wilcoxon_3seed.py) yang merata-ratakan Dice tiap pasien lintas 3 seed lalu menjalankan uji paired Wilcoxon signed-rank pada 61 pasien uji.
3. **Expert Ke-3 (`MedNeXt3D-FiLM`, 2.73M param):** Arsitektur 3D large-kernel depthwise (`5×5×5`) + Modality-Mask FiLM di setiap stage + Selective-Kernel bottleneck (`5×5×5 / 7×7×7`). Metode akhir menaikkan S2 ET MedNeXt3D sebesar **+7.28 poin (`31.02% → 38.30 ± 0.64%`, `+55/-3`, `p < 0.001`)**. Meski skor tunggal lebih rendah karena ringan, MedNeXt3D punya korelasi error terendah dengan RFNet (`0.950`, vs UNet3D–M3AE `0.975`) sehingga memperluas ruang Oracle.
4. **Zero-Leakage Multi-Model Routers (Pool `M3AE + RFNet_n + MedNeXt3D`, 3 seed penuh):** Seluruh parameter router, suhu kalibrasi (`MMA-LTS`), dan bias ET di-fit **hanya di split `val` (56 pasien)** atau 5-fold CV di `val`.
   - **`mma_lts_fusion`:** S2 ET **`43.11 ± 0.62%`** (`+2.06` vs M3AE 3-seed, `+44/-13, p < 0.001`; `+2.54` vs RFNet_n, `p < 0.001`), varians menyusut 3× (`±1.98 → ±0.62%`).
   - **`evidential_qmf_simple`:** Terbaik di **Full 4-Seq ET `75.16 ± 0.41%`** (`+2.91, p < 0.001`), **7-noT1c ET `36.83 ± 0.52%`** (`+2.40, p < 0.001`), dan **All-15 ET `55.87 ± 0.52%`** (`+3.23, p < 0.001`), serta S2 ET `43.08 ± 0.60%` (`+45/-12, p < 0.001`).
   - **`spatial_s_router_5fold`:** **S2 NCR tertinggi `27.43 ± 0.93%`** (mengalahkan semua single model, `+1.78` vs M3AE `p = 0.0421`) dan **GLI S2 ET tertinggi `47.98 ± 0.65%`**.
5. **Temuan Oracle paling krusial untuk Week 9:** **`oracle_voxel` mencapai S2 ET `55.92 ± 1.36%`** (+10.88 poin di atas `oracle_case` `45.04%`, `+59/-0, p < 0.001`), S2 NCR `40.09%`, Full ET `82.02%`, All-15 `66.44%`. Ini membuktikan headroom terbesar bukan pada pemilihan model per pasien, melainkan **routing per-voxel di dalam satu model terpadu (Week 9 `RoME-BraTS`)**.

---

## Hasil Utama (3-Seed Mean ± Std, 61 Pasien Uji, Dice %)

### 1. Validasi Single-Model 3-Seed + Fix `[a]` (`RFNet+wNCR`) & Expert C (`MedNeXt3D`)

| Model (8k iter, `results_cal`) | Seeds | S2 ET | S2 NCR | S2 TC | S2 WT | Full ET | 7-noT1c ET | Wilcoxon S2 ET vs Kontrol+SF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `m3ae:x_sf` (Kontrol) | 3 | 39.46 ± 0.70 | 26.26 ± 0.55 | 46.84 ± 0.76 | 72.94 ± 0.65 | 71.90 ± 0.72 | 33.00 ± 0.39 | — |
| `m3ae:x_w2_kd_ds_ema_sf2` | 3 | **41.04 ± 1.98** | 25.65 ± 2.26 | 48.15 ± 2.31 | **73.82 ± 1.26** | 72.25 ± 0.26 | **34.43 ± 0.99** | `+1.58` (`+36/-22, p=0.0488`) |
| `unet3d:x_sf` (Kontrol) | 3 | 37.29 ± 1.45 | 26.48 ± 1.94 | 44.80 ± 1.59 | 71.22 ± 0.56 | 72.60 ± 0.98 | 30.48 ± 0.63 | — |
| `unet3d:x_w2_kd_ds_ema_sf` | 3 | 39.36 ± 0.49 | 24.42 ± 1.27 | 46.30 ± 0.60 | 72.39 ± 0.32 | 70.85 ± 0.76 | 33.66 ± 0.56 | `+2.07` (`+38/-19, p<0.001`) |
| `rfnet3d:x_sf` (Kontrol) | 3 | 37.44 ± 0.17 | **28.82 ± 0.84** | 45.78 ± 0.45 | 70.65 ± 0.94 | 72.55 ± 1.38 | 30.64 ± 0.19 | — |
| `rfnet3d:x_w2_kd_ds_ema_sf` (W7) | 3 | 40.67 ± 0.43 | 23.67 ± 1.85 | 48.17 ± 0.51 | 71.93 ± 0.36 | 72.70 ± 0.26 | 33.47 ± 0.39 | `+3.23` (`+39/-18, p<0.001`; NCR `-5.15, p<0.001`) |
| **`rfnet3d:x_w2_kd_ds_ema_sf_n` (`[a]`)** | **3** | **40.57 ± 0.91** | **27.23 ± 1.92** | **48.28 ± 0.86** | **72.48 ± 0.41** | **72.73 ± 0.81** | **33.41 ± 0.31** | **`+3.12` (`+41/-16, p<0.001`; NCR `p=0.236` ns; vs W7 NCR `+3.56, p<0.001`)** |
| `mednext3d:x_sf` (Kontrol) | 1 | 31.02 | 21.65 | 38.96 | 71.85 | 70.66 | 25.37 | — |
| **`mednext3d:x_w2_kd_ds_ema_sf_n`** | **3** | **38.30 ± 0.64** | 22.01 ± 2.66 | 45.85 ± 0.76 | 72.54 ± 0.43 | 71.13 ± 0.25 | 32.62 ± 0.26 | **`+7.28` (`+55/-3, p<0.001`)** |

---

### 2. Benchmark 6 Strategi Router Nol-Leakage (Pool `M3AE + RFNet_n + MedNeXt3D`, 3 Seed)

Sumber terverifikasi: [`web/week8/router_w8__seed0_mrm.json`](../../web/week8/router_w8__seed0_mrm.json), [`seed1_mrm.json`](../../web/week8/router_w8__seed1_mrm.json), [`seed2_mrm.json`](../../web/week8/router_w8__seed2_mrm.json).

| Strategi (0% Test Leakage) | S2 ET | S2 NCR | S2 TC | S2 WT | Full ET | 7-noT1c ET | All-15 ET | Wilcoxon S2 ET vs M3AE (3s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| M3AE (Single terbaik S2 ET) | 41.04 ± 1.98 | 25.65 ± 2.26 | 48.15 ± 2.31 | 73.82 ± 1.26 | 72.25 ± 0.26 | 34.43 ± 0.99 | 52.63 ± 0.57 | baseline |
| RFNet_n (Single terbaik NCR/Full) | 40.57 ± 0.91 | 27.23 ± 1.92 | 48.28 ± 0.86 | 72.48 ± 0.41 | 72.73 ± 0.81 | 33.41 ± 0.31 | 52.90 ± 0.34 | — |
| `mma_lts_fusion` | **43.11 ± 0.62** | 23.86 ± 1.23 | **50.37 ± 0.62** | **74.49 ± 0.38** | 75.14 ± 0.41 | 36.82 ± 0.54 | 55.83 ± 0.44 | **`+2.06` (`+44/-13, p<0.001`)** |
| `g_router_subset` | 42.71 ± 0.84 | 26.25 ± 0.75 | 50.19 ± 0.76 | 74.05 ± 0.48 | 74.91 ± 0.59 | 36.67 ± 0.45 | 55.76 ± 0.40 | `+1.67` (`+42/-17, p=0.0013`) |
| **`evidential_qmf_simple`** | 43.08 ± 0.60 | 24.43 ± 0.76 | 50.35 ± 0.61 | 74.43 ± 0.40 | **75.16 ± 0.41** | **36.83 ± 0.52** | **55.87 ± 0.52** | **`+2.04` (`+45/-12, p<0.001`)** |
| **`spatial_s_router_5fold`** | 42.77 ± 0.75 | **27.43 ± 0.93** | 50.36 ± 0.67 | 74.10 ± 0.54 | 74.51 ± 0.20 | 36.69 ± 0.51 | 55.44 ± 0.28 | **`+1.72` (`+41/-18, p=0.0036`; NCR `+1.78, p=0.042`)** |
| *Ceiling:* `oracle_case` | *45.04 ± 1.21* | *28.45 ± 0.26* | *52.66 ± 1.18* | *75.04 ± 0.75* | *75.91 ± 0.69* | *39.17 ± 0.47* | *57.55 ± 0.32* | *+4.00 (`+55/-4, p<0.001`)* |
| *Ceiling:* `oracle_voxel` | ***55.92 ± 1.36*** | ***40.09 ± 1.86*** | ***61.70 ± 1.22*** | ***79.97 ± 0.77*** | ***82.02 ± 0.17*** | ***50.42 ± 0.90*** | ***66.44 ± 0.40*** | ***+14.87 (`+59/-0, p<0.001`)*** |

> **Perbandingan Pool (`seed0_3arch` vs `seed0_mrm`):** Mengganti `UNet3D` (39.36%, korelasi 0.975 dgn M3AE) dengan `MedNeXt3D` (38.30%, korelasi 0.950 dgn RFNet_n) menaikkan seluruh metrik pada Seed 0: `g_router_subset` S2 ET `43.66 → 43.70%`, `spatial_s_router` `43.14 → 43.48%`, Full ET `74.36 → 74.62%`, `oracle_case` `46.04 → 46.57%`, dan `oracle_voxel` `56.56 → 57.54%`.

### 3. Breakdown Per Kategori Tumor (S2 ET, 3-Seed Mean %)

| Strategi | GLI (18 pasien) | MEN (17 pasien) | MET (26 pasien) |
| :--- | :---: | :---: | :---: |
| `mma_lts_fusion` | 47.53 ± 0.43 | 51.99 ± 1.52 | **34.24 ± 0.34** |
| `evidential_qmf_simple` | 47.58 ± 0.39 | **52.01 ± 1.59** | 34.13 ± 0.20 |
| `spatial_s_router_5fold` | **47.98 ± 0.65** | 50.65 ± 1.74 | 34.00 ± 0.28 |
| `oracle_case` | 49.13 ± 1.03 | 54.49 ± 2.65 | 36.02 ± 0.41 |
| `oracle_voxel` | 59.00 ± 0.86 | 62.95 ± 2.50 | 49.18 ± 1.01 |

### 4. AutoMix Confidence-Cascade Pareto (S2, 3-Seed Mean)

| Quantile Entropi `q` | Escalation Rate | Avg Models Called | S2 ET (%) | S2 NCR (%) | S2 TC (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1.0 (1 model saja) | 0.0% | 1.00× | 40.94 ± 2.12 | 26.08 | 48.09 |
| 0.6 | 40.4% | 1.81× | 41.33 ± 1.64 | 25.21 | 48.49 |
| 0.4 | 63.9% | 2.28× | 41.86 ± 1.37 | 24.78 | 49.08 |
| 0.2 | 82.5% | 2.65× | 42.63 ± 0.86 | 24.31 | 49.83 |
| 0.0 (full 3-expert) | 100.0% | 3.00× | **43.08 ± 0.60** | 24.43 | **50.35** |

---

## Notes, Analisis Jujur & Negative Results

1. **Negative Result — Weight-Space Model Soup (`3arch_soup`) gagal total:** Merata-ratakan bobot 3 seed yang diinisialisasi acak terpisah jatuh ke **`Full ET = 0.00%`** karena ketiganya berada di basin permutasi kanal berbeda (tidak linear mode-connected). Job `ap-6Ag5CmKiEmHzh7Q1WD6JVy` dihentikan paksa demi hemat kredit GPU; penggabungan bobot hanya valid bila berbagi inisialisasi pretrained yang sama (akan diuji di Week 10 dari MAE checkpoint yang sama) atau memakai **logit-space routing**.
2. **Evaluasi jujur terhadap Gate Week 8:**
   - Seluruh router mengalahkan single model secara sangat signifikan (`p < 0.001` pada S2 ET, Full ET, 7-noT1c ET, dan All-15 ET) dan menangkap **97.1% Case Oracle pada All-15** serta **99.0% pada Full 4-seq**.
   - Namun, pada S2 ET, router post-hoc mentok di **`43.11%`** (belum menyentuh target stretch `44.5%`) dan tidak bisa menyelamatkan **6 kasus sulit dengan WT > 75%** (`GLI-00012` 0.2%, `GLI-00170` 4.1%, `MET-00233` 5.7%, `MET-00410` 12.4%) karena ketiga expert 8k-iter sama-sama belum memiliki rekonstruksi kontras T1c atau representasi prototipe ET dari guru kuat.
3. **Kenapa ini kabar baik untuk Week 9:** Gap masif **`oracle_voxel (55.92%)` vs `oracle_case (45.04%)`** (+10.88 poin) dan stagnasi 6 kasus WT>75% memberi pembenaran empiris paling kuat bahwa lompatan SOTA berikutnya harus datang dari:
   - **Stage-1 Pre-to-Post Pseudo-T1c Synthesis** (memanfaatkan 2.286 volume `data/dataset_xd.csv` yang sudah siap di `arasayang`), dan
   - **Routing per-voxel internal di dalam satu model terpadu (`RoME-BraTS`)** + **Frozen Strong 4-Seq Teacher Proto-KD**.

---

## Artefak & Kode

- Laporan Word (DOCX): [`reports/Update_Topik1_Week8.docx`](reports/Update_Topik1_Week8.docx)
- Evaluasi Wilcoxon 3-seed: [`src/eval_wilcoxon_3seed.py`](../../src/eval_wilcoxon_3seed.py)
- Router & Oracle Benchmark GPU: [`src/router_w8.py`](../../src/router_w8.py)
- Model `MedNeXt3D` + training: [`src/pipeline3d.py`](../../src/pipeline3d.py)
- Hasil JSON Week 8 (11 file): [`web/week8/`](../../web/week8/)

---

## Plan Next Week

Lanjut ke **[Week 9 — `RoME-BraTS` Unified Internal-Router Model + Pseudo-T1c + Frozen Teacher Proto-KD](../week09_rome_brats/README.md)**:
1. **W9.1:** Latih Stage-1 Heteroscedastic Pseudo-T1c Synthesizer (`T1n, T2w, T2f -> μ_T1c, log σ²_T1c`) di 2.286 volume non-val/non-test `data/dataset_xd.csv` (kill gate: naik `val` S2 ET ≥ +1.0 pt; jika gagal, ganti ke Latent Virtual-Node Completion).
2. **W9.2:** Implementasi & ablasi **1 model tunggal ber-router `RoME-BraTS`** (Uni-Encoder + 4-Encoder Multi-Branch RFM + `G-Router` 4-bit mask + Voxel Evidential `S-Router` + ET Tversky Loss + MoFe Ranking Loss + Frozen Converged 4-Seq Teacher Proto-KD).
3. **W9.3:** Validasi 3-seed pemenang + Wilcoxon `[b]` + visualisasi gate spasial `g(x,y,z)`.
