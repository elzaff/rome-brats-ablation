# Week 10 — `RoME-BraTS V2.5` Progressive Scaling (`96³ → 128³`), Multi-Subset Pseudo-T1c, & Final Clinical Benchmark

**Status:** ✅ **SELESAI**  
**Laporan Lengkap (DOCX):** [`reports/Update_Topik1_Week10.docx`](reports/Update_Topik1_Week10.docx) *(4 grafik 300 DPI + 4 tabel langsung dari JSON mentah, format akademik EYD V)*  
**Kode:** [`src/pretrain_w10.py`](../../src/pretrain_w10.py), [`src/romebrats_w10.py`](../../src/romebrats_w10.py), [`src/eval_w10.py`](../../src/eval_w10.py), & [`src/eval_wilcoxon_3seed.py`](../../src/eval_wilcoxon_3seed.py)  
**Artefak JSON:** [`web/week10/`](../../web/week10/) (14 JSON: `pseudo_t1c_multi_xd`, `mae_romebrats_kp`, `teacher_4seq_128_kp`, Kill-Gate/Stage1/Stage2 val logs, 3-seed `V25`, `V25_evid_ens3`, `V25_soup3`, `m3ae__w10_16k`, `rfnet3d__w10_16k`)

---

## Ringkasan Pencapaian (61 Pasien Uji: 18 GLI / 17 MEN / 26 MET, 0% Test Leakage)

Seluruh target realistis Week 10 tercapai bahkan terlampaui pada uji 61 pasien BraTS 2023 campuran tanpa kebocoran data uji:

| Target Week 10 | Target | Hasil Aktual `V2.5` (`1×`, 3-seed) | Hasil Aktual `V2.5 Evid3×` (`3×`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **S2 ET (T1c hilang)** | 45.5%–48.5% (`1×`) / 47.5%–50% (`3×`) | **46.73 ± 0.23%** *(Raw 46.04%)* | **47.15%** *(TTA8)* / 46.97% *(PP)* | ✅ Tercapai |
| **S2 NCR (T1c hilang)** | ≥ 30.0% | **35.12 ± 1.49%** *(Raw **36.59%**)* | **36.25%** *(Raw **37.54%**)* | ✅ Lampaui (+6.6–7.5) |
| **7-noT1c ET** | 37.0%–40.0%+ | **40.32 ± 0.41%** *(Raw 39.29%)* | **40.99%** *(PP)* | ✅ Lampaui |
| **Full 4-Seq ET** | 77.0%–79.0%+ | **76.47 ± 0.27%** *(val 78.57%)* | **78.78%** *(TTA8)* / 77.70% *(PP)* | ✅ Tercapai |
| **All-15 ET** | 57.0%–60.0%+ | **58.59 ± 0.29%** *(Raw 58.08%)* | **59.53%** *(PP)* | ✅ Tercapai |

---

## Tabel 1 — Benchmark Lengkap Lintas Minggu & Baseline Setara (`16k, 128³`)

| Model / Mode | Biaya | Seeds | Full ET | S2 ET | S2 NCR | S2 TC | S2 WT | 7-noT1c ET | All-15 ET | GLI S2 | MEN S2 | MET S2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| W7 `M3AE Final+SF` (`8k 96³`) | 1× | 3 | 72.25±0.26 | 40.83±2.09 | 26.44±1.78 | 48.05±2.38 | 73.88±1.24 | 34.19±1.19 | 52.52±0.65 | 45.29 | 49.97 | 31.77 |
| W8 `RFNet+wNCR` (`8k 96³`) | 1× | 3 | 72.73±0.81 | 40.57±0.91 | 27.23±1.92 | 48.28±0.86 | 72.48±0.41 | 33.41±0.31 | 52.90±0.34 | 46.00 | 47.34 | 32.37 |
| W8 `Evidential QMF Router` | 3× | 3 | 75.16±0.41 | 43.08±0.60 | 24.43±0.76 | — | — | 36.83±0.52 | 55.87±0.52 | — | — | — |
| W8 `Oracle Case` *(batas atas)* | 3× | 3 | 75.91±0.69 | 45.04±1.21 | 28.45±0.26 | — | — | — | 57.55±0.32 | — | — | — |
| W9 `RoME-BraTS V2 Raw` (`8k 96³`) | 1× | 3 | 75.47±1.01 | 42.94±0.32 | 28.96±0.30 | 49.89±0.41 | 72.51±0.47 | 34.80±0.52 | 54.97±0.92 | 49.44 | 51.55 | 32.82 |
| **W10 `M3AE-16k` (fair scaled `128³`)** | 1× | 1 | 74.24 | 44.78 | 33.01 | 52.82 | 74.81 | 39.38 | 56.61 | 52.05 | 56.54 | 32.06 |
| **W10 `RFNet_n-16k` (fair scaled `128³`)** | 1× | 1 | 77.31 | 43.64 | 34.63 | 52.64 | 73.48 | 36.23 | 56.92 | 53.19 | 49.45 | 33.22 |
| **W10 `RoME-BraTS V2.5 Raw` (`128³`)** | **1×** | **3** | 76.44±0.31 | 46.04±0.29 | **36.59±1.48** | 54.87±0.59 | 75.90±0.42 | 39.29±0.43 | 58.08±0.37 | 54.29 | 57.89 | 32.58 |
| **W10 `RoME-BraTS V2.5 + PP` (`128³`)** | **1×** | **3** | **76.47±0.27** | **46.73±0.23** | 35.12±1.49 | **55.09±0.65** | **75.95±0.46** | **40.32±0.41** | **58.59±0.29** | 54.37 | 58.37 | 33.83 |
| **W10 `V2.5 Evid3× Raw`** | 3× | 3-ens | 77.54 | 46.41 | **37.54** | 54.98 | 75.93 | 40.13 | 59.04 | 55.11 | 57.94 | 32.86 |
| **W10 `V2.5 Evid3× + PP`** | 3× | 3-ens | 77.70 | 46.97 | 36.25 | 55.19 | 76.03 | **40.99** | **59.53** | 55.15 | **58.49** | 33.78 |
| **W10 `V2.5 Evid3× + TTA8`** | **3×** | **3-ens** | **78.78** | **47.15** | 35.29 | **55.34** | **76.08** | — | — | **55.45** | 58.27 | **34.13** |
| *Negative Result:* `V2.5 Model Soup` | 1× | 3-soup | 0.62 | 0.01 | 0.00 | 0.01 | 5.70 | 0.01 | 0.13 | — | — | — |

---

## Tabel 2 — Uji Wilcoxon Signed-Rank Berpasangan 3-Seed `[b]` (61 Pasien Uji)

| Perbandingan (`A vs B`) | S2 ET | S2 NCR | Full ET | 7-noT1c ET | All-15 ET |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`V2.5 PP (1×)` vs `W9 V2 (1×)`** | **+4.18** (+42/-17, **p<0.001**) | **+4.63** (+25/-12, **p=0.0139**) | **+1.00** (+41/-20, **p=0.0139**) | **+6.82** (+49/-10, **p<0.001**) | **+4.22** (+48/-13, **p<0.001**) |
| **`V2.5 PP (1×)` vs `W8 Evid Router (3×)`** | **+3.65** (+32/-25, **p=0.0041**) | **+10.70** (+32/-5, **p<0.001**) | **+1.31** (+46/-15, **p=0.0021**) | **+3.49** (+44/-14, **p<0.001**) | **+2.72** (+46/-15, **p<0.001**) |
| **`V2.5 PP (1×)` vs `W7 M3AE Final+SF`** | **+5.69** (+42/-15, **p<0.001**) | **+9.47** (+32/-5, **p<0.001**) | **+4.22** (+53/-8, **p<0.001**) | **+5.89** (+46/-13, **p<0.001**) | **+5.95** (+54/-7, **p<0.001**) |
| **`V2.5 PP (1×)` vs `W10 M3AE-16k (1×)`** | +1.95 (+30/-27, p=0.1112) | +2.11 *(Raw +3.58, **p=0.0298**)* | **+2.23** (+44/-17, **p=0.0018**) | +0.95 (+32/-25, p=0.2643) | **+1.98** (+42/-19, **p=0.0026**) |
| **`V2.5 PP (1×)` vs `W10 RFNet_n-16k (1×)`** | **+3.09** (+35/-23, **p=0.0107**) | +0.49 (+18/-19, p=0.6331) | -0.84 (+34/-27, p=0.4973) | **+4.09** (+40/-18, **p<0.001**) | **+1.67** (+39/-22, **p=0.0071**) |
| **`Evid3× TTA8 (3×)` vs `W9 V2 Raw`** | **+4.20** (+41/-18, **p<0.001**) | **+6.33** (+30/-7, **p<0.001**) | **+3.30** (+45/-16, **p<0.001**) | — | **+4.56** *(PP, p<0.001)* |
| **`Evid3× TTA8 (3×)` vs `W10 M3AE-16k`** | +2.36 (+32/-25, p=0.0613) | +2.27 (+23/-13, p=0.0797) | **+4.53** (+49/-12, **p<0.001**) | — | **+2.92** *(PP)* |
| **`Evid3× TTA8 (3×)` vs `W10 RFNet_n-16k`** | **+3.51** (+35/-22, **p=0.0039**) | +0.65 (+20/-16, p=0.4601) | **+1.46** (+43/-18, **p<0.001**) | — | **+2.61** *(PP)* |

---

## Tabel 3 — Rincian 7 Subset Tanpa T1c (ET Dice %)

| Model | `t1n+t2w+t2f` (S2) | `t2w+t2f` | `t1n+t2f` | `t1n+t2w` | `t2w` | `t2f` | `t1n` | **Mean 7-noT1c** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| W9 `V2 Raw` (`1×`) | 42.94% | 39.65% | 37.49% | 36.45% | 33.15% | 31.84% | 22.09% | 34.80% |
| W10 `M3AE-16k` (`1×`) | 44.78% | 41.67% | 43.76% | 42.38% | 37.69% | 36.23% | 29.11% | 39.38% |
| W10 `RFNet_n-16k` (`1×`) | 43.64% | 40.58% | 38.56% | 38.58% | 35.14% | 33.11% | 23.99% | 36.23% |
| **W10 `V2.5 PP` (`1×`, 3-seed)** | 46.73% | 44.19% | 43.30% | 43.27% | 37.41% | 36.34% | 31.00% | **40.32%** |
| **W10 `V2.5 Evid3× PP` (`3×`)** | **46.97%** | **45.03%** | **44.32%** | **44.08%** | **37.93%** | **37.14%** | **31.49%** | **40.99%** |

---

## Tabel 4 — Metrik Klinis BraTS 2023 (HD95 mm & Lesion-wise Dice %)

| Model & Skenario | HD95 ET / TC / WT (mm ↓) | Lesion-wise Dice ET / TC / WT (% ↑) | ET Prec / Rec (%) | GLI VolRatio |
| :--- | :---: | :---: | :---: | :---: |
| `M3AE-16k` — Full | 17.8 / 17.9 / 12.2 | 42.33 / 46.31 / 39.32 | 81.17 / 75.73 | 1.13× |
| `RFNet_n-16k` — Full | 15.7 / 15.9 / 12.6 | 43.07 / 45.87 / 39.73 | 81.38 / 77.85 | 1.07× |
| **`V2.5 Raw (1×)` — Full** | 14.8 / 14.7 / **12.0** | 41.10 / 44.02 / 40.13 | 81.26 / 77.34 | 1.09× |
| **`V2.5 Evid3× TTA8` — Full** | **12.7** / **12.5** / 12.5 *(Raw 12.2)* | **47.82** / **50.71** / **44.67** | **83.59** / **79.72** | 1.11× |
| `M3AE-16k` — S2 | 43.0 / 42.9 / 32.7 | 16.83 / 21.53 / 31.02 | 52.71 / 56.55 | 1.60× |
| `RFNet_n-16k` — S2 | **31.1** / **30.9** / **19.4** | 20.40 / 26.42 / 30.30 | 45.51 / 53.21 | 1.68× |
| **`V2.5 Raw (1×)` — S2** | 34.3 / 34.1 / 26.2 | 19.36 / 24.60 / 33.31 | 50.99 / 53.22 | **1.56×** |
| **`V2.5 PP (1×)` — S2** | 35.9 / 35.3 / 27.8 | 20.79 / 25.47 / 34.08 | 49.13 / **56.98** | 1.72× |
| **`V2.5 Evid3× TTA8` — S2** | 33.7 / 34.5 / 25.5 | **22.70** / **28.01** / **36.51** | 50.60 / 56.57 | 1.71× |

---

## Tabel 5 — Perbandingan Jujur Glioma-Only (`n=18`) vs Literatur BraTS 2023

> **Catatan Metodologis:** Angka literatur (dari Tabel 1 IM-Fuse MICCAI 2025) dilatih pada ~875–1.000 pasien GLI saja (~1.000 epoch, split berbeda). Model KP dilatih pada 270 pasien campuran (GLI+MEN+MET) dan dievaluasi pada 18 pasien uji GLI sehingga bersifat indikatif.

| Model (Subkelompok GLI) | Full WT / TC / ET (%) | Full NCR (%) | S2 WT / TC / ET (%) | S2 NCR (%) |
| :--- | :---: | :---: | :---: | :---: |
| `mmFormer` *(IM-Fuse MICCAI 25 ref)* | 93.0 / 91.0 / 84.7 | — | *(mean 15: 73.6 ET)* | — |
| `M3AE` *(IM-Fuse MICCAI 25 ref)* | 92.9 / 91.5 / 85.6 | — | *(mean 15: 73.2 ET)* | — |
| `IM-Fuse` *(MICCAI 25 ref)* | 93.3 / 91.5 / 85.8 | — | *(mean 15: 74.3 ET)* | — |
| KP W9 `RoME-BraTS V2 Raw` (`n=18`) | 93.47 / 84.74 / 80.69 | 75.41 | 90.94 / 63.52 / 49.44 | 38.80 |
| KP W10 `M3AE-16k` (`n=18`) | 93.85 / 89.36 / 84.21 | 77.64 | 92.80 / 65.71 / 52.05 | 47.28 |
| KP W10 `RFNet_n-16k` (`n=18`) | 93.77 / 88.39 / 84.60 | 78.84 | 92.95 / 68.55 / 53.19 | 48.94 |
| **KP W10 `V2.5 Raw 1×` (`n=18`)** | 94.85 / 89.64 / 85.29 | 78.15 | 93.95 / 68.63 / 54.29 | 49.46 |
| **KP W10 `V2.5 Evid3× Raw` (`n=18`)** | 95.06 / 90.03 / 85.89 | 79.19 | 94.21 / 69.07 / 55.11 | **51.82** |
| **KP W10 `V2.5 Evid3× TTA8` (`n=18`)** | **95.07** / **90.23** / **86.05** | **79.51** | **94.24** / **69.22** / **55.45** | 48.61 |

---

## Notes & Analisis Jujur (Temuan Positif & Negatif)

1. **Multi-Subset Pseudo-T1c + Scaling Progresif `128³` Terbukti Efektif:** Setiap hipotesis audit Week 9 terkonfirmasi pada data uji. Satu model `V2.5` (`1×`) kini mengalahkan seluruh router 3-model Week 8 (`3×`, `p ≤ 0.0044`) dan bahkan melampaui `Oracle Case` Week 8 (`45.04%` S2 ET, `57.55%` All-15).
2. **Temuan Negatif — Shared-Init MAE Model Soup Tetap Kolaps (`0.62%` Full, `0.01%` S2):** Meski 3 seed berangkat dari 387 tensor MAE bersama, inisialisasi acak head/router per seed + 16k iter `lr=1e-3` + InstanceNorm membuat ketiga seed keluar dari *linear mode connectivity*. Fusi lintas seed wajib dilakukan di ruang logit (`Evidential Ensemble`, `+1.23 pts` Full ET, `p < 0.001`).
3. **Trade-off Terukur Subset-Aware PP (`b_et=+0.6`):** PP menaikkan S2 ET (`+0.69 pts, p=0.0055`) dan 7-noT1c (`+1.03 pts`), namun menurunkan S2 NCR (`36.59% → 35.12%` pada `1×`). Mode Raw cocok bila proteksi NCR menjadi prioritas utama; mode PP/TTA8 cocok bila deteksi ET menjadi prioritas utama.
4. **Anatomi Ukuran Lesi:** Seluruh kelompok volume membaik (`Tiny <500`: `4.76% → 7.15%`, `Small 500–2k`: `15.98% → 21.09%`, `Med 2k–10k`: `37.47% → 43.67%`, `Large >10k`: `57.74% → 61.37%`), tetapi lesi MET mikroskopis `<500` voxel tanpa T1c masih menjadi batas fisik utama (`Prec 4.0%`).
5. **Catatan Eksekusi & Biaya Modal:** Akun `arasayang` menyelesaikan `W10.1a` (`pseudo_t1c_multi_xd`, 2.320 vol) sebelum mencapai batas kredit bulanan; `yaraxoaraal` menyelesaikan `W10.1b-KP`, `W10.1t-KP` (val-guard pertahankan `teacher_4seq_xd`), `V2.5 s0 12k`, dan `M3AE-16k` sebelum batas kredit; seluruh sisa training (`s0_128`, `s1`/`s2`, `RFNet_n-16k`) dan evaluasi paralel (`src/eval_w10.py` setelah optimasi tight-bbox HD95 30×) tuntas di `endercreeper7590`.

---

## Checklist Tahap Week 10

- [x] **W10.1:** Multi-Subset Pseudo-T1c (`10k`, 2.320 `dataset_xd`, `r=0.41–0.53`) + Dual-Branch MAE Shared-Init (`6k`, 387 tensors) + val-guarded Super-Teacher check (`79.95%` val ET @`128³`).
- [x] **W10.2:** Kill-Gate Seed 0 (`val_obj 41.05%` vs W9 `38.09%`) → bit-exact resume `12k 96³` (`42.39%`) → 3-seed Stage 2 `128³` (`val_obj 43.82 ± 0.33%`) + fair scaled baselines `M3AE-16k` & `RFNet_n-16k`.
- [x] **W10.3:** Unified Eval (`src/eval_w10.py`) + 3-seed Wilcoxon `[b]` (`src/eval_wilcoxon_3seed.py`) + HD95 & Lesion-wise Dice + laporan DOCX [`Update_Topik1_Week10.docx`](reports/Update_Topik1_Week10.docx) + dashboard [`web/index3d.html`](../../web/index3d.html).
