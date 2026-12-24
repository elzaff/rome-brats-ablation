# 3D Brain Tumor Segmentation under Missing T1c (BraTS 2023)

Penelitian dan implementasi segmentasi tumor otak 3D tahan-modalitas-hilang (*Missing-Modality Robustness*) pada **BraTS 2023** (387 pasien campuran **Glioma [GLI]**, **Meningioma [MEN]**, dan **Metastasis [MET]**), dengan fokus utama mempertahankan performa **Enhancing Tumor (ET)** saat sekuens kontras **T1c hilang** (Skenario 2: `T1n + T2w + T2f`) sekaligus menjaga **NCR**, input 4-sekuens lengkap, dan seluruh 15 kombinasi sekuens.

---

## Laporan kerja praktik Week 11–14

**[Baca laporan lengkap di GitHub](docs/PROGRES_WEEK_11_14.md)** · [Unduh Word](weeks/reports/Update_Topik1_Week11-14.docx) · [Data dan sumber grafik](weeks/reports/figures/manifest.json)

Pada 56 pasien validasi tanpa T1c, penggabungan prediksi dari delapan orientasi MRI (TTA) menaikkan rerata Dice ET dari **49,85% menjadi 51,03%**. Kenaikannya 1,18 poin persentase (IK 95%: 0,45 hingga 1,93). Namun, proporsi lesi ET kecil yang terdeteksi tidak meningkat. Hasil validasi ini terpisah dari skor 61 pasien uji pada tabel Week 1–10.

| Minggu | Pertanyaan dan hasil | Laporan |
| :-- | :-- | :-- |
| 11 | **V3 dan V3n.** Dibandingkan V3, V3n meningkatkan Dice NCR 1,23 poin, tetapi menurunkan Dice ET 0,21 poin pada seed 0. | [Word](weeks/week11_rome_brats_v3/reports/Update_Topik1_Week11.docx) |
| 12 | **Decoder dan replikasi.** Decoder kontrol mencapai 50,05% pada seed 12. Rerata tiga seed 49,85%, sedangkan gabungan prediksinya 49,91%. | [Word](weeks/week12_decoder/reports/Update_Topik1_Week12.docx) |
| 13 | **Hard ET.** Memberi bobot tambahan pada voxel yang sulit menghasilkan Dice ET 49,49%, dibandingkan 49,59% pada kontrol dengan pelatihan yang sama panjang. | [Word](weeks/week13_hard_et/reports/Update_Topik1_Week13.docx) |
| 14 | **Pemilihan lesi dan TTA.** TTA meningkatkan Dice ET pada ketiga cara memilih pusat patch. Rerata tertinggi berasal dari decoder acuan dengan TTA. | [Word](weeks/week14_lesions_tta/reports/Update_Topik1_Week14.docx) |

![Week 14: TTA meningkatkan Dice ET sekitar satu poin pada ketiga skema. Selisih sampling lesi terhadap voxel mendekati nol.](weeks/reports/figures/week14.png)

Titik menunjukkan rerata selisih Dice ET, garis menunjukkan interval kepercayaan 95% dari 5.000 sampel bootstrap berpasangan. Skor tiga seed dirata-ratakan per pasien sebelum pengambilan sampel ulang. Setiap seed fine-tuning berawal dari checkpoint V3 yang sama. [Data grafik Week 14](web/week14/lesions_tta.json)

### Hasil dan kode eksperimen

- **Week 11:** [Catatan dan protokol](weeks/week11_rome_brats_v3/README.md), [validasi seed 0](web/week11/validation_seed0.csv), [selisih V3n](web/week11/validation_delta_seed0.csv), [sensitivitas bobot ET](web/week11/score_sensitivity_seed0.csv).
- **Week 12:** [Dua modul pendahuluan](src/v3_light_heads.py) dan [hasilnya](web/week12/v3_light_heads.json), [ablasi decoder](src/week12_decoder.py) dan [skor](web/week12/decoder_ablation.json), [replikasi](src/week12_ensemble.py) dan [hasil tiga seed](web/week12/decoder_ensemble.json).
- **Week 13:** [Hard ET](src/week13_hard_et.py), [ringkasan](web/week13/hard_et.json), hasil seed [12](web/week13/hard_et_seed12.json), [13](web/week13/hard_et_seed13.json), [14](web/week13/hard_et_seed14.json).
- **Week 14:** [Sampling dan TTA](src/week14_lesions.py), [ringkasan](web/week14/lesions_tta.json), hasil seed [12](web/week14/lesions_tta_seed12.json), [13](web/week14/lesions_tta_seed13.json), [14](web/week14/lesions_tta_seed14.json).
- **Analisis tambahan Week 10:** [Shapley](web/week10/shapley_v25_raw.csv) dan [uji berpasangan ET](web/week10/paired_et_v25_raw.csv) dari arsip uji V2.5, bukan hasil pengujian V3.

Nama folder keluaran di PC lab dipertahankan agar checkpoint tetap terbaca. `runs/week13_ensemble` memuat replikasi Week 12, `runs/week14_hard_et` memuat Hard ET Week 13, dan `runs/week14_lesions` memuat eksperimen Week 14. Pada JSON uji pendahuluan, `week12` dan `week13` menandai perbandingan modul per voxel dan modul spasial. Kedua uji ini dibahas di Week 12.

### Perangkat penyusunan laporan

Panduan penulisan dan visualisasi: T. Kassis, V. Agarwal, Y. He, D. Patel, dan A. M. Brueckner, “[Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065),” arXiv:2609.00065, 2026. Rujukan ini terkait penyajian laporan, bukan sumber skor segmentasi.

## Ringkasan Progres (Week 1 – Week 10)

Seluruh angka 3D di bawah diukur pada **61 pasien uji identik** (`18 GLI / 17 MEN / 26 MET`) dengan split tetap (`270 train / 56 val / 61 test`) dan **0% test leakage** (seluruh kalibrasi & bobot router di-fit hanya di `val`).

| Tahap | Model / Metode Utama | Budget | Seeds | S2 ET (no T1c) | S2 NCR | Full 4-Seq ET | All-15 ET | Catatan Kunci |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| [Week 1](weeks/week01_2d_baseline/README.md) | 2D `segformer_b2:v2` | 2D | 1 | 51.3% | 18.5% | 77.7% | — | Baseline 2D slice; tanpa dropout S2 ET 3.8–10.8% |
| [Week 2](weeks/week02_3d_baselines/README.md) | 3D `m3ae:adaptive` / `rfnet3d:adaptive` | 8k iter | 1 | 35.9% / 36.6% | 28.1% / 27.8% | 71.9% / 69.2% | — | Migrasi penuh volume 3D (`96³`), 6 arsitektur |
| [Week 3](weeks/week03_official_m3ae/README.md) | Official M3AE (`30+30 ep`) vs Ringkas | 30+30 ep | 1 | 15.6% vs 35.9% | — | 67.2% vs 71.9% | — | Kode resmi underfit di budget pendek (min-max + random crop) |
| [Week 4](weeks/week04_curriculum_uafaimm/README.md) | Scenario Curriculum & Audit UAF-AIMM | 8k iter | 1 | 34.1%–35.5% | — | 69.1%–69.9% | — | Negative result: tunda T1c-hilang kurangi paparan & turunkan ET |
| [Week 5](weeks/week05_et_weight_kd_ds_ema/README.md) | M3AE + `w2 + ET-KD + DS + EMA` | 8k iter | 1 | 40.0% | 24.8% | 71.3% | — | Terobosan >40% (`+4.4 pts, p<0.001`); NCR turun `-3.9 pts` |
| [Week 6](weeks/week06_schedule_free_cross_arch/README.md) | + **Schedule-Free AdamW** (3 arsitektur) | 8k iter | 1 | 40.7% / 41.2% | 27.6% / 27.1% | 71.9% / 71.6% | — | SF pulihkan NCR M3AE; metode menang atas kontrol+cal di 3 arch |
| [Week 7](weeks/week07_3seed_validation/README.md) | Validasi 3-Seed (M3AE / UNet / RFNet) | 8k iter | 3 | 41.04% / 40.67% | 25.65% / 23.67% | 72.25% / 72.70% | 52.63% | 18 run 3-seed; catatan mentor `[a]` wNCR & `[b]` Wilcoxon |
| [Week 8](weeks/week08_rfnet_wnrc_mednext_routers/README.md) | Fix `[a]` `RFNet_n` + `MedNeXt3D` (3s) | 8k iter | 3 | 40.57% / 38.30% | 27.23% / 22.01% | 72.73% / 71.13% | 52.90% | `[a]` NCR pulih `+3.56 pts (p<0.001)`; MedNeXt `+7.28 pts` |
| [Week 8](weeks/week08_rfnet_wnrc_mednext_routers/README.md) | Zero-Leakage Routers (`M3AE+RFNet_n+MedNeXt`, 3×) | 8k iter | 3 | 43.11 ± 0.62% | 27.43 ± 0.93% *(S-Router)* | 75.16 ± 0.41% *(Evid)* | 55.87 ± 0.52% *(Evid)* | `+2.06` S2 ET, `+2.91` Full ET, `+3.23` All-15 (`p<0.001`) |
| [Week 9](weeks/week09_rome_brats/README.md) | `RoME-BraTS V2` (1 Model Tunggal, 1×) | 8k iter | 3 | 42.94 ± 0.40% | 28.96 ± 0.36% | 75.47 ± 1.23% | 54.97 ± 1.13% | Setara router 3-model W8 pada 1/3 biaya; rekor NCR `+5.10` vs mma_lts |
| [Week 10](weeks/week10_sota_scaling/README.md) | Fair Scaled Baselines: `M3AE-16k` / `RFNet_n-16k` | 16k (`128³`) | 1 | 44.78% / 43.64% | 33.01% / 34.63% | 74.24% / 77.31% | 56.61% / 56.92% | Kontrol setara 12k `96³` + 4k `128³` |
| **[Week 10](weeks/week10_sota_scaling/README.md)** | **`RoME-BraTS V2.5 + PP` (1 Model, 1×)** | **16k (`128³`)** | **3** | **46.73 ± 0.23%** | **35.12 ± 1.49%** *(Raw 36.59%)* | **76.47 ± 0.27%** | **58.59 ± 0.29%** | **Kalahkan W9 V2 (`+4.18 p<0.001`), W8 Router `3×` (`p≤0.004`), & `Oracle Case` W8 (`45.04%`) dalam 1× cost** |
| **[Week 10](weeks/week10_sota_scaling/README.md)** | **`RoME-BraTS V2.5 Evid3× + TTA8` (3×)** | **16k (`128³`)** | **3-ens** | **47.15%** | **35.29%** *(Raw 37.54%)* | **78.78%** | **59.53%** *(PP)* | **Rekor tertinggi semua metrik (Full HD95 12.7 mm, LDice 47.82%; S2 LDice 22.70%; GLI Full ET 86.05%)** |

---

## Navigasi Per Minggu (Hasil, Notes, & Plan Next Week)

Setiap folder minggu berisi `README.md` terstruktur (**Ringkasan**, **Tabel Hasil**, **Notes & Analisis Jujur**, **Artefak**, dan **Plan Next Week**) beserta laporan aslinya:

| Minggu | Folder | Fokus Utama | Status |
| :---: | :--- | :--- | :---: |
| **Week 1** | [`weeks/week01_2d_baseline/`](weeks/week01_2d_baseline/README.md) | 2D Missing-Modality Baselines (19 run, viewer 2D) | ✅ Done |
| **Week 2** | [`weeks/week02_3d_baselines/`](weeks/week02_3d_baselines/README.md) | 3D Volumetric Benchmark (6 arsitektur, viewer 3D) | ✅ Done |
| **Week 3** | [`weeks/week03_official_m3ae/`](weeks/week03_official_m3ae/README.md) | Reproduksi & Audit Kode Resmi M3AE (`30+30 ep`) | ✅ Done |
| **Week 4** | [`weeks/week04_curriculum_uafaimm/`](weeks/week04_curriculum_uafaimm/README.md) | Curriculum Urutan Skenario & Audit UAF-AIMM | ✅ Done |
| **Week 5** | [`weeks/week05_et_weight_kd_ds_ema/`](weeks/week05_et_weight_kd_ds_ema/README.md) | Ablasi Curriculum ET Weight + ET-KD + DS + EMA (`40.0%`) | ✅ Done |
| **Week 6** | [`weeks/week06_schedule_free_cross_arch/`](weeks/week06_schedule_free_cross_arch/README.md) | Schedule-Free AdamW, Proteksi NCR, & Uji 3 Arsitektur | ✅ Done |
| **Week 7** | [`weeks/week07_3seed_validation/`](weeks/week07_3seed_validation/README.md) | Validasi 3-Seed Penuh (18 run) & Feedback Mentor `[a]`/`[b]` | ✅ Done |
| **Week 8** | [`weeks/week08_rfnet_wnrc_mednext_routers/`](weeks/week08_rfnet_wnrc_mednext_routers/README.md) | Fix `[a]`/`[b]`, Expert C (`MedNeXt3D`), & 6 Router + Oracle (3-seed) | ✅ Done |
| **Week 9** | [`weeks/week09_rome_brats/`](weeks/week09_rome_brats/README.md) | `RoME-BraTS V2` Unified Internal-Router + Pseudo-T1c + Super-Teacher Proto-KD (3-seed) | ✅ Done |
| **Week 10** | [`weeks/week10_sota_scaling/`](weeks/week10_sota_scaling/README.md) | `RoME-BraTS V2.5` (`128³` 16k, Multi-Subset Pseudo-T1c, HD95 & Lesion-wise Dice, 3-seed) | ✅ Done |
| **Week 11** | [`weeks/week11_rome_brats_v3/`](weeks/week11_rome_brats_v3/README.md) | Pseudo-T1c, RoME-BraTS V3 dan V3n (`128³`, 24k, seed 0) | Validasi selesai |
| **Week 12** | [Decoder dan replikasi](weeks/week12_decoder/reports/Update_Topik1_Week12.docx) | Uji pendahuluan, ablasi NCR, tiga seed dan ensemble | Validasi selesai |
| **Week 13** | [Hard ET](weeks/week13_hard_et/reports/Update_Topik1_Week13.docx) | Pembobotan voxel ET yang sulit, tiga seed | Validasi selesai |
| **Week 14** | [Sampling dan TTA](weeks/week14_lesions_tta/reports/Update_Topik1_Week14.docx) | Pemilihan pusat patch dan inferensi delapan orientasi | Validasi selesai |

[Catatan eksperimen Week 8–10](docs/PLAN_WEEK_8_9_10.md) · [Hasil validasi Week 11–14](docs/PROGRES_WEEK_11_14.md)

---

## Struktur Repositori

```text
.
├── README.md                              # Ringkasan proyek, tabel progres, & navigasi
├── .gitignore                             # Mengecualikan raw PNG/ZIP, PDF paper, bobot .pt, cache
├── src/                                   # Kode inti training, routing, & evaluasi
│   ├── pipeline3d.py                      # Framework utama 3D (UNet3D, HeMIS, RFNet, mmFormer, ShaSpec, M3AE, MedNeXt3D)
│   ├── router_w8.py                       # Benchmark 6 strategi router nol-leakage + Case/Voxel Oracle (GPU)
│   ├── pretrain_w9.py                     # Tahap 1 Week 9: Heteroscedastic Pseudo-T1c & 4-Seq Super-Teacher (dataset_xd)
│   ├── romebrats_w9.py                    # Tahap 2-3 Week 9: RoME-BraTS V2 + Successive Halving (2k->4k->8k)
│   ├── pretrain_w10.py                    # Tahap 1 Week 10: Multi-Subset Pseudo-T1c (7 no-T1c), MAE Shared-Init, & Teacher val-guard
│   ├── romebrats_w10.py                   # Tahap 2 Week 10: RoME-BraTS V2.5 (12k 96³ -> 4k 128³) & Fair Scaled Baselines
│   ├── eval_w10.py                        # Tahap 3 Week 10: Unified Eval (3-seed, Evid3x, Soup, TTA8, HD95, Lesion-wise Dice)
│   ├── v3_core.py                         # Model V3, pemuatan volume lokal, augmentasi GPU, dan loss
│   ├── train_v3_local.py                  # Pelatihan Pseudo-T1c, V3, V3n dan validasi lokal
│   ├── eval_wilcoxon_3seed.py             # Evaluasi 3-seed & paired Wilcoxon per pasien (arahan mentor [b], Week 7–10)
│   ├── m3ae_modal.py                      # Runner Modal untuk kode resmi M3AE (Week 3)
│   ├── pipeline.py                        # Pipeline baseline 2D (Week 1)
│   └── download_brats3d.py                # Downloader BraTS 2023 ke Modal Volume
├── weeks/                                 # Dokumentasi, hasil, notes, laporan DOCX, & plan per minggu
│   ├── week01_2d_baseline/
│   ├── ...
│   ├── week08_rfnet_wnrc_mednext_routers/
│   ├── week09_rome_brats/
│   ├── week10_sota_scaling/
│   └── week11_rome_brats_v3/
├── docs/                                  # Dokumen referensi, tracker roadmap, ringkasan paper, & gambar
│   ├── PLAN_WEEK_8_9_10.md
│   ├── RINGKASAN_PAPER.md
│   ├── Topik_KP_Brain_Imaging.md
│   └── img/
├── data/                                  # Metadata split tambahan (2.286+ pasien BraTS 2023 non-val/non-test)
│   └── dataset_xd.csv
├── brain_segmentation/                    # Split utama KP (387 pasien); folder gambar di-gitignore
│   └── dataset.csv
├── web/                                   # Dashboard interaktif HTML + artefak JSON mentah semua eksperimen
│   ├── index.html                         # Viewer hasil 2D
│   ├── index3d.html                       # Viewer hasil 3D
│   ├── curriculum/                        # JSON ablasi Week 4–5
│   ├── mentor/                            # JSON 3-seed Week 6–7
│   ├── week8/                             # JSON RFNet_n, MedNeXt3D, & Router Week 8
│   ├── week9/                             # JSON Pseudo-T1c, Super-Teacher, Halving, & RoME-BraTS V2 (3-seed)
│   ├── week10/                            # JSON Multi-Subset Pseudo-T1c, V2.5 (3-seed, Evid3x, TTA8, HD95/LDice), & M3AE/RFNet_n 16k
│   └── week11/                            # JSON Pseudo-T1c, V3, V3n dan CSV validasi seed 0
├── experiments/                           # Runner eksperimen pendukung (Kaggle & PC lokal)
│   ├── kaggle_curriculum/
│   ├── kaggle_uafaimm/
│   └── local_pcd/
└── third_party/m3ae/                      # Kode resmi M3AE ber-patch (# KP:)
```

---

## Quickstart

### 1. Jalankan Evaluasi 3-Seed & Paired Wilcoxon (`[b]`)
```bash
python src/eval_wilcoxon_3seed.py --router-json \
  web/week8/router_w8__seed0_mrm.json \
  web/week8/router_w8__seed1_mrm.json \
  web/week8/router_w8__seed2_mrm.json
```

### 2. Buka Dashboard Visualisasi 2D & 3D
```bash
python -m http.server 8000 -d web
# 2D: http://localhost:8000/index.html
# 3D: http://localhost:8000/index3d.html
```

### 3. Training & Routing di Modal GPU (A100)
```bash
# Training model 3D (contoh: MedNeXt3D atau RFNet+wNCR)
modal run --detach src/pipeline3d.py --runs mednext3d:x_w2_kd_ds_ema_sf_n --seed 0 --spawn

# Evaluasi Multi-Model Router nol-leakage (15 subset)
modal run --detach src/router_w8.py \
  --runs m3ae__x_w2_kd_ds_ema_sf2,rfnet3d__x_w2_kd_ds_ema_sf_n,mednext3d__x_w2_kd_ds_ema_sf_n \
  --tag seed0_mrm --spawn
```
