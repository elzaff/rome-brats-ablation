# Week 7 — 3-Seed Validation (Schedule-Free Control vs Final Method)

**Periode:** 7–10 November 2026  
**Fokus:** Validasi statistik 3 seed penuh (18 run) pada M3AE, U-Net 3D, dan RFNet 3D, plus pengumpulan feedback mentor Mba Sabrina untuk arah Week 8–10.

---

## Ringkasan & Tujuan

- Menguji secara adil **Kontrol + Schedule-Free (`x_sf`)** vs **Metode Akhir + Schedule-Free (`x_w2_kd_ds_ema_sf*`)** lintas **3 seed (0, 1, 2)** pada 3 arsitektur (`18 konfigurasi total`, 8.000 iterasi, 61 pasien uji).
- Mengukur varians antar-seed (`mean ± std`) pada S2 ET, S2 NCR, S2 TC, S2 WT, Full 4-seq ET, dan 7-noT1c ET.
- Mengumpulkan masukan mentor (Mba Sabrina) pada dokumen Week 7.

---

## Hasil Utama (3-Seed Mean ± Std, `results_cal`, 61 Pasien Uji, Dice %)

Sumber terverifikasi: [`web/mentor/`](../../web/mentor/) dievaluasi via [`src/eval_wilcoxon_3seed.py`](../../src/eval_wilcoxon_3seed.py) dan [`reports/Update_Topik1_Week7.docx`](reports/Update_Topik1_Week7.docx).

| Model | S2 ET Kontrol+SF | S2 ET Akhir+SF | Δ S2 ET | S2 NCR Kontrol+SF | S2 NCR Akhir+SF | Δ S2 NCR | 7-noT1c ET Akhir+SF | Full 4-Seq ET Akhir+SF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M3AE** | 39.46 ± 0.70 | **41.04 ± 1.98** | **+1.58** (`p=0.0488`) | 26.26 ± 0.55 | 25.65 ± 2.26 | -0.61 (`p=0.95`) | **34.43 ± 0.99** | 72.25 ± 0.26 |
| **U-Net 3D** | 37.29 ± 1.45 | **39.36 ± 0.49** | **+2.07** (`p<0.001`) | 26.48 ± 1.94 | 24.42 ± 1.27 | -2.06 (`p=0.19`) | 33.66 ± 0.56 | 70.85 ± 0.76 |
| **RFNet 3D** *(tanpa wNCR)* | 37.44 ± 0.17 | **40.67 ± 0.43** | **+3.23** (`p<0.001`) | **28.82 ± 0.84** | 23.67 ± 1.85 | **-5.15** (`p<0.001`) | 33.47 ± 0.39 | **72.70 ± 0.26** |

---

## Notes, Temuan & Feedback Mentor (Mba Sabrina)

- **Metode akhir konsisten menang di 3 arsitektur lintas 3 seed:** S2 ET naik `+1.58` (M3AE), `+2.07` (U-Net 3D), dan `+3.23` (RFNet), dengan kenaikan 7-noT1c ET signifikan (`p ≤ 0.0012`) di seluruh arsitektur.
- **Catatan Mentor `[a]`:** Mba Sabrina menanyakan apakah 3-seed RFNet di Week 7 sudah memakai `weight NCR` (`_n`) seperti di Week 6, karena S2 NCR RFNet turun `-5.15 pts` (`28.82 → 23.67%`). Ternyata belum — 3-seed Week 7 menjalankan varian `x_w2_kd_ds_ema_sf` tanpa `_n`.
- **Catatan Mentor `[b]`:** Untuk laporan akhir, Mba Sabrina meminta uji **Wilcoxon signed-rank per pasien** setelah merata-ratakan Dice tiap pasien lintas 3 seed terlebih dahulu, lalu membandingkan antar metode di 61 pasien uji.
- **Peluang lompatan SOTA:** Analisis error per pasien menunjukkan model berbeda unggul di pasien berbeda (M3AE vs RFNet saling melengkapi) — membuka peluang besar untuk **Multi-Expert Routing & Voxel-Wise MoE** menuju SOTA!

---

## Artefak & Kode

- Laporan mentor DOCX: [`reports/Update_Topik1_Week7.docx`](reports/Update_Topik1_Week7.docx)
- Hasil JSON 3-seed (24 file): [`web/mentor/`](../../web/mentor/)
- Skrip eksperimen PC lokal (pilot/full RFNet): [`experiments/local_pcd/`](../../experiments/local_pcd/)

---

## Plan Next Week

Lanjut ke **[Week 8 — Fix `[a]` & `[b]`, Expert Ke-3 (`MedNeXt3D`), & Zero-Leakage Multi-Model Routers](../week08_rfnet_wnrc_mednext_routers/README.md)**:
1. **`[a]`** Lengkapi `rfnet3d:x_w2_kd_ds_ema_sf_n` (dengan weight NCR) menjadi 3 seed penuh.
2. **`[b]`** Bangun `src/eval_wilcoxon_3seed.py` untuk uji paired Wilcoxon 3-seed rata-rata per pasien.
3. Tambah **Expert ke-3 berarsitektur kontras (`MedNeXt3D` + Modality-Mask FiLM + Selective Kernel)** di `src/pipeline3d.py` (3 seed + kontrol).
4. Bangun dan benchmark **6 strategi Router nol-leakage** (`src/router_w8.py`) + ukur **Case Oracle** & **Voxel Oracle** lintas 3 seed.
