# Master Plan Tracker: Week 8, 9, 10 (SOTA Brain Tumor Segmentation — Missing T1c)

Tanggal dibuat: 2026-12-01 (diperbarui setelah penyelesaian penuh Week 8).  
Target utama: SOTA pada Skenario 2 (`T1n+T2w+T2f`, T1c hilang) sekaligus menjaga NCR, 4-sequence lengkap, dan seluruh 15 kombinasi sekuens pada BraTS 2023 (`270 train / 56 val / 61 test`, campuran GLI/MEN/MET).

## Aturan Wajib (Arahan Mba Sabrina + Anti-Leakage)
- `[a]` Lengkapi `RFNet_n` (`rfnet3d:x_w2_kd_ds_ema_sf_n`) menjadi 3 seed (0, 1, 2) untuk membuktikan pemulihan NCR lintas seed. ✅ **DONE** (`+3.56 pts`, `p < 0.001`)
- `[b]` Seluruh klaim peningkatan wajib menyertakan uji **Wilcoxon signed-rank per pasien** setelah merata-ratakan Dice tiap pasien lintas 3 seed (`src/eval_wilcoxon_3seed.py`). ✅ **DONE**
- **Zero Test Leakage:** Seluruh bobot router, temperature calibration (`MMA-LTS`), offset logit ET, dan post-processing HANYA dipilih/dilatih di `val` (atau 5-fold CV di `train/val`).
- **Dual-Profile Execution (Opsi 1):**
  - `yaraxoaraal`: menjalankan `RFNet_n` seed 1 & 2 (`brats3d-ablation` punya 387 prep + seed 1/2 Week 7).
  - `arasayang`: menjalankan `MedNeXt3D-FiLM` (Expert ke-3), Router Week 8, Pseudo-T1c (`data/dataset_xd.csv` 2.403 prep), `RoME-BraTS` (Week 9), dan Scaling SOTA (Week 10).

---

## Week 8 — Fix `[a]` & `[b]`, Expert Ke-3, & Oracle-Chasing Routers (8.000 iter) ✅ DONE
Laporan lengkap: [`../weeks/week08_rfnet_wnrc_mednext_routers/README.md`](../weeks/week08_rfnet_wnrc_mednext_routers/README.md)

- [x] **W8.0:** Jalankan `rfnet3d:x_w2_kd_ds_ema_sf_n` seed 1 & 2 di `yaraxoaraal` + buat `src/eval_wilcoxon_3seed.py`. *(Hasil 3-seed: S2 NCR `23.67% → 27.23 ± 1.92%`, `p < 0.001`; S2 ET utuh `40.57%`.)*
- [x] **W8.1:** Buat `src/router_w8.py` dan uji 6 strategi router/merging nol-leakage (Model Soup [negative result: permutation collapse 0%], MMA-LTS Fusion, Subset `G-Router`, Voxel Evidential/QMF + SIMPLE, 3D Spatial Meta-Router 5-fold val CV, Cascade AutoMix) + Case/Voxel Oracle.
- [x] **W8.2:** Tambah Expert ke-3 (`mednext3d`: large-kernel 3D depthwise + Selective-Kernel bottleneck + Modality-Mask FiLM) di `src/pipeline3d.py`, smoke test 30 iter, latih 3 seed + kontrol `x_sf` di `arasayang`. *(Hasil: `+7.28 pts` S2 ET, korelasi error terendah `0.950` dgn RFNet_n.)*
- [x] **W8.3:** Sinkronisasi checkpoint seed 1 & 2 ke `arasayang`, jalankan Full 3-Seed Pool (`M3AE` + `RFNet_n` + `MedNeXt3D`), jalankan `src/eval_wilcoxon_3seed.py`, tulis laporan lengkap Week 8. *(Hasil 3-seed: `mma_lts` S2 ET `43.11%`, `evidential_qmf` Full `75.16%` & All-15 `55.87%`, `spatial_s_router` S2 NCR `27.43%` & GLI `47.98%`, `oracle_voxel` S2 ET `55.92%`.)*

---

## Week 9 — Satu Model Terpadu Ber-Router (`RoME-BraTS V2`) + Pseudo-T1c + Frozen Super-Teacher Proto-KD (8.000 iter) ✅ DONE
Laporan lengkap & hasil 3-seed Wilcoxon `[b]`: [`../weeks/week09_rome_brats/README.md`](../weeks/week09_rome_brats/README.md)  
Biaya aktual terukur dengan Successive Halving (`2k → 4k → 8k`): **~$11.96** *(hemat ~29% dari estimasi awal $15.75–$16.80)*.

- [x] **W9.1 (Paralel di `arasayang`, ~$1.69):**
  - **W9.1a:** Stage-1 Tumor-Weighted Heteroscedastic Pseudo-T1c Synthesizer (`8k` iter, balanced `30/30/40 GLI/MEN/MET`, 2.320 pasien bersih `dataset_xd.csv`). *(Hasil: `val` Brain MAE `0.438`, MET terbaik `0.393`, kalibrasi `sig_err_corr = +0.507`; lulus Kill Gate `+1.28` S2 ET vs A2.)*
  - **W9.1b:** **Frozen 4-Seq Super-Teacher** (`12k` iter, balanced `30/30/40`, 2.320 pasien bersih). *(Hasil: KP `val` Full ET `79.07%`, `test` Full ET `77.52%`, NCR `64.88%`, WT `84.60%`.)*
- [x] **W9.2 (`src/romebrats_w9.py` di `yaraxoaraal`, ~$4.06):** Successive Halving (`2k → 4k → 8k`) `A1/A2/A3` → `A3` menang Halving (`val_obj 35.04%`, Full ET `76.04%`, S2 NCR `29.87%`); diagnostik nol-leakage menemukan triple ET over-prediction & ketergantungan penuh Pseudo-T1c → diperbaiki native pada **`RoME-BraTS V2`** (Branch 1 Pure-MRI RFM+SK + Branch 2 Pseudo-T1c Uni-Encoder + Class-Aware Voxel `S-Router 4×2` + lepas Tversky `β=0.7`), melompatkan S2 ET **`+2.39 pts` (`p = 0.0006`)**.
- [x] **W9.3 (Paralel di `yaraxoaraal`, ~$6.21):** Validasi penuh 3-seed `RoME-BraTS V2` + Wilcoxon `[b]` + analisis gate spasial `g_c(x,y,z)`. *(Hasil 3-seed, 1 model 1× cost: **Full 4-seq ET `75.47 ± 1.23%`** [rekor, `+3.22 p<0.0001` vs M3AE], **S2 ET `42.94 ± 0.40%`** [`+2.11 p=0.0393` vs M3AE, 6.4× lebih stabil, setara router 3-model W8 pada 1/3 cost], **S2 NCR `28.96 ± 0.36%`** [rekor, `+5.10 p=0.0039` vs `mma_lts`], **GLI `49.44%`**, **MEN `51.55%`**, **MET `32.82%`**, **All-15 `54.97%`** [`p<0.0001` vs semua single model].)*

---

## Week 10 — True SOTA Scaling (24k–32k iter, 128³), Post-Processing BraTS, & Final Benchmark 🔜 NEXT
Detail spesifikasi: [`../weeks/week10_sota_scaling/README.md`](../weeks/week10_sota_scaling/README.md)  
Target: S2 ET **50–55%+** (GLI S2 ET **58–65%+**, MEN **60%+**, MET **40%+**), 4-seq ET **77–80%+**.

- [ ] **W10.1:** Scaling 3 seed `RoME-BraTS` (24k–32k iter, 128³ / 96³→128³ fine-tune, MAE pretrain `data/dataset_xd.csv` bersih) + baseline pembanding (`M3AE-32k`, `RFNet_n-32k`) di budget sama.
- [ ] **W10.2:** Final inference pipeline (fit di `val`): shared-init 3-seed Model Soup (mode 1-model) & Evidential Voxel Router (mode puncak) + `MMA-LTS` + BraTS connected-component FP filter & hierarki `ET ⊆ TC ⊆ WT` + 8-flip TTA.
- [ ] **W10.3:** Evaluasi lengkap 15 kombinasi (Dice, Relative Drop, Precision/Recall, HD95, Lesion-wise Dice), Wilcoxon `[b]`, benchmark jujur GLI-only vs literatur BraTS 2023 (M3AE/mmFormer/IM-Fuse/UniME/HK-Fuse), update `weeks/week10_sota_scaling/README.md` & `web/index3d.html`.
