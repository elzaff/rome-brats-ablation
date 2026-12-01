# Week 10 — True SOTA Scaling (24k–32k iter, 128³), Post-Processing & Final Benchmark

**Status:** 🔜 **PLANNED**  
**Target Akhir:** S2 ET **50–55%+** (GLI S2 ET **58–65%+**, MEN **60%+**, MET **40%+**), S2 NCR **≥ 30%**, 4-Seq ET **77–80%+**.

---

## Rencana Eksperimen (3 Tahap)

### W10.1 — Scaling Fair ke Resolusi & Budget Penuh
- **Clean MAE Pretraining** di 2.286+ volume non-val/non-test `data/dataset_xd.csv` (0% test/val leakage) sebagai satu inisialisasi bersama (memungkinkan **Weight-Space Model Soup** lintas seed tanpa permutation collapse seperti di Week 8!).
- **Fine-Tuning 3 Seed `RoME-BraTS`:** 24k–32k iterasi dengan patch **`128³`** (atau 24k `96³` → 8k `128³` fine-tune).
- **Baseline Pembanding Adil di Budget Identik:** `M3AE-32k` dan `RFNet_n-32k` (3 seed) agar bukti keunggulan arsitektur tidak tercampur dengan efek scaling budget.

### W10.2 — Val-Fitted Final Inference Pipeline (Zero Test Leakage)
Dua mode inferensi yang seluruh hyperparameter-nya di-fit ketat di `val`:
1. **Mode 1-Model Efisien:** Shared-init 3-seed Model Soup + `MMA-LTS` temperature calibration + BraTS connected-component false-positive filter + hierarki anatomi (`ET ⊆ TC ⊆ WT`) + 8-flip TTA.
2. **Mode Puncak (Peak SOTA):** Voxel-Wise Evidential Router (`RoME-BraTS` + `M3AE-32k` + `RFNet_n-32k`) + `MMA-LTS` + BraTS post-processing + 8-flip TTA.

### W10.3 — Evaluasi Komprehensif & Benchmark Literatur Jujur
- Evaluasi lengkap seluruh **15 kombinasi sekuens** (3 seed):
  - Region Dice (WT, TC, ET, NCR, ED) + Relative Drop (%)
  - Precision & Recall ET per pasien
  - **HD95 (Hausdorff Distance 95%)** & **Lesion-wise Dice** (standar resmi BraTS 2023)
  - Paired per-patient Wilcoxon signed-rank (`src/eval_wilcoxon_3seed.py`)
- **Perbandingan Literatur Jujur (Apples-to-Apples):**
  - Tabel terpisah **GLI-only (18 pasien)** vs literatur BraTS 2023 (M3AE, mmFormer, IM-Fuse, UniME, HK-Fuse) — karena mayoritas paper hanya mengevaluasi glioma.
  - Tabel lengkap **GLI + MEN + MET (61 pasien)** untuk menunjukkan generalisasi klinis lintas 3 jenis tumor.
- Pembaruan final dashboard interaktif [`web/index3d.html`](../../web/index3d.html) dan penyusunan laporan akhir KP.
