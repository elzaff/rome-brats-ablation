# Week 4 — Scenario-Order Curriculum & UAF-AIMM Audit

**Periode:** 18–21 Oktober 2026  
**Fokus:** Menguji curriculum berbasis urutan skenario (saran mentor) dan mengaudit replikasi UAF-AIMM sebelum merancang metode baru.

---

## Ringkasan & Tujuan

- Menguji curriculum modality dropout bertahap pada M3AE ringkas (8.000 iterasi):
  - `0–10%`: 4 sekuens lengkap
  - `10–30%`: + semua kombinasi yang masih punya T1c
  - `30–50%`: + Skenario 2 (`t1n+t2w+t2f`)
  - `50–100%`: semua 15 kombinasi (dan varian `curriculum_t1c` yang memaksa 90% dropout kehilangan T1c di paruh akhir).
- Mereplikasi UAF-AIMM di Kaggle (`experiments/kaggle_uafaimm/`) dan memverifikasi reliabilitas klaim paper.
- Studi literatur mendalam (`docs/RINGKASAN_PAPER.md`, `weeks/week05_et_weight_kd_ds_ema/RISET_KURIKULUM_BOBOT_KELAS.md`).

---

## Hasil Utama (61 Pasien Uji, Dice %)

Sumber terverifikasi: [`web/curriculum/`](../../web/curriculum/) (`m3ae__adaptive.json`, `m3ae__curriculum.json`, `m3ae__curriculum_t1c.json`) dan laporan Week 4–5.

| Varian M3AE (8k iter, seed 0) | 4-Seq ET | S2 ET | S2 TC | 7-noT1c ET | 8-withT1c ET |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Kontrol (`adaptive`) | **70.7** | **35.6** | **44.3** | **28.2** | 65.9 |
| `curriculum` (urutan skenario) | 69.9 | 34.1 | 41.9 | 26.2 | **66.7** |
| `curriculum_t1c` (kompensasi porsi T1c hilang) | 69.1 | 35.5 | — | — | — |

---

## Notes & Temuan

- **Negative result 1 — Curriculum urutan skenario gagal:** Menunda kasus tanpa T1c menurunkan porsi paparan tanpa T1c dari ~33% menjadi ~18%, menjatuhkan S2 ET (`35.6 → 34.1%`). Mengembalikan porsi di tahap akhir (`curriculum_t1c`) hanya menyamai kontrol (`35.5%`) sambil menurunkan 4-seq ET (`70.7 → 69.1%`).
- **Negative result 2 — UAF-AIMM dikeluarkan dari acuan:** Venue meragukan, klaim ET 88% tanpa T1c tidak konsisten dengan literatur utama, dan replikasi menghasilkan NCR 0%.
- **Analisis error membuka arah baru:** 10 dari 61 pasien uji mendapat Dice ET < 0.1 di Skenario 2 — model terlalu konservatif (recall ET sangat rendah) saat T1c hilang. Dari sini lahir hipotesis **curriculum bobot loss ET khusus patch tanpa T1c** + **ET-focused self-distillation** (terinspirasi HAD-Net, MIDL 2021).

---

## Artefak & Kode

- Skrip Kaggle curriculum & UAF-AIMM: [`experiments/kaggle_curriculum/`](../../experiments/kaggle_curriculum/), [`experiments/kaggle_uafaimm/`](../../experiments/kaggle_uafaimm/)
- Hasil JSON: [`web/curriculum/m3ae__curriculum.json`](../../web/curriculum/m3ae__curriculum.json), [`web/curriculum/m3ae__curriculum_t1c.json`](../../web/curriculum/m3ae__curriculum_t1c.json)
- Laporan gabungan Week 4 & 5: [`../week05_et_weight_kd_ds_ema/reports/Update_Topik1_Week4_Week5_Revisi.docx`](../week05_et_weight_kd_ds_ema/reports/Update_Topik1_Week4_Week5_Revisi.docx)

---

## Plan Next Week

Lanjut ke **[Week 5 — Curriculum ET Weight + ET-KD + Deep Supervision + EMA](../week05_et_weight_kd_ds_ema/README.md)**:
1. Jalankan ablasi sistematis bobot kelas ET (`w2/w3/w5`), ET-focused self-distillation, deep supervision, EMA, region loss, dan bottleneck feature KD pada M3AE (8.000 iterasi).
2. Analisis trade-off ET vs NCR dan uji kalibrasi ambang ET + 8-flip TTA saat inferensi.
