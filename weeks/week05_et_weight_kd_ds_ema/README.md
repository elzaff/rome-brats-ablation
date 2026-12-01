# Week 5 — Curriculum ET Weight, ET-Focused KD, Deep Supervision & EMA

**Periode:** 22–30 Oktober 2026  
**Fokus:** Ablasi 15 run pada M3AE (8.000 iterasi) untuk menaikkan ET saat T1c hilang tanpa menambah iterasi dan tanpa mengorbankan 4 sekuens lengkap.

---

## Ringkasan & Tujuan

Menggabungkan empat komponen terarah ke M3AE ringkas (`src/pipeline3d.py`, mode `x_w2_kd_ds_ema`):
1. **Curriculum bobot ET khusus patch tanpa T1c (`w2`):** bobot loss ET naik bertahap `1 → 2` pada paruh pertama training; patch dengan T1c tetap berbobot `1`.
2. **ET-Focused Self-Distillation (`kd`):** guru = model sama dengan input 4-sekuens (no grad); penalti KL diperbesar pada voxel ET versi guru.
3. **Deep Supervision (`ds`):** 2 decoder level lebih dalam (bobot `1/2`, `1/4`).
4. **EMA (`ema`, decay 0.999):** smoothing bobot untuk evaluasi.

---

## Hasil Utama (61 Pasien Uji, Seed 0, Dice %)

Sumber terverifikasi: [`web/curriculum/`](../../web/curriculum/) dan [`UPDATE_MINGGU_28_OKT.md`](UPDATE_MINGGU_28_OKT.md).

| Varian M3AE (8k iter) | 4-Seq ET | S2 ET | S2 TC | S2 WT | S2 NCR | 7-noT1c ET | Catatan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Kontrol (`adaptive`) | 70.7 | 35.6 | 44.3 | 73.5 | **28.7** | 28.2 | Baseline |
| `+ w2` / `+ w3` / `+ w5` | — | 38.5 / 38.4 / 38.9 | — | — | 27.3 / 25.3 / 21.1 | — | Bobot besar tekan NCR |
| `+ deep supervision` | — | 39.1 | — | — | — | — | 4-seq tetap utuh |
| `+ EMA` | — | 38.2 | — | — | — | — | Naikkan subset T1c |
| `+ ET-focused KD` | — | 38.8 | — | — | — | — | Tambahan konsisten |
| Region loss + class sampling | — | 35.4–36.6 | — | — | ~18.0 | — | Tidak membantu |
| Bottleneck feature KD | — | 36.0 | — | — | — | — | Tidak membantu |
| **Metode Akhir (`x_w2_kd_ds_ema`)** | **71.3** | **40.0** | **47.0** | **74.1** | 24.8 | **32.9** | **+4.4 pts** (`+39/-17`, `p < 0.001`) |
| + Kalibrasi ambang ET (fit di val) | 71.3 | **40.6** | — | — | — | — | Kontrol + kalibrasi = 38.2% |
| + 8-flip TTA | — | 40.0 | — | — | — | **33.9** | With-T1c naik ke 67.1% |

Per kategori di S2 ET: **GLI `40.3 → 41.9%`**, **MEN `43.3 → 51.8%`**, **MET `27.4 → 31.0%`**. Relative drop ET turun `49.6% → 43.9%`.

---

## Notes & Temuan

- **Terobosan pertama menembus 40% S2 ET** pada budget 8k iterasi, sekaligus menaikkan 4-seq ET (`70.7 → 71.3%`) dan S2 WT (`73.5 → 74.1%`).
- **Trade-off jujur yang teridentifikasi:** S2 NCR turun `-3.9 pts` (`28.7 → 24.8%`) karena sebagian voxel NCR bergeser diprediksi sebagai ET.
- **Pertanyaan kausalitas:** Kalibrasi ambang ET pada kontrol saja sudah mengangkat S2 ET ke `38.2%`, sehingga di Week 6 perlu dibuktikan apakah metode akhir tetap unggul di atas **kontrol + kalibrasi** lintas arsitektur.

---

## Artefak & Kode

- Catatan & riset lengkap: [`UPDATE_MINGGU_28_OKT.md`](UPDATE_MINGGU_28_OKT.md), [`RISET_KURIKULUM_BOBOT_KELAS.md`](RISET_KURIKULUM_BOBOT_KELAS.md)
- Laporan DOCX mentor:
  - [`reports/Update_Topik1_Segmentation_ET_T1c_Hilang.docx`](reports/Update_Topik1_Segmentation_ET_T1c_Hilang.docx)
  - [`reports/Update_Topik1_Week4_Week5.docx`](reports/Update_Topik1_Week4_Week5.docx)
  - [`reports/Update_Topik1_Week4_Week5_Revisi.docx`](reports/Update_Topik1_Week4_Week5_Revisi.docx)
- Hasil JSON mentah (30+ run): [`web/curriculum/`](../../web/curriculum/)

---

## Plan Next Week

Lanjut ke **[Week 6 — Schedule-Free AdamW & Cross-Architecture Generalization](../week06_schedule_free_cross_arch/README.md)**:
1. Tahan penurunan NCR di M3AE tanpa mengorbankan kenaikan ET.
2. Terapkan metode akhir ke 2 arsitektur berbeda (**U-Net 3D** dan **RFNet 3D**) dan bandingkan terhadap **kontrol + kalibrasi** untuk membuktikan gain bukan sekadar pergeseran threshold.
