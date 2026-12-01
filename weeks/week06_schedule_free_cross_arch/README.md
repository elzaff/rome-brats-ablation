# Week 6 — Schedule-Free AdamW, NCR Preservation & Cross-Architecture Validation

**Periode:** 31 Oktober – 6 November 2026  
**Fokus:** Menahan penurunan NCR dengan mengganti optimizer ke Schedule-Free AdamW (NeurIPS 2024), lalu menguji generalisasi metode akhir pada 3 arsitektur (M3AE, U-Net 3D, RFNet 3D).

---

## Ringkasan & Tujuan

- Mengganti AdamW + OneCycle + EMA dengan **Schedule-Free AdamW** (Defazio et al., NeurIPS 2024) untuk memulihkan NCR pada M3AE.
- Membandingkan metode akhir **tanpa kalibrasi** vs **kontrol + kalibrasi ambang ET** pada 3 arsitektur berbeda (M3AE, U-Net 3D, RFNet 3D) di seed 0 (8.000 iterasi).
- Menguji precision & recall ET per pasien untuk membuktikan perbaikan bukan hanya threshold shift.
- Menambahkan proteksi bobot NCR (`_n`: `rfnet3d:x_w2_kd_ds_ema_sf_n`) pada RFNet.

---

## Hasil Utama (Seed 0, 61 Pasien Uji, S2 ET Dice %)

Sumber terverifikasi: [`reports/Update_Topik1_Week6.docx`](reports/Update_Topik1_Week6.docx) dan [`web/mentor/`](../../web/mentor/).

| Model | Kontrol | Kontrol + Cal | Metode Akhir (tanpa Cal) | Menang / Kalah | Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M3AE** | 35.5 | 38.3 | **40.7** | 37 / 19 | `0.002` |
| **U-Net 3D** | 32.7 | 34.3 | **38.4** | 44 / 11 | `< 0.001` |
| **RFNet 3D** | 33.4 | 35.1 | **41.2** | 48 / 9 | `< 0.001` |

Temuan kunci tambahan di Seed 0:
- **NCR M3AE pulih** dari `24.8%` → **`27.6%`** dengan Schedule-Free AdamW (kontrol SF naik `35.5 → 37.2%`, metode akhir tetap unggul jelas).
- **Recall ET naik +10 sampai +19 poin** sementara precision hampir tetap pada M3AE dan U-Net 3D.
- **RFNet + metode akhir + weight NCR (`rfnet3d__x_w2_kd_ds_ema_sf_n`)** mencapai S2 ET **`41.7%`** sekaligus mempertahankan S2 NCR **`27.1%`** (model tunggal terbaik seed 0).

---

## Notes & Temuan

- **Generalisasi lintas arsitektur terkonfirmasi:** Metode akhir mengalahkan kontrol yang sudah dikalibrasi di ketiga arsitektur (`p ≤ 0.002`).
- **Keterbatasan seed tunggal:** Semua run Week 6 masih menggunakan seed 0, dan Schedule-Free AdamW ikut mengangkat kontrol — perlu uji multi-seed adil (`Kontrol + SF` vs `Metode Akhir + SF`).

---

## Artefak & Kode

- Laporan mentor DOCX: [`reports/Update_Topik1_Week6.docx`](reports/Update_Topik1_Week6.docx)
- Skrip 3D: [`src/pipeline3d.py`](../../src/pipeline3d.py)
- Hasil JSON: [`web/mentor/`](../../web/mentor/)

---

## Plan Next Week

Lanjut ke **[Week 7 — 3-Seed Validation across 3 Architectures](../week07_3seed_validation/README.md)**:
1. Jalankan 18 run penuh (**3 arsitektur × 2 kondisi [Kontrol+SF vs Akhir+SF] × 3 seed**) pada split identik.
2. Evaluasi rata-rata ± simpangan baku lintas seed untuk memastikan kenaikan stabil, bukan kebetulan seed 0.
