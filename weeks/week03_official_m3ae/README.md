# Week 3 — Official M3AE Reproduction & Diagnosis

**Periode:** 12–13 Oktober 2026  
**Fokus:** Reproduksi kode resmi M3AE (Liu et al., AAAI 2023) di Modal A100 dan analisis akar penyebab gap terhadap versi ringkas.

---

## Ringkasan & Tujuan

- Mem-vendor kode resmi M3AE (`third_party/m3ae/`, hanya 4 perubahan berlabel `# KP:`) dan menjalankan jadwal 30 epoch pretrain + 30 epoch fine-tune (3,4 jam, $11,38) di A100 melalui `src/m3ae_modal.py`.
- Menguji apakah kode resmi dengan *model inversion* (`limage`) mengungguli implementasi ringkas DynUNet di `src/pipeline3d.py` pada anggaran terbatas.
- Membandingkan estimasi biaya dan gain metode terbaru (UniME CVPR 2026, D3Seg Mei 2026).

---

## Hasil Utama (61 Pasien Uji, Dice %)

Sumber terverifikasi: [`web/m3ae_official__hemat30.json`](../../web/m3ae_official__hemat30.json) dan [`UPDATE_MINGGU_12_OKT.md`](UPDATE_MINGGU_12_OKT.md).

| Model | 4-Seq ET | 4-Seq TC | 4-Seq WT | S2 ET | S2 TC | S2 WT | 7-noT1c ET |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net 3D (`baseline`, no drop) | 71.0 | 73.7 | 80.1 | 6.3 | 18.2 | 69.1 | — |
| M3AE Ringkas (`pipeline3d.py`) | **71.9** | **72.9** | **79.0** | 35.9 | 44.3 | **73.2** | **27.8** |
| RFNet Ringkas (`pipeline3d.py`) | 69.2 | 71.8 | 77.6 | **36.6** | **44.9** | 70.9 | — |
| M3AE Resmi (`30 + 30 epoch`) | 67.2 | 68.0 | 77.4 | 15.6 | 30.8 | 68.3 | 13.3 |

---

## Notes & Temuan

- **Dugaan awal terbantahkan lewat inspeksi checkpoint:** `limage` pada M3AE resmi tidak berisi noise liar — nilainya hampir konstan di sekitar 0 (`std = 0.0065`), setara dengan zero-filling.
- **Penyebab utama kekalahan kode resmi pada budget rendah:**
  1. Jadwal paper asli `600 + 300 epoch` (~44 jam, ~$150); pemotongan ke `30 + 30 epoch` membuat model hanya melihat ~8.100 patch acak vs ~16.000 patch (50% tumor-centered) di `pipeline3d.py`.
  2. Normalisasi min-max di kode resmi menyempitkan kontras jaringan otak (mean 0.13, std 0.06) dibanding z-score.
  3. Jaringan kode resmi lebih kecil (4 level, 16–128 ch) dibanding DynUNet 5 level (32–320 ch).
- **Keputusan strategis:** Fokus membangun inovasi yang langsung menyasar **ET saat T1c hilang** di atas `pipeline3d.py` ($1–3/run) ketimbang menghabiskan $150 mereproduksi jadwal panjang.

---

## Artefak & Kode

- Laporan lengkap minggu ini: [`UPDATE_MINGGU_12_OKT.md`](UPDATE_MINGGU_12_OKT.md)
- Runner Modal M3AE resmi: [`src/m3ae_modal.py`](../../src/m3ae_modal.py)
- Kode resmi ber-patch: [`third_party/m3ae/`](../../third_party/m3ae/)
- Hasil JSON: [`web/m3ae_official__hemat30.json`](../../web/m3ae_official__hemat30.json), [`web/m3ae_official__smoke.json`](../../web/m3ae_official__smoke.json)

---

## Plan Next Week

Lanjut ke **[Week 4 — Scenario Curriculum & UAF-AIMM Audit](../week04_curriculum_uafaimm/README.md)**:
1. Uji saran mentor: **curriculum urutan skenario** (4-seq → subset ber-T1c → S2 tanpa T1c → semua 15 subset).
2. Evaluasi dan audit klaim paper UAF-AIMM serta kumpulkan literatur venue kuat (MICCAI/MIDL/AAAI/CVPR) untuk ET tanpa T1c.
