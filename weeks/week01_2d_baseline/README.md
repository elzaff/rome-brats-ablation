# Week 1 — 2D Missing-Modality Segmentation Baselines

**Periode:** Akhir September 2026  
**Fokus:** Eksplorasi problem Topik 1 (Missing Modality Robustness pada BraTS 2023) menggunakan slice 2D sebelum migrasi ke volumetrik 3D.

---

## Ringkasan & Tujuan

- Membangun pipeline evaluasi standar 15 kombinasi sekuens MRI (`t1n`, `t1c`, `t2w`, `t2f`) pada 387 pasien BraTS 2023 campuran **GLI (glioma), MEN (meningioma), dan MET (metastasis)** (`270 train / 56 val / 61 test`).
- Menguji seberapa parah performa jatuh ketika sekuens kontras **T1c hilang (Skenario 2: `t1n+t2w+t2f`)** pada model standar (`baseline`) vs model dengan modality dropout (`adaptive`, `kd`, `v2`, `v2p50`).
- Membangun dashboard interaktif 2D (`web/index.html`) + visualisasi prediksi per pasien (`web/vis/`).

---

## Hasil Utama (2D, 61 Pasien Uji, Dice %)

Sumber terverifikasi: [`web/results.json`](../../web/results.json) (19 run).

| Model | Mode | 4-Seq ET | 4-Seq TC | 4-Seq WT | S2 ET (no T1c) | S2 TC | S2 WT | S2 NCR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unet_r34` | `baseline` | 78.8 | 84.2 | 86.8 | 10.6 | 31.9 | 73.9 | 29.1 |
| `unet_r34` | `adaptive` | 78.4 | 84.4 | 86.1 | 48.1 | 60.9 | 81.3 | 33.9 |
| `unet_r34` | `kd` | 76.2 | 82.5 | 85.1 | 48.6 | 60.8 | 79.9 | 32.3 |
| `segformer_b2` | `baseline` | 78.5 | 84.0 | 87.9 | 10.8 | 22.6 | 77.5 | 17.4 |
| `segformer_b2` | `adaptive` | 77.6 | 84.1 | 86.9 | 50.2 | 61.4 | 80.6 | 31.8 |
| `segformer_b2` | `v2` | 77.7 | 84.7 | 88.1 | **51.3** | **63.2** | 82.1 | 18.5 |
| `swinunetr_v2` | `baseline` | 79.1 | 82.0 | 86.4 | 3.8 | 17.7 | 76.3 | 16.0 |
| `swinunetr_v2` | `adaptive` | 78.9 | 82.5 | 86.6 | 45.5 | 56.9 | 81.4 | 27.0 |
| `hemis2d` | `adaptive` | 76.9 | 81.9 | 86.0 | 44.1 | 54.4 | 79.9 | 25.3 |
| `mmformer2d` | `adaptive` | 76.9 | 82.3 | 86.3 | 46.6 | 56.6 | 79.0 | 27.1 |
| `unet_convnext` | `v2` | 79.6 | 85.1 | 88.7 | 51.2 | 61.6 | 82.0 | 18.9 |
| `ensemble` | `v2` | 79.0 | 84.8 | 88.2 | 50.7 | 61.0 | **82.3** | 17.2 |

---

## Notes & Temuan

- **Baseline runtuh total tanpa T1c:** S2 ET anjlok dari ~79% ke **3.8–10.8%** ketika model dilatih tanpa modality dropout.
- **Modality dropout (`adaptive`) menaikkan S2 ET +37–42 poin** (hingga 50.2% pada `segformer_b2`) dengan penurunan minimal (<1 poin) pada input 4-sekuens lengkap.
- **Keterbatasan 2D:** Slice 2D diambil di sekitar tumor terbesar sehingga angka terlihat lebih tinggi dibanding evaluasi volume 3D penuh (`NIfTI`), dan tidak menangkap konteks anatomi 3D antar-irisan.

---

## Artefak & Kode

- Pipeline 2D: [`src/pipeline.py`](../../src/pipeline.py)
- Hasil JSON: [`web/results.json`](../../web/results.json)
- Web Viewer 2D: [`web/index.html`](../../web/index.html)
- Deskripsi Topik KP: [`docs/Topik_KP_Brain_Imaging.md`](../../docs/Topik_KP_Brain_Imaging.md)

---

## Plan Next Week

Lanjut ke **[Week 2 — 3D Missing-Modality Baselines](../week02_3d_baselines/README.md)**:
1. Unduh dan preprocess volume penuh 3D BraTS 2023 (NIfTI) dengan split pasien yang identik (`387 pasien`).
2. Bangun benchmark 3D terstandar (`src/pipeline3d.py`) untuk 6 arsitektur missing-modality: U-Net 3D, HeMIS 3D, RFNet 3D, mmFormer 3D, ShaSpec 3D, dan M3AE ringkas.
