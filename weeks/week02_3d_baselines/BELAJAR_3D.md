# Belajar dari eksperimen 3D: segmentasi tumor otak saat sekuens MRI hilang

Catatan ini merangkum semua yang sudah kita kerjakan untuk versi 3D Topik 1, ditulis supaya bisa dibaca dari nol. Setiap istilah teknis dijelaskan saat pertama muncul, dan ada kamus singkat di bagian akhir.

Semua angka di sini diambil dari hasil eksperimen (`web/results3d.json`), tagihan Modal, atau Tabel 1 paper IM-Fuse. Angka yang berupa perkiraan selalu ditandai "sekitar".

Versi interaktifnya ada di `web/index3d.html`. Jalankan `python -m http.server 8765 -d web`, lalu buka `http://localhost:8765/index3d.html`.

## Daftar isi

1. [Gambaran besar](#1-gambaran-besar)
2. [Konsep dasar](#2-konsep-dasar)
3. [Masalah yang diuji](#3-masalah-yang-diuji)
4. [Langkah yang sudah dikerjakan](#4-langkah-yang-sudah-dikerjakan)
5. [Hasil](#5-hasil)
6. [Sekuens mana yang paling berpengaruh](#6-sekuens-mana-yang-paling-berpengaruh)
7. [Perbandingan antar model](#7-perbandingan-antar-model)
8. [Perbandingan dengan paper](#8-perbandingan-dengan-paper)
9. [Biaya](#9-biaya)
10. [Keterbatasan dan langkah berikutnya](#10-keterbatasan-dan-langkah-berikutnya)
11. [Perintah yang dipakai](#11-perintah-yang-dipakai)
12. [Kamus istilah](#12-kamus-istilah)
13. [Rujukan](#13-rujukan)

---

## 1. Gambaran besar

Dokter biasanya melihat empat jenis gambar MRI sekaligus untuk menentukan batas tumor otak. Di rumah sakit, salah satu gambar itu sering tidak ada. Pertanyaan Topik 1: kalau satu atau beberapa gambar hilang, seberapa jauh hasil segmentasi model turun, dan bisakah model dilatih supaya tetap kuat?

Versi 2D (satu irisan per pasien) sudah ada di `pipeline.py`. Kita mengulang pertanyaan yang sama dengan volume 3D utuh, lalu membandingkan hasilnya dengan paper.

```mermaid
flowchart LR
    A[Kaggle: BraTS 2023<br/>file .nii mentah] -->|diunduh langsung di server| B[(Volume Modal<br/>brats3d, 38,3 GB)]
    B --> C[Pilih 387 pasien<br/>270 latih, 56 validasi, 61 uji]
    C --> D[Praproses<br/>crop otak, normalisasi]
    D --> E[Latih 8 model<br/>GPU A100]
    E --> F[Uji di 15 kombinasi sekuens]
    F --> G[results3d.json]
    G --> H[Halaman web dan catatan ini]
```

---

## 2. Konsep dasar

### 2.1 MRI dan empat sekuensnya

MRI memotret jaringan lunak tubuh dengan medan magnet. Dengan mengubah pengaturan mesin, kita mendapat gambar yang menonjolkan hal berbeda. Setiap pengaturan disebut **sekuens** (di kode dan paper sering disebut **modalitas**). Dataset BraTS menyediakan empat:

| Kode | Nama | Yang terlihat jelas |
|---|---|---|
| T1n | T1 tanpa kontras | Anatomi otak. Batas tumor sering samar. |
| T1c | T1 setelah zat kontras disuntikkan | Bagian tumor yang aktif menyala terang, inti yang mati tampak gelap di tengahnya. |
| T2w | T2 | Cairan dan pembengkakan tampak terang. |
| T2f | T2-FLAIR | Mirip T2, tapi cairan otak normal dibuat gelap, jadi pembengkakan di sekitar tumor paling menonjol. |

![Empat sekuens dan label ahli](docs/img/01_empat_sekuens.png)

*Satu irisan aksial dari pasien glioma `BraTS-GLI-00542-000` di data uji. Gambar paling kanan adalah label buatan ahli yang ditumpuk di atas T1n.*

### 2.2 Dari 2D ke 3D

Gambar MRI otak sebenarnya berupa tumpukan irisan. Satu titik kecil di dalam volume itu disebut **voxel** (piksel versi 3D). Volume BraTS berukuran 240 × 240 × 155 voxel.

- Model 2D melihat satu irisan dan menebak label untuk setiap pikselnya.
- Model 3D melihat potongan kubus dan menebak label untuk setiap voxelnya. Model 3D bisa memakai informasi dari irisan di atas dan di bawah, tapi butuh memori GPU jauh lebih besar.

### 2.3 Apa itu segmentasi, dan label apa saja

**Segmentasi** artinya memberi label pada setiap voxel. Di BraTS setiap voxel diberi salah satu dari empat nilai:

| Nilai | Label | Arti |
|---|---|---|
| 0 | Latar | Bukan tumor |
| 1 | NCR (necrotic core) | Inti tumor yang jaringannya sudah mati |
| 2 | ED (edema) | Pembengkakan di sekitar tumor |
| 3 | ET (enhancing tumor) | Bagian tumor aktif yang menyerap zat kontras |

Evaluasi BraTS juga memakai dua gabungan:

- **TC (tumor core)** = NCR + ET, yaitu inti tumor tanpa bengkaknya.
- **WT (whole tumor)** = NCR + ED + ET, yaitu seluruh area yang tidak normal.

```mermaid
flowchart TB
    subgraph WT["WT: seluruh tumor"]
        ED["ED: bengkak"]
        subgraph TC["TC: inti tumor"]
            ET["ET: bagian aktif"]
            NCR["NCR: inti mati"]
        end
    end
```

### 2.4 Cara mengukur: Dice

**Dice** mengukur seberapa besar tebakan model (P) bertumpuk dengan label ahli (G):

```
Dice = 2 × |P ∩ G| / (|P| + |G|)
```

Contoh kecil: label ahli menandai 100 voxel sebagai tumor, model menandai 80 voxel, dan 70 di antaranya benar. Dice = 2 × 70 / (100 + 80) = 0,78. Nilai 1 berarti sama persis, 0 berarti tidak ada yang bertemu.

### 2.5 Relative drop

Topik 1 meminta ukuran berapa persen Dice turun saat sekuens hilang:

```
Relative drop = (Dice_lengkap − Dice_hilang) / Dice_lengkap × 100%
```

Contoh nyata dari hasil kita: U-Net baseline mendapat Dice WT 0,80 dengan empat sekuens dan 0,41 saat T2f hilang. Drop-nya (0,80 − 0,41) / 0,80, sekitar 49%.

---

## 3. Masalah yang diuji

Sekuens bisa hilang karena beberapa alasan. Protokol pemindaian singkat sering melewatkan FLAIR. Zat kontras tidak bisa diberikan ke semua pasien, misalnya yang alergi atau punya gangguan ginjal, sehingga T1c tidak ada. Sekuens juga bisa rusak karena pasien bergerak.

Dokumen Topik 1 menetapkan lima skenario:

| Skenario | Yang tersedia | Yang hilang |
|---|---|---|
| Acuan | T1n, T1c, T2w, T2f | tidak ada |
| S1 | T1n, T1c, T2w | T2f |
| S2 | T1n, T2w, T2f | T1c |
| S3 | T1n, T1c | T2w, T2f |
| S4 | T1n, T2f | T1c, T2w |
| S5 | T1n | T1c, T2w, T2f |

Selain lima skenario ini, kita menguji semua 15 kombinasi yang mungkin (setiap himpunan tidak kosong dari empat sekuens). Paper di bidang ini memakai 15 kombinasi yang sama, jadi hasil kita bisa dibandingkan dengan mereka.

---

## 4. Langkah yang sudah dikerjakan

### 4.1 Mengunduh data langsung ke Modal

**Modal** adalah layanan cloud untuk menjalankan kode Python di server dengan GPU. **Volume** di Modal adalah tempat penyimpanan file yang bisa dipakai berulang kali oleh banyak job.

File BraTS asli berformat `.nii` tanpa kompresi, dan totalnya lebih dari 300 GB. Terlalu besar untuk diunduh ke laptop lalu diunggah lagi. Jadi skrip `download_brats3d.py` berjalan di server Modal. Skrip itu mengunduh zip dari mirror Kaggle, lalu mengompres setiap file menjadi `.nii.gz` langsung ke volume `brats3d` (workspace `endercreeper7590`). Isi volume MRI sebagian besar nol (latar hitam), jadi ukurannya turun drastis setelah dikompres.

| Jenis tumor | Pasien | Ukuran di volume | Catatan |
|---|---|---|---|
| GLI (glioma) | 1.251 | 14,0 GB | Lengkap |
| MEN (meningioma) | 1.000 | 20,7 GB | Awalnya baru 500. Dataset `meningits-part1` ditambahkan supaya lengkap. |
| MET (metastasis) | 196 | 3,6 GB | 31 pasien tidak punya file label di mirror Kaggle |
| Total | 2.447 | 38,3 GB | |

Pelajaran dari langkah ini: dua dataset MEN di Kaggle ternyata isinya tumpang tindih. Skrip melewati file yang sudah ada, jadi menjalankannya ulang aman dan tidak menggandakan data.

### 4.2 Memilih pasien

Kita tidak memakai 2.447 pasien. Kita memakai 387 pasien yang sama dengan studi 2D (`brain_segmentation/dataset.csv`), supaya hasil 2D dan 3D bisa dibandingkan langsung.

- 270 pasien untuk latih
- 56 pasien untuk validasi
- 61 pasien untuk uji: 18 glioma, 17 meningioma, 26 metastasis

### 4.3 Praproses

Sebelum dilatih, setiap volume diubah dua kali:

1. **Crop ke otak.** Bagian hitam di luar kepala dibuang supaya model tidak membuang waktu di area kosong.
2. **Normalisasi z-score per sekuens.** Kecerahan MRI berbeda antar mesin. Nilai voxel otak digeser dan diskalakan sehingga rata-ratanya 0 dan sebarannya 1. Analoginya seperti mengubah nilai ujian dari kelas berbeda menjadi "berapa jauh dari rata-rata kelas" supaya bisa dibandingkan.

Hasilnya disimpan sebagai file `.npz` di volume `brats3d-ablation`, supaya langkah ini cukup dikerjakan sekali.

### 4.4 Model yang dipakai

Model dasarnya **U-Net 3D**. U-Net punya dua bagian. Bagian pertama (encoder) mengecilkan volume langkah demi langkah sambil mengumpulkan informasi "ini apa". Bagian kedua (decoder) membesarkannya lagi untuk menentukan "di mana persisnya". Jalur pintas (skip connection) menghubungkan keduanya supaya detail tepi tidak hilang. Kita memakai `DynUNet` dari library MONAI dengan pengaturan mirip nnU-Net.

Volume utuh terlalu besar untuk memori GPU, jadi model dilatih dengan **potongan kubus 96 × 96 × 96 voxel**. Separuh potongan diambil berpusat di tumor supaya model cukup sering melihat contoh tumor. Saat uji, model menyapu seluruh volume dengan potongan yang sama lalu menggabungkan hasilnya (sliding window).

### 4.5 Tiga cara melatih (inti Topik 1)

```mermaid
flowchart LR
    subgraph B["Baseline"]
        b1["Selalu 4 sekuens"]
    end
    subgraph A["Adaptive (modality dropout)"]
        a1["30% contoh: 4 sekuens"]
        a2["70% contoh: kombinasi acak,<br/>sisanya diisi nol"]
    end
    subgraph K["Knowledge distillation"]
        g["Guru: baseline,<br/>melihat 4 sekuens"] -->|peta probabilitas| m["Murid: melihat<br/>input yang dibuang acak"]
    end
```

- **Baseline** selalu dilatih dengan empat sekuens lengkap. Saat diuji, sekuens yang hilang diisi nol. Ini menggambarkan model biasa yang tidak pernah disiapkan untuk kondisi tidak lengkap.
- **Adaptive** memakai *modality dropout*. Di setiap langkah latihan, 30% contoh memakai empat sekuens, sisanya memakai salah satu dari 15 kombinasi secara acak. Model jadi terbiasa dengan input yang bolong.
- **Knowledge distillation (KD)** memakai model baseline sebagai guru. Guru melihat empat sekuens, murid melihat input yang dibuang acak, lalu murid belajar meniru peta probabilitas guru.

### 4.6 Lima model dari paper

Selain U-Net, kita membuat versi ringkas dari ide inti lima paper. Semuanya dilatih dengan cara adaptive dan memakai data, augmentasi, loss, dan evaluasi yang sama, jadi perbedaannya hanya di arsitektur.

| Model kita | Paper asal | Ide intinya |
|---|---|---|
| HeMIS 3D | HeMIS, MICCAI 2016 | Satu encoder per sekuens. Fiturnya digabung dengan rata-rata dan variansi, jadi jumlah input boleh berapa saja. |
| RFNet 3D | RFNet, ICCV 2021 | Bobot setiap sekuens dihitung terpisah untuk setiap region tumor. |
| mmFormer 3D | mmFormer, MICCAI 2022 | Transformer di bagian terdalam jaringan menggabungkan sekuens, dan sekuens yang hilang ditutup. |
| ShaSpec 3D | ShaSpec, CVPR 2023 | Fitur yang dimiliki semua sekuens dipisah dari fitur khas tiap sekuens. Slot yang hilang diisi fitur bersama. |
| M3AE 3D | M3AE, AAAI 2023 | Tahap 1: belajar merekonstruksi sekuens dan potongan yang ditutup acak. Tahap 2: tebakan dari input tidak lengkap disamakan dengan tebakan dari input lengkap. |

Ini **adaptasi**, bukan kode resmi. Beberapa bagian sengaja dibuang supaya muat dalam satu kerangka, misalnya decoder tambahan di RFNet dan mmFormer. Di laporan, tulis "diadaptasi dari", bukan "implementasi".

### 4.7 Smoke test sebelum run penuh

Sebelum memakai GPU berjam-jam, kita menjalankan **smoke test**: semua model dilatih 30 iterasi dan diuji di 2 pasien saja. Tujuannya mencari error dan mengukur kecepatan. Smoke test menemukan dua bug:

1. **Pembagian dengan nol.** Setelah 30 iterasi, Dice lengkap untuk satu region bisa 0, lalu rumus relative drop membagi dengan 0. Perbaikannya: kalau Dice lengkap 0, drop diisi kosong (NaN).
2. **Job macet.** Saat semua data sudah di-cache, daftar pekerjaan praproses kosong, dan pemanggilan `prep.map([])` di Modal tidak pernah selesai. Perbaikannya: langkah itu dilewati kalau daftarnya kosong.

Smoke test juga menunjukkan U-Net hanya butuh sekitar 0,07 detik per iterasi, jauh lebih cepat dari perkiraan awal. Perkiraan biaya run penuh turun dari $15 sampai $20 menjadi sekitar $8 sampai $9.

### 4.8 Run penuh

Delapan model dilatih masing-masing 8.000 iterasi dengan batch 2 (dua potongan per langkah) di GPU A100-40GB. Setiap pasien latih jadi dilihat sekitar 59 kali (8.000 × 2 ÷ 270), atau sekitar 59 **epoch**.

| Model | Detik per iterasi | Lama latih (jam) |
|---|---|---|
| U-Net baseline | 0,068 | 0,15 |
| U-Net adaptive | 0,068 | 0,15 |
| U-Net KD | 0,096 | 0,21 |
| HeMIS 3D | 0,117 | 0,26 |
| RFNet 3D | 0,161 | 0,36 |
| mmFormer 3D | 0,109 | 0,24 |
| ShaSpec 3D | 0,217 | 0,48 |
| M3AE 3D | 0,094 | 0,25 |

Run dijalankan dengan `--detach`, artinya job tetap berjalan di server walaupun program di laptop berhenti. Ini terbukti berguna: di tengah run, memori laptop penuh dan proses lokal dihentikan, tapi semua model di Modal tetap selesai.

### 4.9 Evaluasi

Setiap model diuji di 61 pasien uji, di setiap 15 kombinasi sekuens. Untuk setiap kombinasi dihitung Dice NCR, ED, ET, TC, dan WT, untuk semua pasien dan per jenis tumor, lalu relative drop terhadap kondisi lengkap. Jadi satu model menghasilkan 15 × 5 = 75 nilai Dice untuk setiap kelompok pasien.

---

## 5. Hasil

### 5.1 Baseline runtuh, adaptive bertahan

![Baseline vs adaptive](docs/img/03_baseline_vs_adaptive.png)

*Arsitektur sama (U-Net 3D), cara latih berbeda. Cincin abu-abu = baseline, titik violet = adaptive.*

| Skenario | Baseline WT | Adaptive WT | Baseline ET | Adaptive ET |
|---|---|---|---|---|
| Acuan | 0,80 | 0,79 | 0,71 | 0,70 |
| S1: tanpa T2f | 0,41 | 0,74 | 0,56 | 0,68 |
| S2: tanpa T1c | 0,69 | 0,72 | 0,06 | 0,33 |
| S3: T1n + T1c | 0,35 | 0,60 | 0,55 | 0,65 |
| S4: T1n + T2f | 0,53 | 0,70 | 0,01 | 0,31 |
| S5: hanya T1n | 0,04 | 0,44 | 0,00 | 0,15 |

Yang bisa dibaca dari tabel ini:

- Dengan empat sekuens, kedua model hampir sama. Modality dropout hampir tidak mengorbankan hasil di kondisi ideal.
- Begitu ada sekuens yang hilang, baseline jatuh jauh. Dengan T1n saja, baseline praktis tidak menemukan tumor (WT 0,04).
- Adaptive tetap bekerja di semua skenario. Ini temuan paling kuat dari seluruh eksperimen.
- ET tetap sulit tanpa T1c, bahkan untuk adaptive (0,33 di S2). Informasi dari zat kontras tidak bisa digantikan sekuens lain.

### 5.2 Contoh pada satu pasien

![Contoh prediksi](docs/img/02_contoh_prediksi.png)

*Pasien glioma yang sama dengan gambar di bagian 2, latar T1n. Baris atas: empat sekuens lengkap. Baris tengah: T1c dihapus. Baris bawah: hanya T1n. Dice di judul dihitung untuk seluruh volume pasien ini, bukan hanya irisan yang tampak.*

Ketiga pasien contoh dipilih karena Dice WT-nya ada di tengah (median) untuk U-Net adaptive, bukan pasien dengan hasil terbaik. Dice WT per pasien:

| Pasien | Baseline lengkap | Baseline tanpa T1c | Baseline hanya T1n | M3AE lengkap | M3AE tanpa T1c | M3AE hanya T1n |
|---|---|---|---|---|---|---|
| GLI-00542 | 0,93 | 0,40 | 0,00 | 0,93 | 0,73 | 0,63 |
| MEN-00231 | 0,97 | 0,82 | 0,16 | 0,94 | 0,86 | 0,84 |
| MET-00230 | 0,87 | 0,84 | 0,04 | 0,84 | 0,83 | 0,73 |

Versi interaktif di halaman web (bagian 04) memperlihatkan ketiga pasien di keenam skenario.

---

## 6. Sekuens mana yang paling berpengaruh

Pertanyaan ini bisa dijawab dari dua sudut. Keduanya dirata-rata di 7 model adaptive. Baseline tidak ikut karena tidak pernah dilatih untuk input tidak lengkap, jadi angkanya akan berlebihan.

### Sudut 1: seberapa jatuh Dice kalau satu sekuens dihapus dari set lengkap

![Drop-one](docs/img/04_modalitas_penting.png)

### Sudut 2: seberapa bagus kalau hanya satu sekuens yang ada

| Region | T1n saja | T1c saja | T2w saja | T2f saja |
|---|---|---|---|---|
| WT | 0,44 | 0,55 | 0,60 | **0,65** |
| TC | 0,21 | **0,60** | 0,34 | 0,32 |
| ET | 0,13 | **0,59** | 0,26 | 0,26 |
| NCR | 0,17 | **0,44** | 0,21 | 0,13 |
| ED | 0,35 | 0,46 | 0,55 | **0,64** |

### Kesimpulan

- **T1c adalah sekuens paling penting untuk inti tumor (TC, ET, NCR).** Tanpa T1c, Dice ET turun 50,7% dan NCR 46,3%. Dengan T1c saja, ET masih 0,59. Ini cocok dengan teori: bagian aktif tumor hanya terlihat setelah zat kontras masuk.
- **Untuk seluruh tumor (WT) dan edema (ED), T1c dan T2f bersaing.** Kalau hanya satu sekuens yang ada, T2f yang terbaik (WT 0,65, ED 0,64). Kalau satu sekuens dihapus dari set lengkap, kehilangan T1c sedikit lebih merugikan (WT 9,1% vs 7,1%, ED 11,4% vs 10,9%). Selisih untuk ED sangat tipis.
- **T1n hampir tidak menambah informasi.** Menghapusnya menurunkan Dice kurang dari 3% di semua region.
- **Pasien yang tidak bisa menerima zat kontras adalah kasus tersulit.** Tanpa T1c, model kita kehilangan sekitar separuh kemampuan menandai bagian aktif tumor.

---

## 7. Perbandingan antar model

Rata-rata Dice di 15 kombinasi, untuk semua 61 pasien uji:

| Model | WT | TC | ET |
|---|---|---|---|
| U-Net baseline | 0,44 | 0,32 | 0,29 |
| U-Net adaptive | 0,68 | 0,53 | 0,48 |
| U-Net KD | 0,68 | 0,51 | 0,47 |
| HeMIS 3D | 0,68 | 0,54 | 0,49 |
| RFNet 3D | 0,66 | 0,53 | 0,49 |
| mmFormer 3D | 0,67 | 0,53 | 0,48 |
| ShaSpec 3D | 0,68 | 0,53 | 0,49 |
| M3AE 3D | 0,69 | 0,53 | 0,48 |

Selisih antar model adaptive hanya 1 sampai 2 poin Dice. Dengan satu kali latihan (satu *seed*) dan 61 pasien uji, selisih sekecil ini bisa muncul hanya karena kebetulan. Jadi kita **belum bisa** mengklaim satu arsitektur lebih baik dari yang lain. Yang bisa diklaim:

1. Cara latih (adaptive vs baseline) jauh lebih menentukan daripada pilihan arsitektur.
2. M3AE paling tahan di skenario terberat (hanya T1n: WT 0,50, U-Net adaptive 0,44).
3. KD tidak memberi tambahan dibanding adaptive biasa di eksperimen ini.

---

## 8. Perbandingan dengan paper

Paper pembanding utamanya adalah **IM-Fuse** (MICCAI 2025). Penulisnya melatih ulang delapan metode di BraTS 2023 glioma dengan protokol 15 kombinasi. Paper itu hanya memakai glioma, jadi angka kita di sini juga hanya dari 18 pasien glioma di data uji.

![Kita vs paper](docs/img/05_vs_paper.png)

*Rata-rata Dice (dalam persen) di 15 kombinasi. Cincin = paper, titik violet = kita. HeMIS dibandingkan dengan U-HVED, turunan HeMIS yang ada di tabel paper.*

| Pasangan | Kita, 4 sekuens (ET / TC / WT) | Kita, rata-rata 15 (ET / TC / WT) | Paper, rata-rata 15 (ET / TC / WT) |
|---|---|---|---|
| HeMIS / U-HVED | 76,2 / 81,7 / 91,5 | 54,1 / 64,0 / 83,3 | 59,8 / 73,7 / 83,5 |
| mmFormer | 76,3 / 80,5 / 91,0 | 54,4 / 63,5 / 82,0 | 73,6 / 84,7 / 90,0 |
| ShaSpec | 79,1 / 82,9 / 92,2 | 56,5 / 65,1 / 83,0 | 69,2 / 82,8 / 88,8 |
| M3AE | 77,5 / 81,0 / 92,2 | 55,9 / 64,3 / 84,6 | 73,2 / 85,1 / 89,6 |

Yang terlihat:

- **Dengan empat sekuens, WT kita setara paper.** Kita 91 sampai 92, paper 91 sampai 93. TC dan ET kita masih beberapa poin di bawah.
- **Saat sekuens hilang, jaraknya melebar**, terutama untuk TC dan ET.
- **Pola sekuensnya sama untuk ET.** Di kedua sisi, T1c adalah sekuens tunggal terbaik untuk ET. Untuk WT, sekuens tunggal terbaik di data glioma kita adalah T2w, sedangkan di paper T2f. Perbedaan ini perlu dicek ulang dengan latihan lebih lama.

Kenapa angka kita lebih rendah:

| Aspek | Kita | Paper IM-Fuse |
|---|---|---|
| Data latih | 270 pasien campuran (glioma, meningioma, metastasis) | sekitar 875 pasien glioma (70% dari 1.250) |
| Lama latih | 8.000 iterasi, sekitar 59 epoch | sekitar 1.000 epoch |
| Ukuran potongan | 96³ | 128³ |
| Pemilihan model | checkpoint terakhir | checkpoint terbaik di validasi |
| Kode | adaptasi ringkas | kode resmi tiap metode |

Kesimpulan yang adil: setup kita yang jauh lebih hemat sudah menghasilkan pola yang sama dengan paper (T1c kunci untuk ET, adaptive jauh di atas baseline), tetapi belum menyamai angka absolutnya.

Catatan teknis: ikon kolom sekuens tunggal di Tabel 1 paper hilang saat PDF diekstrak. Urutan FLAIR, T1, T1c, T2 disimpulkan dari pola nilainya. Angka rata-rata 15 kombinasi dan angka 4 sekuens tidak terpengaruh.

---

## 9. Biaya

Dari `modal billing report` workspace `endercreeper7590`, per 6 Oktober 2026:

| Pekerjaan | Biaya (USD) |
|---|---|
| Unduh BraTS 3D (GLI, MEN, MET) | 0,16 |
| Unduh MEN part 1 | 0,03 |
| Smoke test 1 (termasuk membuat cache npz) | 1,25 |
| Smoke test 2 (macet, dihentikan) | 0,003 |
| Smoke test 3 | 0,06 |
| Run penuh 8 model | 8,42 |
| **Total proyek 3D** | **9,92** |

Job pembuat gambar contoh (`pipeline3d.py::examples`) dijalankan sesudah laporan tagihan itu dan belum tercatat di tabel ini.

---

## 10. Keterbatasan dan langkah berikutnya

Keterbatasan yang perlu disebut di laporan:

- Topik 1 meminta model **2D**. Eksperimen 3D ini adalah pengembangan dan perlu persetujuan pembimbing sebelum masuk laporan utama.
- Hanya satu seed. Selisih kecil antar arsitektur belum bisa dipercaya.
- Latihan singkat: sekitar 59 epoch dengan potongan 96³.
- Pasien uji per jenis tumor sedikit (18, 17, 26), jadi angka per jenis masih kasar.
- Model dari paper adalah adaptasi, bukan kode resmi.

Langkah berikutnya, dari yang paling murah:

1. Jalankan 2 sampai 3 seed tambahan untuk U-Net adaptive dan M3AE supaya tahu seberapa besar variasinya.
2. Pakai checkpoint terbaik di validasi. Data validasi 56 pasien belum dipakai.
3. Paket "Standar" (potongan 128³, 15.000 iterasi) diperkirakan sekitar $26 sampai $30, sedikit di atas sisa kredit gratis satu workspace.

---

## 11. Perintah yang dipakai

Semua perintah dijalankan dari folder proyek dengan profil Modal `endercreeper7590`.

Unduh dataset ke volume (sekali saja):

```bash
MODAL_PROFILE=endercreeper7590 modal run --detach download_brats3d.py
```

Smoke test, 30 iterasi dan 2 pasien uji:

```bash
MODAL_PROFILE=endercreeper7590 modal run pipeline3d.py --iters 30 --n-test 2
```

Run penuh:

```bash
MODAL_PROFILE=endercreeper7590 modal run --detach pipeline3d.py
```

Ambil hasil:

```bash
MODAL_PROFILE=endercreeper7590 modal volume get brats3d-ablation web/results3d.json web/ --force
```

Buat gambar contoh untuk halaman web, lalu unduh:

```bash
MODAL_PROFILE=endercreeper7590 modal run pipeline3d.py::examples --prefixes BraTS-GLI-00542-000,BraTS-MEN-00231-000,BraTS-MET-00230-000
```

```bash
MODAL_PROFILE=endercreeper7590 modal volume get brats3d-ablation web/examples3d.json web/ --force
```

Buka halaman web:

```bash
python -m http.server 8765 -d web
```

---

## 12. Kamus istilah

| Istilah | Arti singkat |
|---|---|
| Augmentasi | Mengubah data latih sedikit (membalik, mengubah kecerahan) supaya model tidak menghafal. |
| Batch | Sekumpulan contoh yang diproses dalam satu langkah latihan. Di sini 2 potongan. |
| Checkpoint | File berisi bobot model yang sudah dilatih (`/out/ckpt/*.pt` di volume). |
| Crop | Memotong bagian volume yang tidak dibutuhkan. |
| Dice | Ukuran tumpang tindih tebakan dan label ahli, dari 0 sampai 1. |
| Epoch | Satu kali model melihat seluruh data latih. |
| Label ahli (ground truth) | Segmentasi buatan dokter yang dianggap jawaban benar. |
| Iterasi | Satu langkah pembaruan bobot model. |
| Knowledge distillation | Model murid belajar meniru keluaran model guru. |
| Modality dropout | Membuang sekuens secara acak saat latihan supaya model terbiasa dengan input tidak lengkap. |
| Seed | Angka awal pengacakan. Seed berbeda menghasilkan latihan yang sedikit berbeda. |
| Sekuens / modalitas | Satu jenis gambar MRI (T1n, T1c, T2w, T2f). |
| Sliding window | Menyapu volume besar dengan potongan kecil lalu menggabungkan hasilnya. |
| Smoke test | Uji coba singkat untuk mencari error sebelum run besar. |
| Voxel | Titik terkecil dalam volume 3D, seperti piksel pada gambar 2D. |
| Z-score | Normalisasi: kurangi rata-rata, lalu bagi dengan simpangan baku. |

---

## 13. Rujukan

1. Pipoli dkk. *IM-Fuse: A Mamba-based Fusion Block for Brain Tumor Segmentation with Incomplete Modalities.* MICCAI 2025. https://papers.miccai.org/miccai-2025/0437-Paper0747.html
2. Havaei dkk. *HeMIS: Hetero-Modal Image Segmentation.* MICCAI 2016. https://arxiv.org/abs/1607.05194
3. Dorent dkk. *Hetero-Modal Variational Encoder-Decoder for Joint Modality Completion and Segmentation.* MICCAI 2019. https://arxiv.org/abs/1907.11150
4. Ding dkk. *RFNet: Region-aware Fusion Network for Incomplete Multi-modal Brain Tumor Segmentation.* ICCV 2021. https://openaccess.thecvf.com/content/ICCV2021/html/Ding_RFNet_Region-Aware_Fusion_Network_for_Incomplete_Multi-Modal_Brain_Tumor_Segmentation_ICCV_2021_paper.html
5. Zhang dkk. *mmFormer: Multimodal Medical Transformer for Incomplete Multimodal Learning of Brain Tumor Segmentation.* MICCAI 2022. https://arxiv.org/abs/2206.02425
6. Liu dkk. *M3AE: Multimodal Representation Learning for Brain Tumor Segmentation with Missing Modalities.* AAAI 2023. https://arxiv.org/abs/2303.05302
7. Wang dkk. *Multi-modal Learning with Missing Modality via Shared-Specific Feature Modelling.* CVPR 2023. https://arxiv.org/abs/2307.14126
8. Hinton dkk. *Distilling the Knowledge in a Neural Network.* 2015. https://arxiv.org/abs/1503.02531
