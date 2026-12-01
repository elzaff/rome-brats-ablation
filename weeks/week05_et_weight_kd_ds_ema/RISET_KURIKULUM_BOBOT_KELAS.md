# Riset: kurikulum pembobotan kelas untuk ET skenario 2

Tanggal: 28 Oktober 2026. Status: riset dan rencana, belum ada run baru.

## Posisi sekarang

- Target dari Mba Sabrina: Dice ET di skenario 2 (T1c hilang), satu model ringan, tanpa menambah epoch.
- Model utama: M3AE versi ringkas di `pipeline3d.py` (8.000 iterasi, potongan 96³, A100, sekitar $0,75 per run).
- Loss sekarang: `DiceCELoss(softmax)` atas 4 kelas (BG, NCR, ED, ET) dengan bobot sama, ditambah KL self-distillation (guru = model yang sama dengan input lengkap).

| Run (yaraxoaraal, seed 0) | S2 ET | rata-rata ET 7 subset tanpa T1c | rata-rata ET 8 subset dengan T1c |
|---|---|---|---|
| adaptive (kontrol) | 35,6 | 28,2 | 65,9 |
| curriculum (urutan modalitas) | 34,1 | 26,2 | 66,7 |
| curriculum_t1c (urutan + oversample tanpa T1c) | 35,5 | 29,0 | 64,3 |

Pelajaran dari dua run kurikulum kemarin: kurikulum yang mengatur **sampel mana yang dilihat** (urutan subset modalitas) mengurangi paparan ke kasus tanpa T1c, dan ET skenario 2 turun. Setelah paparannya dikembalikan, hasilnya sama dengan kontrol. Per pasien S2: 18 membaik, 26 memburuk, rata-rata selisih sekitar 0.

Ide baru ini berbeda: sampling tetap seragam seperti `adaptive` (paparan tanpa T1c tetap sekitar 33%), yang diubah hanya **bobot loss per kelas** sepanjang training. Jadi kelemahan dua run kemarin tidak terulang.

## Yang ditemukan di literatur

1. **Kurikulum bobot kelas sudah pernah dipakai di BraTS.** Paper BraTS 2018 "3D U-Net for Brain Tumour Segmentation" (BrainLes 2018, LNCS 11384) memakai weighted cross-entropy dengan bobot kelas yang meluruh tiap epoch menuju 1, jadi di akhir training semua kelas berbobot sama. Penulis menyebutnya curriculum class weighting. Ekstrak yang saya baca tidak memuat angka ablation khusus untuk ET, jadi besar efeknya belum diketahui. [Springer](https://link.springer.com/chapter/10.1007/978-3-030-11726-9_23)
2. **Jadwal bobot loss mengalahkan bobot tetap.** Boundary loss (Kervadec dkk., MIDL 2019 / MedIA 2021) menggabungkan loss region dan loss kontur. Dua jadwal (bobot dinaikkan bertahap, dan rebalancing) mengalahkan semua bobot konstan tanpa perlu grid search. Ini dukungan umum bahwa jadwal bobot lebih aman daripada memilih satu angka. [arXiv 1812.07032](https://arxiv.org/abs/1812.07032)
3. **Bobot statis untuk region kecil.** LATUP-Net memakai weighted Dice dengan bobot dari jumlah voxel: WT 1,64, TC 2,55, ET 3,40. Bisa dipakai sebagai titik awal besar bobot ET. [arXiv 2404.05911](https://arxiv.org/abs/2404.05911)
4. **Bobot adaptif berdasarkan Dice.** Focal Dice Loss (workshop MICCAI 2018) menurunkan bobot kelas yang sudah tersegmentasi baik dan fokus ke kelas dengan Dice rendah. [Springer](https://link.springer.com/chapter/10.1007/978-3-030-00889-5_14)
5. **Loss berbasis region (WT/TC/ET) dengan sigmoid.** nnU-Net BraTS 2020 (Isensee dkk.) mengganti softmax 3 kelas dengan sigmoid per region dan BCE per region. Di tabel ablation mereka (5-fold CV, 369 kasus), ET naik dari 80,18 ke 82,21 (+2,0) dengan WT dan TC hampir tetap. Di validasi, ET naik 76,64 ke 77,65. Ini bukan kurikulum, tapi perubahan loss yang paling jelas angkanya untuk ET. Di paper yang sama, batch Dice (Dice dihitung atas satu batch, bukan per sampel) tidak konsisten membantu. [arXiv 2011.00848](https://arxiv.org/abs/2011.00848)
6. **Belum ketemu paper** yang menggabungkan pembobotan kelas dengan kondisi modalitas hilang (bobot ET dinaikkan hanya saat T1c hilang). Paper missing-modality 2025-2026 yang saya temukan (AdaMM, MST-KDNet, DC-Seg, UAF-AIMM) bekerja lewat distilasi atau fitur, bukan bobot loss. Jadi varian E2 di bawah bisa jadi kontribusi kecil yang orisinal untuk laporan KP, dengan catatan hasilnya belum tentu positif. [AdaMM, arXiv 2509.15017](https://arxiv.org/abs/2509.15017)

## Riset lanjutan: paper dari venue kuat (28 Okt, sesi 2)

Plafon ET tanpa T1c di paper bereputasi. Angka diambil dari tabel paper masing-masing: BraTS 2018, glioma saja, subset {FLAIR, T1, T2}, training 300 sampai 1000 epoch.

| Metode | Venue | ET tanpa T1c | ET lengkap |
|---|---|---|---|
| U-HeMIS / U-HVED | MICCAI 2016 / 2019 | 31,1 / 32,3 | 70,2 / 69,0 |
| ACN (satu model per subset) | MICCAI 2021 | 42,1 | 77,1 |
| RFNet | ICCV 2021 | 46,0 | 71,4 |
| mmFormer | MICCAI 2022 | 47,7 | 77,6 |
| M3AE | AAAI 2023 | 44,8 | 75,5 |
| ShaSpec | CVPR 2023 | 46,6 | 78,1 |

Metode terbaik sekalipun hanya sampai sekitar 45 sampai 48, dan itu pun dengan training jauh lebih lama. Angka kita (35,6) berasal dari data campuran GLI/MEN/MET dengan 8.000 iterasi. Kenaikan +10 dari satu trik saja tidak realistis. Target yang masuk akal: +2 sampai +5 poin.

Bukti terkuat yang murah, dalam arti tidak menambah iterasi:

- **Distilasi level fitur, bukan logit.** HAD-Net (Vadacchino dkk., MIDL 2021, Tab. 1, BraTS 2019 tanpa T1ce, ET): student 34,3; KD logit 33,9 (tidak membantu); HAD-Net 39,8 (+5,5). M3AE sendiri memakai MSE fitur dalam dengan bobot 0,1 (`third_party/m3ae/run.sh`, `--weight_kl 0.1`). Di ablation M3AE (Tab. 3), rata-rata ET naik 58,2 → 59,7. Pipeline kita selama ini hanya memakai KD logit. [HAD-Net](https://arxiv.org/abs/2103.16617), [M3AE](https://arxiv.org/abs/2303.05302)
- **Loss berbasis region** (nnU-Net BraTS 2020): ET +2,0 di CV. [arXiv 2011.00848](https://arxiv.org/abs/2011.00848)
- **Sampling seimbang per kelas** (nnU-Net v2, Isensee dkk., Nature Methods 2021): pusat patch memilih kelas tumor secara seragam, baru kemudian voxel dari kelas itu. Sekarang pusat patch didominasi ED karena ED paling banyak voxelnya.
- **Logit adjustment** (Menon dkk., ICLR 2021): bukti aslinya dari klasifikasi. Untuk segmentasi ET belum terbukti, tapi biaya mengujinya hampir nol. [arXiv 2007.07314](https://arxiv.org/abs/2007.07314)
- GMD (AAAI 2024) dan HAD-Net versi penuh melaporkan lompatan besar, tapi butuh komputasi berlipat per iterasi atau jadwal panjang. Tidak cocok dengan batasan mentor.

Data dari hasil kita sendiri yang mendukung: di S2, 10 dari 61 pasien uji punya Dice ET < 0,1 (model praktis tidak memprediksi ET). Itu pola under-segmentation, jadi pembobotan dan kalibrasi ET punya ruang. Semua 61 pasien uji punya ET, jadi jebakan NaN di bawah tidak memengaruhi angka test.

### Yang dijalankan (mode `x_<flag>` di `pipeline3d.py`, profile yaraxoaraal)

| Run | cs | rg | w3 | fd | Tujuan ablation |
|---|---|---|---|---|---|
| `adaptive` (sudah ada) + `reeval` | | | | | kontrol + efek kalibrasi saja |
| `x_w3` | | | ✓ | | kurikulum bobot ET sadar T1c saja |
| `x_cs_rg` | ✓ | ✓ | | | sampling + loss region |
| `x_cs_rg_w3` | ✓ | ✓ | ✓ | | + kurikulum bobot |
| `x_cs_rg_w3_fd` | ✓ | ✓ | ✓ | ✓ | + distilasi fitur (metode lengkap) |

Semua run juga melaporkan `results_cal`: offset logit ET untuk input tanpa T1c, dipilih di S2 validasi, lalu diterapkan ke semua subset tanpa T1c di test.

### Hasil (28 Okt, 61 pasien uji, seed 0, 8.000 iterasi)

Dice dalam persen. "noT1c" = rata-rata 7 subset tanpa T1c, "T1c" = rata-rata 8 subset dengan T1c. Uji per pasien memakai Wilcoxon signed-rank pada ET S2, dibandingkan `adaptive`. Kolom b* hanya berarti untuk baris "+ kalibrasi"; baris tanpa kalibrasi tidak memakai offset.

| Run | b* | ET lengkap | S2 ET | S2 TC | S2 NCR | ET noT1c | ET T1c | per pasien S2 |
|---|---|---|---|---|---|---|---|---|
| adaptive (kontrol) | 0 | 70,7 | 35,6 | 44,3 | 28,7 | 28,2 | 65,9 | — |
| adaptive + kalibrasi | 1,5 | 70,7 | 38,2 | 45,7 | 25,1 | 31,0 | 65,9 | +37/−19, p=0,001 |
| curriculum_t1c (lama) | 0 | 69,1 | 35,5 | 44,0 | 29,0 | 29,0 | 64,3 | +24/−32, p=0,63 |
| **x_w3** (kurikulum bobot ET sadar T1c) | 0 | 69,7 | **38,4** | 45,6 | 25,3 | **31,5** | 65,7 | +34/−22, p=0,002 |
| x_w3 + kalibrasi | 0,5 | 69,7 | **38,7** | 45,7 | 23,9 | **31,9** | 65,7 | +36/−20, p=0,003 |
| x_cs_rg | 0 | 68,6 | 35,4 | 43,6 | 18,5 | 29,8 | 65,3 | +29/−28, p=0,94 |
| x_cs_rg_w3 | 0 | 68,6 | 36,6 | 43,4 | 19,4 | 30,0 | 65,1 | +29/−27, p=0,39 |
| x_cs_rg_w3_fd | 0 | 68,3 | 36,0 | 43,8 | 18,5 | 30,2 | 65,0 | +32/−25, p=0,48 |

S2 ET per kategori, `adaptive` → `x_w3`: GLI 40,3 → 41,0; MEN 43,3 → 49,6; MET 27,4 → 29,3.

Kesimpulan:

1. **Kurikulum bobot ET sadar T1c (`x_w3`) adalah satu-satunya metode yang menaikkan ET tanpa T1c secara signifikan.** S2 ET +2,8 (p=0,002), rata-rata ET tanpa T1c +3,3, ET dengan T1c hampir tetap (−0,2). Ini angka S2 ET tertinggi di proyek ini (sebelumnya 36,6 dari RFNet). Harganya: ET dengan 4 sekuens −1,0, NCR di S2 −3,4.
2. **Sebagian besar gain setara dengan kalibrasi.** Offset logit ET saja pada `adaptive` sudah memberi S2 ET 38,2. Untuk `x_w3`, offset terbaik di val tinggal 0,5 dan hanya menambah 0,3. Artinya pembobotan kelas terutama menggeser ambang keputusan ET untuk input tanpa T1c. Pembobotan tidak menambah informasi baru. Kelebihan `x_w3`: tidak perlu tuning di val, dan rata-rata tanpa T1c sedikit lebih tinggi (31,5 vs 31,0).
3. **Loss region + sampling per kelas merugikan di anggaran ini.** NCR S2 jatuh dari 28,7 ke 18,5, dan ET lengkap turun 2 poin. Gain nnU-Net (+2 ET) didapat dengan 1000 epoch dan 4 sekuens; di 8.000 iterasi gain itu tidak muncul. Distilasi fitur (`fd`) di atasnya tidak memberi perbedaan yang berarti (+0,4 vs −0,6 secara per-pasien, keduanya p>0,4).
4. Batasan: satu seed. Hasil p=0,002 dihitung terhadap seed yang sama, jadi variasi antar-seed belum terukur. Konfirmasi seed kedua perlu sekitar $1,7.

Biaya Modal hari ini (perkiraan dari waktu run, karena laporan billing harian belum keluar): sekitar $4. Sisa yaraxoaraal diperkirakan kurang dari $1.

### Tahap 2: mencari setelan maksimum (profile arasayang)

Varian `x_w3` yang diuji, semua dengan anggaran 8.000 iterasi yang sama:

| Run | Pertanyaan |
|---|---|
| `x_w2`, `x_w5` | Seberapa besar bobot ET yang optimal (kurva dosis) |
| `x_w3_n` | Apakah ikut menaikkan bobot NCR bisa menahan NCR yang turun |
| `x_w3_kd` | Distilasi fokus T1c: KL per voxel diberi bobot 1 + (w_ET − 1) · p_guru(ET) untuk sampel tanpa T1c. Ini usulan Mba Sabrina (KD fokus T1c) yang digabung dengan kurikulum bobot |

Ditambah teknik standar yang tidak menambah iterasi: `ds` = deep supervision ala nnU-Net (loss juga di 2 level decoder, bobot 1, 1/2, 1/4), `ema` = evaluasi dengan rata-rata bobot eksponensial (decay 0,999).

Hasil tahap 2 (arasayang, seed 0, 61 pasien uji). Baris "+kal" memakai offset ET yang dipilih di val.

| Run | ET lengkap | S2 ET | S2 TC | S2 NCR | ET noT1c | ET T1c | per pasien S2 vs adaptive |
|---|---|---|---|---|---|---|---|
| adaptive | 70,7 | 35,6 | 44,3 | 28,7 | 28,2 | 65,9 | — |
| x_w3 | 69,7 | 38,4 | 45,6 | 25,3 | 31,5 | 65,7 | +34/−22, p=0,002 |
| x_w2 | 69,9 | 38,5 | 46,4 | 27,3 | 31,9 | 65,7 | +36/−20, p<0,001 |
| x_w2 +kal | 69,9 | 39,5 | 46,8 | 24,4 | 32,9 | 65,7 | +37/−19, p<0,001 |
| x_w5 | 69,8 | 38,9 | 46,2 | 21,1 | 32,3 | 65,7 | +37/−19, p=0,001 |
| x_w3_n | 70,7 | 37,0 | 45,5 | 29,5 | 30,1 | 65,8 | +39/−17, p=0,013 |
| x_w3_kd | 69,4 | 38,8 | 46,1 | 24,2 | 32,0 | 65,0 | +35/−21, p=0,002 |
| **x_w3_ds** | **70,8** | **39,1** | 46,3 | 25,4 | 32,4 | 65,5 | +36/−20, p=0,002 |
| **x_w3_ds +kal** | 70,8 | **39,7** | 46,7 | 24,1 | 32,9 | 65,5 | +38/−18, p=0,001 |
| **x_w3_ema** | **71,0** | 38,2 | 45,6 | 23,9 | **32,8** | **66,8** | +31/−25, p=0,023 |
| x_w3_kd_n | 69,9 | 38,3 | 45,7 | 28,0 | 31,9 | 65,9 | +33/−23, p=0,013 |
| x_w3_kd_n_ds_ema | 69,5 | 39,5 | 46,8 | 27,0 | 32,6 | 64,4 | +35/−21, p=0,009 |

Bacaan:

- **Kurva dosis rata.** Bobot 2, 3, dan 5 memberi S2 ET 38,4 sampai 38,9. Bobot yang lebih besar menurunkan NCR (27,3 → 25,3 → 21,1). Bobot 2 paling efisien.
- **Deep supervision paling kuat.** `x_w3_ds` menaikkan S2 ET ke 39,1 tanpa menurunkan ET 4 sekuens (70,8 vs 70,7 di `adaptive`).
- **EMA paling seimbang.** Satu-satunya varian yang juga menaikkan skenario dengan T1c (66,8 vs 65,9) dan WT rata-rata 15 subset (70,0 vs 69,1).
- **KD fokus T1c** menambah sedikit (+0,4 S2 ET, +0,5 rata-rata tanpa T1c dibanding `x_w3`). Ini masih di dalam noise satu run.
- **Bobot NCR (`n`)** menahan NCR, tapi kenaikan ET ikut hilang sebagian.
- Selisih antar varian `x_w3_*` (38,2 sampai 39,7) sebagian besar masih di dalam noise satu run, sekitar 1 poin. Yang konsisten di semua varian: kenaikan sekitar 3 poin S2 ET dibanding `adaptive`, dan per pasien selalu signifikan.

### Tahap 3: kombinasi final

| Run | ET lengkap | S2 ET | S2 TC | S2 WT | S2 NCR | ET noT1c | ET T1c | val S2 ET (terbaik) | per pasien S2 vs adaptive |
|---|---|---|---|---|---|---|---|---|---|
| adaptive | 70,7 | 35,6 | 44,3 | 73,5 | 28,7 | 28,2 | 65,9 | 32,8 | — |
| x_w2_ds_ema | 71,3 | 38,2 | 46,1 | 73,8 | 27,0 | 31,7 | 66,2 | 35,9 | +35/−21, p=0,011 |
| x_w3_ds_ema | 70,1 | 39,5 | 46,6 | 73,8 | 25,0 | 33,0 | 65,6 | 36,7 | +36/−21, p=0,002 |
| **x_w2_kd_ds_ema** | **71,3** | **40,0** | **47,0** | **74,1** | 24,8 | **32,9** | 65,8 | **37,0** | **+39/−17, p<0,001** |
| x_w2_kd_ds_ema + kalibrasi (b=0,5) | 71,3 | **40,6** | 47,3 | 74,1 | 23,6 | 33,3 | 65,8 | | +38/−18, p<0,001 |

**Metode final: `x_w2_kd_ds_ema`.** Isinya kurikulum bobot ET sadar T1c (1 → 2), KD fokus T1c, deep supervision, dan EMA, dengan 8.000 iterasi seperti semua run lain.

- S2 ET naik dari 35,6 ke 40,0 (+4,4). Dengan kalibrasi, 40,6.
- Rata-rata ET 7 subset tanpa T1c naik dari 28,2 ke 32,9.
- ET dengan 4 sekuens naik 0,6 (71,3). Rata-rata subset dengan T1c tetap (65,8 vs 65,9). TC dan WT S2 juga naik.
- S2 ET per kategori: GLI 40,3 → 41,9; MEN 43,3 → 51,8; MET 27,4 → 31,0.
- Model ini juga punya S2 ET tertinggi di **validasi** (37,0). Kalau pemilihan model hanya memakai val, tanpa melihat test, hasilnya tetap model ini.
- Harganya: NCR S2 turun dari 28,7 ke 24,8. Sebagian voxel yang dulu NCR sekarang diprediksi ET. Ini harus dilaporkan.

Test-time augmentation (rata-rata logit dari 8 flip sumbu) pada model final:

| | ET lengkap | S2 ET | S2 NCR | ET noT1c | ET T1c | WT rata-rata 15 | per pasien S2 vs adaptive |
|---|---|---|---|---|---|---|---|
| x_w2_kd_ds_ema | 71,3 | 40,0 | 24,8 | 32,9 | 65,8 | 69,3 | +39/−17, p<0,001 |
| + TTA | 71,7 | 39,6 | 25,7 | 33,9 | 67,1 | 70,2 | +37/−19, p=0,001 |
| + TTA + kalibrasi | 71,7 | 40,0 | 24,3 | 34,4 | 67,1 | 70,2 | +38/−18, p<0,001 |

TTA tidak menambah S2 ET. Rata-rata ET tanpa T1c naik 1,0, rata-rata dengan T1c naik 1,3, dan NCR S2 sedikit pulih. Biayanya hanya di inferensi (sekitar $0,55 untuk 15 subset).

**Ringkasan untuk laporan** (semua 8.000 iterasi, 61 pasien uji yang sama):

| | ET lengkap | S2 ET | ET rata-rata tanpa T1c |
|---|---|---|---|
| U-Net 3D tanpa modality dropout | 71,0 | 6,3 | — |
| M3AE ringkas `adaptive` | 70,7 | 35,6 | 28,2 |
| + kurikulum bobot ET sadar T1c, KD fokus T1c, deep supervision, EMA | 71,3 | 40,0 | 32,9 |
| + TTA + kalibrasi | 71,7 | 40,0 | 34,4 |

Biaya Modal tahap 2 dan 3 di arasayang: download data sekitar $1, 11 run sekitar $10, TTA sekitar $0,55 (proyeksi dari waktu run).

## Jalur ekspansi kalau anggaran bertambah

Metodenya dirancang supaya bagian yang mahal bisa ditambah tanpa mengubah idenya. Urutan di bawah dimulai dari yang paling mungkin memberi tambahan terbesar per dolar.

1. **Jadwal lebih panjang.** Paper pembanding (mmFormer, M3AE, ShaSpec) memakai 300 sampai 1000 epoch. Kita memakai sekitar 59 epoch-ekuivalen (8.000 iterasi × 2 patch / 270 pasien). Menaikkan ke 32.000 iterasi berarti sekitar $3 per run. Kurikulum bobot cukup diskalakan: ramp tetap 50% pertama dari total iterasi.
2. **Guru terpisah yang lebih kuat untuk `kd`.** Sekarang guru adalah model yang sama dengan input lengkap. Dengan dana lebih, latih guru 4 sekuens dengan jadwal panjang (ET lengkap bisa mendekati 77 sampai 80), lalu bekukan dan pakai untuk KD fokus T1c. Ini setup HAD-Net, yang melaporkan +5,5 ET tanpa T1ce dibanding student.
3. **Potongan 128³ dan batch lebih besar** seperti nnU-Net BraTS (128³, batch 2 sampai 5). Biaya per iterasi kira-kira 2,4 kali lipat.
4. **Test-time augmentation (flip, 8 arah)** saat evaluasi. Tidak perlu training ulang, hanya biaya inferensi yang naik 8 kali (sekitar $1 per evaluasi lengkap).
5. **Loss region dicoba lagi dengan jadwal panjang.** Di 8.000 iterasi loss region merusak NCR, tapi buktinya di nnU-Net berasal dari 1000 epoch. Jangan dipakai kecuali jadwalnya juga panjang.

## Kenapa ini bisa membantu, dan kenapa bisa tidak

Bisa membantu kalau model **kurang memprediksi ET** saat T1c hilang. Tanpa T1c, voxel ET mirip NCR di T1n/T2w/T2f, jadi model cenderung memilih NCR atau tidak memilih apa-apa. Menaikkan bobot ET menggeser keputusan ke arah ET dan menaikkan recall.

Bisa tidak membantu kalau masalahnya **informasi**, bukan keseimbangan kelas. BraTS menandai ET dari kecerahan di T1c. Kalau informasinya tidak ada di sekuens lain, bobot loss hanya menukar false negative dengan false positive, dan Dice tidak naik.

Satu jebakan di metrik kita: `region_dice` memberi NaN (dikeluarkan dari rata-rata) kalau ground truth ET kosong. Akibatnya, prediksi ET palsu di pasien tanpa ET tidak dihukum. Menaikkan bobot ET akan terlihat lebih bagus dari yang sebenarnya. Laporan harus menambah satu angka: berapa pasien tanpa ET yang mendapat prediksi ET (atau skor ala BraTS: Dice 1 kalau keduanya kosong, 0 kalau ada false positive).

## Rencana eksperimen hemat

Semua di `pipeline3d.py`, M3AE, 8.000 iterasi, sampling sama dengan `adaptive`. Yang dinilai: S2 ET, rata-rata ET 7 subset tanpa T1c, dan tidak merusak skenario lengkap.

### E0. Cek dulu tanpa training (sekitar $0,2 sampai $0,3)

Pakai checkpoint `m3ae__adaptive.pt` yang sudah ada di volume. Dua hal:

1. Di S2, bandingkan volume ET prediksi dengan volume ET ground truth per pasien. Kalau prediksi rata-rata jauh lebih kecil, masalahnya under-segmentation dan pembobotan kelas punya ruang.
2. Tambahkan bias `b` ke logit ET hanya saat T1c tidak ada, `b` dalam {0; 0,5; 1; 1,5; 2}. Pilih `b` di 56 pasien validasi, laporkan di 61 pasien uji. Secara teori ini setara dengan pembobotan kelas yang dilakukan setelah training (logit adjustment, Menon dkk., ICLR 2021).

Kalau E0 tidak menaikkan S2 ET sama sekali, pembobotan kelas saat training kemungkinan besar juga tidak, dan uang untuk E1 sampai E3 bisa dihemat. Kalau naik, E0 sudah jadi hasil yang bisa dilaporkan, dan E2 menguji apakah melatihnya langsung lebih baik.

### E1. Kurikulum bobot meluruh, gaya BraTS 2018 (sekitar $0,75)

Bobot CE dan Dice untuk ET (dan NCR) mulai di 3, meluruh linear ke 1 sampai 50% iterasi, lalu tetap 1. Model belajar region kecil lebih awal, lalu dikalibrasi ulang. Berlaku untuk semua sampel.

### E2. Kurikulum bobot ET yang sadar T1c (sekitar $0,75, kandidat utama)

Bobot ET naik bertahap dari 1 ke `w_max` (mulai dengan 3, mengikuti LATUP-Net) sepanjang training, **hanya untuk sampel yang T1c-nya dibuang**. Sampel dengan T1c tetap berbobot 1, jadi skenario dengan T1c seharusnya tidak rusak (masalah di `curriculum_t1c`). Kenaikan bertahap mengikuti temuan Kervadec: awal training biarkan model belajar bentuk tumor secara umum, baru kemudian tekan kelas yang sulit.

Sketsa kodenya (belum dipasang):

```python
# dalam loop training, setelah drop(): t1c_off = keep[:, 1] == 0   (drop() perlu mengembalikan keep)
w_et = 1 + (W_MAX - 1) * min(1.0, it / (0.5 * iters))          # ramp 0 -> 50% iterasi
w = torch.ones(BS, 4, device="cuda")
w[t1c_off, 3] = w_et                                           # kelas 3 = ET
ce = F.cross_entropy(logits, yb, reduction="none")             # (B, D, H, W)
ce = (ce * w.gather(1, yb.flatten(1)).view_as(ce)).mean()      # bobot voxel sesuai kelas GT
p, oh = logits.softmax(1), F.one_hot(yb, 4).movedim(-1, 1).float()
inter, den = (p * oh).sum((2, 3, 4)), (p + oh).sum((2, 3, 4))
dice = 1 - (2 * inter + 1e-5) / (den + 1e-5)                   # (B, 4)
loss = ce + (dice * w).sum(1).div(w.sum(1)).mean()
```

### E3. Loss berbasis region (sekitar $0,75, pembanding kuat)

Ganti 4 kanal softmax dengan 3 kanal sigmoid (WT, TC, ET), loss Dice + BCE per region, seperti nnU-Net BraTS. Evaluasi: ET = sigmoid ET > 0,5, TC dan WT seperti biasa, NCR = TC tanpa ET, ED = WT tanpa TC. Self-distillation diganti BCE ke probabilitas guru. Ini satu-satunya perubahan loss di daftar ini yang punya angka ablation ET di BraTS. Kalau E2 menang, gabungkan E2 dengan E3 di akhir.

### Urutan dan biaya

| Langkah | Biaya | Lanjut kalau |
|---|---|---|
| E0 diagnostik + logit bias | $0,2 sampai $0,3 | volume ET di S2 terbukti kurang, atau bias menaikkan S2 ET |
| E2 seed 0 | $0,75 | — |
| E2 seed 1 + kontrol seed 1 | $1,5 | selisih seed 0 di atas 1 poin |
| E3 (opsional) | $0,75 | masih ada sisa kredit |

Total jalur utama sekitar $2,5 sampai $3,3. E1 dilewati kecuali E2 gagal dan perlu bukti bahwa versi literatur juga gagal.

## Cara menilai supaya jujur

- Satu seed bisa berbeda 1 sampai 2 poin karena noise. Untuk S2 pakai uji berpasangan per pasien (Wilcoxon signed-rank, 61 pasien), bukan hanya rata-rata.
- Laporkan juga rata-rata ET 8 subset dengan T1c, supaya terlihat apakah ada yang dikorbankan.
- Laporkan false positive ET di pasien tanpa ET (lihat jebakan metrik di atas).
- Bias logit dan `w_max` dipilih di validasi, bukan di test.

## Pertanyaan yang belum terjawab

- Sisa kredit Modal di akun mana yang mau dipakai. Checkpoint `adaptive` ada di volume `brats3d-ablation` akun yaraxoaraal.
- Apakah Mba Sabrina menganggap logit bias saat inferensi (E0) sebagai metode yang sah, atau hanya sebagai analisis.
