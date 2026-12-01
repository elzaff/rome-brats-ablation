# Ringkasan 10 paper di folder Paper

Dibaca 13 Oktober 2026. Fokus penilaian: tugas KP (BraTS 2023 3D, skenario 2 = T1c hilang, region ET dan NCR), dengan anggaran satu A100 di Modal.

Angka "ET tanpa T1c" di bawah adalah rata-rata Dice ET di 7 kombinasi yang tidak memuat T1c (T1, T2, FLAIR, FLAIR+T1, FLAIR+T2, T1+T2, FLAIR+T1+T2). Rata-rata itu saya hitung sendiri dari tabel per kombinasi di tiap paper. Angka dari dataset berbeda (BraTS 2018, 2020, 2023) tidak bisa dibandingkan satu sama lain. Yang valid hanya selisih di dalam tabel yang sama.

## Tabel ringkas

| Paper | Venue | Data | Kode | ET tanpa T1c: metode vs M3AE | GPU dan jadwal latih | Catatan |
|---|---|---|---|---|---|---|
| UniME | CVPR 2026 | BraTS 2023, 2024 | [ada](https://github.com/Hooorace-S/UniME) | 61,8 vs 59,6 (2023) | 1x RTX 6000 Blackwell, 600 + 600 epoch x 250 iterasi, batch 4, 96³ | terkuat yang bisa diverifikasi |
| IM-Fuse | MICCAI 2025 | BraTS 2023 | [ada](https://github.com/AImageLab-zip/IM-Fuse) | 62,0 vs 59,5 (2023) | L40S 48GB, 1000 epoch, batch 2, 128³ | benchmark acuan, butuh mamba-ssm |
| LASSNet | arXiv Sep 2026 | BraTS 2019, 2023 | tidak ada | 61,5 vs 59,5 (2023) | 1x RTX 4090, 1000 sampai 1680 epoch x 150 iterasi, batch 1, 128³ | baseline disalin dari IM-Fuse, kalah dari IM-Fuse di ET |
| VNG-DGNN | CVPR 2026 | BraTS 2018, 2020 | tidak ada | 49,8 vs 42,9 (2018); 48,7 vs 44,5 (2020) | 4x RTX 4090, 1000 epoch, batch 1, 128³ | baseline kemungkinan disalin |
| LS3M | CVPR 2025 | BraTS 2018, 2020 | tidak ada | 45,3 vs 44,5 (2020) | 4x A800, 500 epoch, batch 4, 80³ | dua kolom identik, rata-rata tidak cocok |
| SMML | AAAI 2025 | BraTS 2015, 2018, 2020 | tidak ada | 44,8 vs 42,9 (2018) | 2x A800 80GB, 1000 epoch, batch 2, 128³ | inferensi = ensemble 2 cabang |
| Dual-stage MM | AAAI 2026 | BraTS 2018, 2020 | tidak ada | 43,9 vs 40,0 (2018, latih 1% data lengkap) | GPU tidak disebut, pretrain 600 + fine-tune sampai 1000 epoch | setting beda: data latih juga tidak lengkap |
| SimMLM | ICCV 2025 | BraTS 2018 | [ada](https://github.com/LezJ/SimMLM) | 52,5 vs MoMKE 52,3 (tanpa M3AE) | A100, epoch tidak disebut | murah (7,8M parameter) |
| KMD | CVPR 2025 | BraTS 2018, 2020 | [ada](https://github.com/T-Y-Liu/KMD) | sekitar 71 (tidak masuk akal) | 1x RTX 3090 Ti, 300 epoch, batch 4 | ET tanpa T1c hampir sama dengan dengan T1c |
| AMGFormer | arXiv Jan 2026 | BraTS 2018, 2020, 2021 | [ada](https://github.com/guochengxiangives/AMGFormer) | sekitar 67 (tidak masuk akal) | 2x RTX 4090, 300 epoch, batch 2, 128³ | ET sekitar 67 di semua 15 kombinasi |

Sebagai pembanding: M3AE resmi yang saya jalankan di A100 butuh sekitar 100 detik per epoch untuk pretrain (326 pasien) dan sekitar 245 detik per epoch untuk fine-tune (270 pasien).

## Per paper

### 1. UniME (CVPR 2026)

Judul: Uni-Encoder Meets Multi-Encoders: Representation Before Fusion for Brain Tumor Segmentation with Missing Modalities.

Ide: belajar representasi dulu, baru fusi. Tahap 1 melatih satu ViT ("Uni-Encoder") dengan masking ala M3AE: tiap sekuens dibuang dengan peluang 0,5 dan 75% patch ditutup, lalu volume direkonstruksi. Tahap 2 menambahkan empat encoder CNN, satu per sekuens, untuk detail halus. Fitur keduanya digabung, lalu didekode oleh U-Net.

Arsitektur:
- ViT 16 layer, dimensi 864, patch 8, RoPE 3D, 4 register token (sekitar 140M parameter, estimasi subagent).
- CNN per sekuens dengan kanal 16 sampai 128. Fitur sekuens yang hilang di-mask.
- Fusi di 3 level skip memakai blok konvolusi + ECA.
- Decoder U-Net dengan deep supervision, ditambah decoder bersama untuk output per sekuens.

Latih: Dice + CE. Learning rate ViT diturunkan per layer (0,75). Tidak ada distillation. 600 epoch x 250 iterasi untuk tiap tahap, jadi 300 ribu iterasi total, batch 4, potongan 96³. Memori sekitar 24 GiB.

Hasil BraTS 2023, rata-rata 15 kombinasi (WT/TC/ET): UniME 90,4 / 84,5 / 75,6, M3AE 89,0 / 83,0 / 73,2, IM-Fuse 88,7 / 80,6 / 70,7. Semua baseline dilatih ulang di split yang sama. Untuk FLAIR+T1+T2: ET 65,9 vs M3AE 63,5.

Catatan: split acak 70/10/20 buatan sendiri. Baris "Base" di ablation sama persis dengan hasil tes, jadi hyperparameter mungkin dipilih di data tes. Hanya glioma. Di tabel ini M3AE jadi baseline terkuat, jauh di atas M3AE resmi saya. Ini menunjukkan M3AE memang butuh jadwal penuh.

Relevansi: 5/5. Muat di memori A100 40GB, tapi jadwalnya terlalu panjang untuk sekali run sekitar $25. Tahap 1 tidak butuh label, jadi bisa memakai 2.447 volume di Modal, bukan hanya 387 pasien berlabel (ide saya, tidak ada di paper).

### 2. IM-Fuse (MICCAI 2025)

Ide: melatih ulang 7 metode lama di BraTS 2023 (1.251 volume) sebagai benchmark baru, lalu mengganti modul fusi mmFormer dengan blok Mamba. Token tiap sekuens diselang-seling dengan token yang dipelajari, dan hanya output di token yang dipelajari yang dipakai. Dengan begitu, Mamba bisa mengabaikan sekuens yang kosong.

Arsitektur: empat encoder CNN (satu per sekuens), masing-masing diikuti Transformer. Fusi Mamba ada di bottleneck dan di 5 skip connection, lalu decoder konvolusi. Tidak ada pretrain.

Latih: sekuens dibuang secara acak di level fitur. Loss Dice + CE dengan decoder bantu dan deep supervision. 1000 epoch, batch 2, 128³, satu L40S 48GB.

Hasil BraTS 2023 (ET/TC/WT): IM-Fuse 74,3 / 85,5 / 90,2, mmFormer 73,6 / 84,7 / 90,0, M3AE 73,2 / 85,1 / 89,6. FLAIR+T1+T2: ET 67,0 vs M3AE 62,3.

Catatan: selisih atas mmFormer kecil (+0,7 ET). Satu split, tanpa simpangan baku. Di tabel UniME, IM-Fuse justru di bawah M3AE (ET tanpa T1c 55,0 vs 59,6). Artinya hasil sangat bergantung pada siapa yang melatih ulang.

Relevansi: 4/5 sebagai acuan angka. Run penuh jauh di atas anggaran.

### 3. LASSNet (arXiv, September 2026)

Ide: cara fusi harus bergantung pada sekuens yang tersedia dan pada level jaringan. Di skip connection dipakai rata-rata ber-mask + gerbang kanal yang dikondisikan pada sekuens yang tersedia. Di bottleneck dipakai bobot antar sekuens + graf kecil di 3 skala + Transformer global.

Yang menarik untuk tugas ini: ada loss Tversky khusus ET (alfa 0,3, beta 0,7) yang dibuat karena ET sering terlewat saat T1c hilang. Ada juga KL dari prediksi lengkap ke prediksi tidak lengkap.

Hasil BraTS 2023: 73,6 / 85,5 / 90,5. ET tanpa T1c 61,5, sedikit di bawah IM-Fuse (62,0). Untuk FLAIR+T1+T2, ET naik dari 65,1 ke 83,6 begitu T1c ditambahkan.

Catatan: semua baseline BraTS 2023 disalin dari IM-Fuse. Training BraTS 2023 dilanjutkan dari checkpoint sampai epoch 1680. Tidak ada kode.

Relevansi: 3/5. Loss Tversky untuk ET bisa langsung dipasang di model saya.

### 4. VNG-DGNN (CVPR 2026)

Judul: Virtual Nodes Guided Dynamic Graph Neural Network.

Ide: fitur bottleneck tiap sekuens dijadikan simpul graf. Tiap sekuens punya "simpul virtual" yang dipelajari, sebagai pengganti saat sekuens itu hilang. Sisi keluar dari sekuens yang hilang diputus, jadi informasi hanya mengalir dari sekuens yang ada. Fusinya memakai GAT heterogen.

Hasil: BraTS 2018 rata-rata 86,7 / 81,4 / 66,0 (WT/TC/ET), BraTS 2020 88,4 / 80,8 / 65,8. ET tanpa T1c +4 sampai +7 poin atas M3AE.

Catatan: hanya dataset lama glioma, test set kecil (57 dan 100), baseline kemungkinan disalin, tidak ada kode.

Relevansi: 2/5.

### 5. LS3M (CVPR 2025)

Ide: Mamba memindai token 3D sebagai deret 1D, jadi tetangga spasial bisa terpisah jauh. LS3M mempelajari urutan token per pasien (Gumbel-Softmax + Sinkhorn) sebelum blok Mamba maju lalu mundur. Volume utuh yang diperkecil juga ditambahkan ke tiap potongan sebagai konteks global.

Hasil BraTS 2020: 88,2 / 79,8 / 63,6. ET tanpa T1c 45,3 vs M3AE 44,5.

Catatan: kolom FLAIR+T2 dan FLAIR+T1+T2 identik di tiga metrik (kemungkinan salah salin), dan rata-rata yang dilaporkan tidak cocok dengan kolomnya sendiri. Keunggulannya justru ada di kombinasi yang memuat T1c. Tidak ada kode.

Relevansi: 3/5 sebagai data pembanding, tidak layak direproduksi.

### 6. SMML (AAAI 2025)

Judul: Semantic-guided Masked Mutual Learning.

Ide: dua cabang mmFormer, masing-masing dengan pola sekuens hilang yang berbeda, saling mengajari:
- KL per piksel dari cabang yang lebih akurat;
- konsistensi relasi prototipe kelas;
- penyempurnaan memakai mask zero-shot dari SAM-Med3D (hanya saat latih).

Hasil BraTS 2018: 87,2 / 78,5 / 64,2. ET tanpa T1c 44,8 vs M3AE 42,9, tapi hampir sama dengan SMU-Net (44,7).

Catatan: inferensi merata-rata dua cabang (praktis ensemble). Cara prompt SAM-Med3D tidak dijelaskan. Tidak ada kode.

Relevansi: 3/5. Ide dua cabang yang saling mengajari bisa ditambahkan ke model saya dengan biaya sekitar 2x per iterasi.

### 7. Dual-stage Missing Modalities (AAAI 2026)

Ide: menangani sekuens yang hilang saat latih dan saat tes sekaligus. Ada tiga bagian:
- pretrain rekonstruksi ala MAE;
- modul pelengkap sekuens dan distillation dari guru yang melihat input yang sudah dilengkapi;
- kepala segmentasi yang bobotnya dibangkitkan dari prompt teks CLIP ("The input MRI modalities are ...").

Hasil BraTS 2018 dengan hanya 1% data latih lengkap: 85,6 / 78,0 / 60,2. Dengan 100% data lengkap (setting saya), ET 61,3, setara level M3AE.

Catatan: setting-nya berbeda dari tugas saya, karena data saya lengkap saat latih. Ada caption tabel yang salah. Tidak ada kode.

Relevansi: 2 sampai 3/5. Hanya kepala berbasis prompt yang bisa dipinjam.

### 8. SimMLM (ICCV 2025)

Ide: satu "ahli" nnU-Net kecil per sekuens. Jaringan gerbang menimbang output tiap ahli, dan sekuens yang hilang mendapat bobot nol. Loss ranking MoFe menghukum model kalau input dengan lebih banyak sekuens malah menghasilkan loss lebih besar daripada subset-nya.

Hasil BraTS 2018 (validasi resmi): 87,7 / 80,2 / 67,2. ET tanpa T1c 52,5 vs MoMKE 52,3. Untuk FLAIR+T1+T2 tidak unggul.

Catatan: fusi di akhir (level logit), jadi tidak ada pertukaran fitur antar sekuens. Baseline kemungkinan disalin. Epoch tidak disebut.

Relevansi: 3/5. Loss MoFe murah dan bisa dipasang di model mana pun.

### 9. KMD (CVPR 2025)

Ide: memisahkan fitur yang dimiliki bersama semua sekuens dari fitur khas tiap sekuens memakai subruang invarian Koopman. Fitur bersama dibuat mirip, fitur khas dibuat ortogonal. Bentuknya modul tambahan untuk RFNet, mmFormer, dan M2FTrans.

Hasil: BraTS 2018 mmFormer+KMD ET 72,3 rata-rata.

Catatan serius: dengan KMD, ET tanpa T1c sekitar 71 sampai 72, sama dengan atau lebih tinggi dari ET dengan T1c saja. Itu tidak masuk akal, karena ET didefinisikan dari penyerapan kontras di T1c. Tabelnya cuma 14 kombinasi, dan ada kolom baseline yang tampak tertukar.

Relevansi: 2/5. Angkanya jangan dipakai sebagai pembanding.

### 10. AMGFormer (arXiv, Januari 2026)

Ide: empat encoder ditambah tiga modul: fusi berbobot spasial (QIB), attention jarang multi-rasio di bottleneck (MGAO), dan kompensasi berbasis skor kualitas sekuens (MQAE).

Catatan serius: ET sekitar 67 di semua 15 kombinasi, sama saja ada atau tidak ada T1c. Dengan 4 sekuens lengkap, ET-nya malah 10 sampai 14 poin di bawah semua baseline. Pola ini menandakan bug atau kebocoran data saat evaluasi. Legenda kolom T1 dan T1c tertukar, dan rujukan baseline acak.

Relevansi: 2/5. Angkanya jangan dipakai.

### 11. UAF-AIMM (Frontiers in Neuroscience, Juni 2026)

Judul: Uncertainty-aware feature mapping and adaptive inference for brain tumor segmentation with missing contrast-enhanced T1-weighted imaging. File: `fnins-20-1828237.pdf`. Tidak ada kode.

Ini satu-satunya paper yang khusus menangani T1c hilang. Modelnya dilatih hanya untuk satu skenario: input T1, T2, FLAIR.

Cara kerja, tiga fase:
1. Guru: encoder SegResNet yang dilatih hanya dengan T1c, lalu dibekukan.
2. Fase 1 (20 epoch): MR-Mapper belajar menebak fitur T1c dari fitur T1, T2, dan FLAIR di 3 skala (1/8, 1/4, 1/2). Mapper-nya kecil, dua konvolusi 1x1x1 (hidden 64) + InstanceNorm + GELU. Loss: MSE + 0,5 x (1 - cosine) terhadap fitur guru. Setelah itu mapper dibekukan.
3. Fase 2 (100 epoch): SegResNet dilatih dengan input T1, T2, FLAIR. Fitur pseudo-T1c digabung ke decoder lewat UAA. UAA menjalankan mapper 10 kali dengan dropout aktif (Monte Carlo), menghitung variansnya, lalu mengubahnya jadi gerbang sigmoid dengan 2 parameter. Fitur yang tidak pasti diredam. Loss: Dice + 0,1 distillation + 0,01 penalti varians.
4. Fase 3 (saat tes): SITA. Untuk tiap pasien, hanya parameter affine normalisasi yang diperbarui selama 5 langkah dengan meminimalkan entropi prediksi.

Setup: BraTS 2021, split 7:3, tanpa test set terpisah. AdamW 1e-4 cosine, batch 4, 100 epoch. Inferensi diukur di satu V100. GPU latih tidak disebut. Model kecil: SegResNet 1,18M parameter + 0,05M untuk mapper.

Hasil yang diklaim (T1c hilang): ET 88,2 / TC 89,2 / WT 90,3. Baseline SegResNet ET 80,5, mmFormer 84,1.

Masalah serius pada angkanya:
- 3D U-Net yang dilatih dengan 4 sekuens lalu T1c-nya diisi nol diklaim dapat ET 78,2. Di eksperimen saya, kondisi yang sama memberi ET 6,3 di skenario 2. Di paper lain, metode yang khusus dilatih untuk sekuens hilang pun hanya dapat ET sekitar 60 sampai 67 tanpa T1c.
- Paper ini saling bertentangan di beberapa tempat:
  - Bagian 2.8.1 bilang baseline dilatih dengan 4 sekuens. Bagian 2.8.3 bilang baseline dilatih dengan 3 sekuens.
  - Ukuran potongan 96³ di satu bagian, 128³ di bagian lain.
  - HD95 SegResNet ditulis 12,45 di teks tapi 15,20 di tabel.
  - Teks Tabel 7 menyebut 90,30, 87,50, dan 89,00, sedangkan tabelnya berisi 89,20, 86,40, dan 87,90.
- Model hanya menerima T1, T2, FLAIR. Meski begitu, Tabel 6 melaporkan hasil "dengan 4 sekuens lengkap" (91,5). Tidak dijelaskan bagaimana itu mungkin.
- SITA hanya mengubah parameter normalisasi selama 5 langkah, tapi diklaim memotong HD95 dari 10,8 jadi 5,5 di data yang sama.
- Uji "lintas dataset" ke BraTS 2023 kurang meyakinkan:
  - Kohort glioma BraTS 2023 sebagian besar sama dengan BraTS 2021.
  - Label validasi BraTS 2023 tidak dibuka ke publik.
- Ablation: MR-Mapper tanpa distillation sudah memberi +3,0. Padahal tanpa distillation, mapper itu cuma konvolusi 1x1 tambahan.
- Banyak angka yang bulat rapi (86,50; 88,10; 89,00; 90,10).

Relevansi: ide 5/5, angka 1/5. Ide fitur pseudo-T1c yang belajar dari guru T1c persis sama dengan rencana distillation fokus T1c, dan modelnya murah. Angkanya tidak bisa dipakai sebagai pembanding.

### 12. HAD-Net (MIDL 2021), rujukan dari Mba Sabrina

Judul: HAD-Net: A Hierarchical Adversarial Knowledge Distillation Network for Improved Enhanced Tumour Segmentation Without Post-Contrast Images. Vadacchino dkk. File: `vadacchino21a.pdf`. Kode: [SaverioVad/HAD_Net](https://github.com/SaverioVad/HAD_Net).

Masalahnya persis skenario 2: segmentasi tanpa T1c.

Komponen:
- Guru: 3D U-Net (gaya No New-Net) yang melihat 4 sekuens. Dilatih dulu, lalu dibekukan.
- Murid: 3D U-Net yang sama, tapi hanya melihat T1, T2, FLAIR. Dilatih dulu sendiri (pre-trained student).
- Hierarchical Discriminator (HD): discriminator patch 3D, 4 blok. Inputnya sekuens pre-kontras dan segmentasi. Di tiap blok, fiturnya digabung dengan feature map jaringan (guru atau murid) di skala yang sama. HD belajar membedakan "fitur + segmentasi guru" (asli) dari "fitur + segmentasi murid" (palsu). Murid belajar menipu HD, sehingga fitur multi-skalanya mendekati fitur guru.

Loss:
- Murid: weighted CE ke ground truth + 0,2 x MSE(HD(murid), 1).
- HD: loss LSGAN, yaitu MSE(HD(murid), 0) + MSE(HD(guru), 1). HD tidak diupdate kalau akurasinya sudah di atas ambang, supaya tidak terlalu percaya diri.

Setup:
- Arsitektur: U-Net 4 skala, filter awal 32, dropout 0,2.
- Data: potongan seluruh otak 160x192x160, batch 1, BraTS 2019 (glioma), split 200/66/69. Hasil dari validation set resmi (125 kasus, dinilai panitia).
- Pretrain guru dan murid masing-masing 400 epoch (AdamW 2e-4).
- HAD-Net 800 epoch (Adam 2e-4, beta1 0,5), tanpa augmentasi.
- GPU dan waktu latih tidak disebut.

Hasil (Dice %, tanpa T1c, BraTS 2019 validation):

| Model | WT | TC | ET |
|---|---|---|---|
| Guru (dengan T1c) | 89,6 | 79,1 | 73,3 |
| Murid tanpa distillation | 87,9 | 62,5 | 34,3 |
| **HAD-Net** | 87,5 | **66,7** | **39,8** |
| AD-Net (adversarial di output saja) | 88,1 | 64,5 | 33,5 |
| KD-Net+ (KD biasa di output) | 88,9 | 63,3 | 33,9 |
| U-HeMIS | 86,9 | 64,3 | 33,5 |
| U-HVED | 86,9 | 61,5 | 31,6 |

Temuan penting:
- KD di level output (KD-Net+) dan adversarial di level output (AD-Net) tidak menaikkan ET sama sekali dibanding murid biasa. Ini cocok dengan hasil saya (U-Net KD 0,312 vs adaptive 0,335).
- Kenaikan hanya muncul kalau fitur multi-skala ikut didistilasi: ET +5,5 poin absolut (dilaporkan +16,2% relatif), TC +4,2 poin.

Catatan: simpangan baku ET sekitar 25 sampai 27. Murid dilatih khusus untuk 3 sekuens, bukan satu model untuk semua kombinasi. Angkanya masuk akal dan konsisten dengan literatur. ET tanpa T1c di kisaran 0,3 sampai 0,4 juga sama dengan hasil saya, sesuai komentar Mba Sabrina.

Relevansi: 5/5. Paper ini rujukan langsung pembimbing, kodenya ada, dan idenya bisa dipasang di pipeline3d dengan anggaran yang sama.

## Kesimpulan

1. Tidak ada metode yang menembus batas ET saat T1c hilang. Di BraTS 2023, ET tanpa T1c terbaik ada di kisaran 61 sampai 62 (UniME, IM-Fuse, LASSNet), sementara M3AE 59,5 sampai 59,6. Dengan T1c, ET semua metode di atas 80. Arsitektur baru hanya menambah 2 sampai 3 poin di BraTS 2023, dan 1 sampai 7 poin di dataset lama.

2. Yang paling "gacor" dan bisa dipercaya: UniME. Angkanya tertinggi di BraTS 2023, semua baseline dilatih ulang di split yang sama, kodenya dirilis, dan terbit di CVPR 2026. Kekurangannya, jadwal latihnya 300 ribu iterasi.

3. Dua paper (KMD, AMGFormer) memberi angka ET tanpa T1c yang tidak masuk akal. Jangan dipakai sebagai pembanding.

4. Yang paling relevan untuk skenario 2 dengan anggaran kecil adalah trik yang bisa dipasang di model ringkas saya:
   - loss Tversky khusus ET (LASSNet);
   - KL dari prediksi lengkap ke prediksi tanpa T1c (LASSNet, sudah mirip dengan self-distillation saya);
   - dua cabang yang saling mengajari (SMML);
   - loss ranking MoFe (SimMLM).

   Semuanya mendukung rencana distillation yang fokus ke T1c.
