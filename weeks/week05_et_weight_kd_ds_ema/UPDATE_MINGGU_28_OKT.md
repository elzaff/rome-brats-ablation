# Update 13 sampai 28 Oktober 2026

Catatan ini untuk menjelaskan ke Mba Sabrina apa yang saya kerjakan sejak pertemuan terakhir (13 Oktober).

## Ringkasnya

Di pertemuan terakhir saya menjanjikan tiga hal untuk memperbaiki skenario 2 (T1c hilang): pakai M3AE sebagai model utama, distilasi yang difokuskan ke T1c, dan curriculum dengan T1c hilang sebagai level paling sulit. Ketiganya sudah saya coba.

Curriculum yang mengatur urutan skenario tidak membantu. Yang berhasil adalah curriculum pada **bobot loss ET**: bobot ET dinaikkan pelan-pelan, khusus untuk sampel yang T1c-nya dibuang. Saya gabungkan dengan distilasi yang difokuskan ke region ET, deep supervision, dan EMA.

Hasil akhirnya: Dice ET skenario 2 naik dari 0,356 ke **0,400**, dengan jumlah iterasi yang sama (8.000). ET saat 4 sekuens lengkap tidak turun (0,707 → 0,713).

## Konteks yang perlu diingat

- Data dan split sama dengan sebelumnya: 387 pasien dari `dataset.csv` (270 latih, 56 validasi, 61 uji).
- Model: M3AE versi ringkas (`pipeline3d.py`), 8.000 iterasi, potongan 96³. Tidak ada penambahan epoch.
- Semua angka dihitung di 61 pasien uji yang sama, dengan fungsi metrik yang sama.
- Satu seed per run.

## Yang saya kerjakan, urut waktu

1. **Curriculum skenario (sesuai saran Mba, 20 Oktober).** Training dimulai dari 4 sekuens lengkap. Skenario yang menyisakan T1c dibuka lebih dulu, skenario tanpa T1c paling akhir. Hasilnya ET skenario 2 malah turun (0,356 → 0,341). Penyebabnya, model jadi lebih jarang melihat kasus tanpa T1c: porsinya turun dari sekitar 33% ke 18%. Lalu saya coba versi kedua yang mengembalikan porsi itu di tahap akhir, tapi hasilnya sama dengan kontrol (0,355).
2. **UAF-AIMM (18 sampai 20 Oktober).** Saya sempat mencoba mereplikasi paper ini di Kaggle. Dosen saya menilai venue-nya perlu diragukan, dan angka di paper-nya juga janggal (ET 88 tanpa T1c). Replikasi saya juga tidak menghasilkan NCR sama sekali. Paper ini saya keluarkan dari acuan.
3. **Studi literatur (21 dan 28 Oktober).** Saya cari metode dari venue yang kuat (MICCAI, MIDL, AAAI, CVPR, ICCV) untuk ET tanpa T1c. Dari sini saya mengambil tiga hal:
   - Di HAD-Net (paper yang Mba kirim), distilasi biasa di level logit tidak menaikkan ET (34,3 → 33,9). Yang menaikkan adalah versi yang lebih terarah (39,8).
   - Di paper-paper terbaik (mmFormer, ShaSpec, M3AE), ET tanpa T1c pada glioma hanya mencapai sekitar 45 sampai 48, itu pun dengan training 300 sampai 1000 epoch.
   - Teknik standar nnU-Net (deep supervision, loss per region) layak dicoba.
4. **Analisis kesalahan model.** Di skenario 2, 10 dari 61 pasien mendapat Dice ET di bawah 0,1. Artinya model sering tidak memprediksi ET sama sekali kalau T1c hilang. Dari sini muncul ide menaikkan bobot ET.
5. **Eksperimen bobot loss (28 Oktober).** Ada 15 run training dan 2 evaluasi ulang. Rinciannya di bagian berikut.

## Metode akhir

```
satu potongan latih
   |-- modality dropout seperti biasa (30% lengkap, sisanya acak dari 15 kombinasi)
   |
   v
M3AE ringkas (DynUNet) + 2 output tambahan di decoder (deep supervision)
   |
   |-- loss segmentasi (Dice + CE); bobot ET untuk sampel tanpa T1c naik 1 -> 2 selama separuh pertama training
   |-- distilasi: model yang sama dengan 4 sekuens jadi guru (tanpa gradien);
   |   voxel yang menurut guru adalah ET diberi bobot lebih besar
   v
saat evaluasi dipakai rata-rata bobot model (EMA)
```

1. **Curriculum bobot ET khusus T1c hilang.** Sampel yang masih punya T1c tetap berbobot 1. Jadi skenario dengan T1c tidak dikorbankan, berbeda dengan curriculum skenario sebelumnya.
2. **Distilasi fokus ET.** Gurunya model yang sama dengan input 4 sekuens. Untuk sampel tanpa T1c, kesalahan di voxel yang menurut guru adalah ET diberi bobot lebih besar.
3. **Deep supervision dan EMA.** Dua teknik standar dari nnU-Net dan literatur optimisasi. Tidak menambah iterasi.

## Hasil

Dice dalam persen, 61 pasien uji.

| Model | 4 sekuens ET | S2 ET | S2 TC | S2 WT | S2 NCR | ET rata-rata 7 kombinasi tanpa T1c | ET rata-rata 8 kombinasi dengan T1c |
|---|---|---|---|---|---|---|---|
| U-Net 3D tanpa modality dropout | 71,0 | 6,3 | 18,2 | 69,1 | — | — | — |
| M3AE ringkas (sebelumnya) | 70,7 | 35,6 | 44,3 | 73,5 | 28,7 | 28,2 | 65,9 |
| Curriculum skenario | 69,9 | 34,1 | 41,9 | — | — | 26,2 | 66,7 |
| **Metode akhir** | **71,3** | **40,0** | **47,0** | **74,1** | 24,8 | **32,9** | 65,8 |

- Per pasien di S2: 39 membaik, 17 memburuk (uji Wilcoxon, p < 0,001).
- S2 ET per jenis tumor: glioma 40,3 → 41,9, meningioma 43,3 → 51,8, metastasis 27,4 → 31,0.
- Relative drop ET di S2 turun dari 49,6% ke 43,9%.

Kontribusi tiap komponen (ablation, S2 ET):

| Varian | S2 ET | Keterangan |
|---|---|---|
| kontrol | 35,6 | |
| + bobot ET 3 | 38,4 | komponen yang paling berpengaruh |
| bobot 2 / 3 / 5 | 38,5 / 38,4 / 38,9 | hasil mirip; bobot besar menurunkan NCR (27,3 / 25,3 / 21,1) |
| + deep supervision | 39,1 | ET 4 sekuens tidak turun |
| + EMA | 38,2 | menaikkan skenario dengan T1c (65,9 → 66,8) |
| + distilasi fokus ET | 38,8 | tambahan kecil |
| gabungan (bobot 2 + distilasi + deep supervision + EMA) | **40,0** | metode akhir |
| loss per region + sampling per kelas (nnU-Net) | 35,4 sampai 36,6 | tidak membantu, NCR jatuh ke sekitar 18 |
| distilasi fitur bottleneck | 36,0 | tidak membantu |

Dua tambahan yang hanya bekerja saat inferensi, tanpa training ulang:

- **Kalibrasi ambang ET**: ambang ET untuk input tanpa T1c digeser, besarnya dipilih di data validasi. Pada model lama saja, S2 ET naik 35,6 → 38,2. Pada metode akhir, naik 40,0 → 40,6.
- **Test-time augmentation** (rata-rata 8 versi cermin): S2 ET tidak naik, tapi rata-rata ET tanpa T1c naik ke 33,9 dan dengan T1c naik ke 67,1.

## Yang perlu saya sampaikan dengan jujur

- **NCR di S2 turun** dari 28,7 ke 24,8. Sebagian voxel yang dulu ditebak NCR sekarang ditebak ET. TC (NCR + ET) tetap naik.
- **Kenaikan sebagian besar berasal dari model yang lebih berani menebak ET** saat T1c hilang. Buktinya, menggeser ambang ET di model lama saja sudah memberi 38,2. Metode bobot ini memasukkan koreksi itu ke dalam training, jadi tidak perlu tuning ambang.
- **Satu seed per run.** Selisih sekitar 4 poin jauh di atas variasi antar-run yang pernah saya lihat (0,3 sampai 1 poin). Tapi urutan antar varian yang selisihnya sekitar 1 poin belum pasti.
- **Saya mencoba sekitar 14 varian.** Supaya tidak memilih berdasarkan test, saya cek juga di validasi. Metode akhir juga yang terbaik di validasi (S2 ET 37,0).
- **Masih di bawah paper.** Paper dengan glioma saja dan 300 sampai 1000 epoch mencapai sekitar 45 sampai 48. Kita mencapai sekitar 42 untuk glioma dengan sekitar 59 epoch.
- **Biaya GPU** periode ini sekitar $18 (semua dari kredit gratis Modal).

## Pertanyaan untuk Mba Sabrina

1. Apakah turunnya NCR (28,7 → 24,8) masih bisa diterima, mengingat ET dan TC naik?
2. Kalibrasi ambang ET saat inferensi boleh dihitung sebagai bagian metode, atau cukup jadi analisis?
3. Sesuai saran Mba sebelumnya, apakah sekarang saatnya menerapkan metode ini ke model lain (RFNet, U-Net 3D) sebagai pembanding? Biayanya sekitar $1 per model.

## Rencana berikutnya

- Menerapkan metode akhir ke RFNet dan U-Net 3D.
- Kalau ada anggaran lebih: jadwal training lebih panjang dan guru terpisah yang dilatih penuh untuk distilasi (setup HAD-Net).

Rincian lengkap, termasuk semua tabel dan rujukan paper: `RISET_KURIKULUM_BOBOT_KELAS.md`. Hasil mentah tiap run: `web/curriculum/`.
