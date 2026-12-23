# Week 11 — RoME-BraTS V3 dan V3n

**Pertanyaan:** apakah penambahan bobot pada inti nekrotik (NCR) memperbaiki segmentasi saat T1c tidak tersedia tanpa menurunkan Dice pada bagian tumor yang menyerap kontras (ET)?

Pada seed 0, **Dice NCR naik 1,23 poin persentase, tetapi Dice ET turun 0,21 poin** dari V3 ke V3n. Skor gabungan hanya naik 0,02 poin. Satu seed belum cukup untuk menyimpulkan bahwa V3n lebih baik.

## Hasil validasi

Sebanyak 270 pasien digunakan untuk pelatihan dan 56 untuk validasi. Tabel ini tidak menggunakan 61 pasien uji. Skenario S2 memakai T1n, T2w, dan T2f; Full menambahkan T1c. Nilai Dice dalam persen, tanpa pascaproses. Rata-rata per region mengecualikan pasien tanpa anotasi region tersebut.

| Model (seed 0) | S2 ET | S2 NCR | S2 TC | Full ET | Skor gabungan |
| :-- | --: | --: | --: | --: | --: |
| V2.5 | 44,39 | 34,05 | 51,95 | 79,16 | 43,97 |
| V3 | 48,68 | 30,02 | 56,02 | 79,01 | 46,98 |
| V3n | 48,47 | 31,25 | 55,91 | 79,09 | 47,00 |

Skor gabungan = 0,70 × S2 ET + 0,15 × S2 NCR + 0,15 × S2 TC. Dengan dua sekuens, perubahan Dice ET bergantung pada input: −2,61 poin untuk T1n + T2f, tetapi +0,60 poin untuk T2w + T2f. V2.5 memakai 16.000 iterasi, sedangkan V3 dan V3n memakai 24.000. Perbandingan dengan V2.5 tidak mengisolasi pengaruh arsitektur.

## Konfigurasi pelatihan

- **Pseudo-T1c:** setelah 4.000 iterasi, Dice ET model guru pada S2 naik dari 36,63% menjadi 41,66%. Kedua model memakai checkpoint ini. Galat absolut rata-rata di area ET justru naik dari 1,485 menjadi 1,554.
- **V3:** 16.000 iterasi pada patch 96³, lalu 8.000 pada 128³. Tahap akhir menggunakan bobot NCR 2,0 dan ET 1,5.
- **V3n:** memakai checkpoint 96³ yang sama. Pada 128³, bobot NCR menjadi 2,4, bobot ET menjadi 1,45, dan `--ncr-reg-w` menjadi 1,0. Karena tiga parameter berubah, selisih skor tidak bisa dikaitkan dengan satu parameter saja.

V3n melanjutkan pelatihan dari iterasi 4.000 setelah kehabisan memori GPU. Checkpoint lama memuat bobot dan optimizer tetapi tidak menyimpan status generator acak. Sisa pelatihan memakai seed sampling 5.000 dan batas VRAM 70%. Urutan sampel berbeda dari pelatihan tanpa jeda. Nilai waktu tahap pertama yang nol di JSON menandakan pemakaian ulang checkpoint, bukan durasi pelatihan.

## Artefak

- [Model dan pengolahan data](../../src/v3_core.py) · [Pelatihan dan validasi](../../src/train_v3_local.py)
- [Pseudo-T1c](../../web/week11/pseudo_t1c_task_v3.json) · [V2.5](../../web/week10/romebrats__V25__128__seed0.json) · [V3](../../web/week11/romebrats_V3__seed0.json) · [V3n](../../web/week11/romebrats_V3n__seed0.json)
- [Perbandingan validasi (CSV, skala 0–1)](../../web/week11/validation_seed0.csv). Nama checkpoint di JSON memakai jalur relatif. Bobot model dan volume MRI tidak disertakan.
