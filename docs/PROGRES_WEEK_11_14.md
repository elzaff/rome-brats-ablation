# Progres Week 11–14: segmentasi tumor otak tanpa T1c

[Laporan Word lengkap](../weeks/reports/Update_Topik1_Week11-14.docx) · [Kode dan data validasi](../README.md#hasil-dan-kode-eksperimen) · [Sumber grafik](../weeks/reports/figures/manifest.json)

**Hasil utama.** Pada 56 pasien validasi, Dice ET decoder acuan mencapai 49,85% dengan satu orientasi dan 51,03% dengan delapan orientasi. Biaya tambahannya adalah tujuh inferensi per volume. Proporsi lesi kecil yang terdeteksi tidak bertambah. Angka ini belum menjawab bagaimana model bekerja pada 61 pasien uji.

| Bagian | Pertanyaan | Unduh |
| :-- | :-- | :-- |
| [Week 11](#week-11-segmentasi-tumor-saat-t1c-tidak-tersedia) | Apa yang berubah saat model menerima T1c sintetis? | [Word](../weeks/week11_rome_brats_v3/reports/Update_Topik1_Week11.docx) |
| [Week 12](#week-12-pelatihan-ulang-decoder-dan-uji-tiga-seed) | Apa pengaruh penalti NCR dan penggabungan prediksi tiga decoder? | [Word](../weeks/week12_decoder/reports/Update_Topik1_Week12.docx) |
| [Week 13](#week-13-pembobotan-voxel-et-yang-sulit-dikenali) | Apakah pembobotan voxel sulit lebih baik daripada pelatihan biasa? | [Word](../weeks/week13_hard_et/reports/Update_Topik1_Week13.docx) |
| [Week 14](#week-14-pemilihan-lesi-dan-augmentasi-saat-inferensi) | Apakah TTA dan pemilihan lesi membantu mendeteksi tumor kecil? | [Word](../weeks/week14_lesions_tta/reports/Update_Topik1_Week14.docx) |

**Cara membaca angka.** Satu pasien tetap satu unit analisis meskipun model dijalankan pada tiga seed. Simpangan baku antarpercobaan dan interval kepercayaan (IK) antarpasien menjawab pertanyaan berbeda. Semua selisih Dice dihitung dari skor sebelum pembulatan. Interval bootstrap di sini bersifat eksploratif, bukan hasil uji Wilcoxon pada kohort uji.

## Week 11: Segmentasi tumor saat T1c tidak tersedia

### Ringkasan

Tanpa citra T1c asli, seberapa baik model mengenali bagian tumor yang menyerap kontras (enhancing tumor atau ET)? Pada 56 pasien validasi, Dice ET naik dari 44,39% pada V2.5 menjadi 48,68% pada V3. Namun, Dice inti nekrotik (NCR) turun 4,03 poin persentase.

### Rancangan percobaan

Pembagian data BraTS 2023 tetap sama: 270 pasien untuk pelatihan, 56 untuk validasi, dan 61 untuk pengujian. Laporan ini hanya membahas data validasi. Pada skenario lengkap, model menerima T1n, T1c, T2w, dan T2f. Pada skenario S2, model hanya menerima T1n, T2w, dan T2f.

Generator dilatih kembali selama 4.000 iterasi dengan potongan citra berukuran 128³ voxel. Generator memperkirakan citra T1c beserta ketidakpastiannya. Selain galat intensitas dan struktur citra, fungsi kerugian memperhitungkan perbedaan fitur dan prediksi model segmentasi acuan. Bobot model acuan tidak berubah selama pelatihan.

### Apakah T1c sintetis membantu model acuan?

**Tabel 1. Evaluasi generator pada skenario S2 sebelum dan sesudah pelatihan lanjutan.**

| Metrik | Sebelum | Sesudah | Selisih |
| :-- | --: | --: | --: |
| Dice ET (%) | 36,63 | 41,66 | +5,03 |
| Dice NCR (%) | 22,35 | 25,92 | +3,57 |
| Dice inti tumor, TC (%) | 41,72 | 47,50 | +5,78 |
| MAE seluruh otak | 0,436 | 0,417 | −0,019 |
| MAE di dalam ET | 1,485 | 1,554 | +0,068 |

*Dice mengukur tumpang tindih prediksi dengan anotasi. Selisih Dice disajikan dalam poin persentase. MAE adalah rerata galat absolut intensitas ternormalisasi. Nilai MAE yang lebih kecil lebih baik.*

Dice ET model acuan naik 5,03 poin, meskipun galat intensitas di dalam ET justru meningkat dari 1,485 menjadi 1,554. Hasil ini mendukung penggunaan generator untuk tugas segmentasi, tetapi tidak membuktikan bahwa citra sintetis dapat menggantikan T1c asli untuk diagnosis.

### Bagaimana V3 menggabungkan citra asli dan sintetis?

V3 memproses sekuens asli dan citra sintetis melalui dua cabang. Saat kedua cabang bertukar fitur, model memperhitungkan ketidakpastian citra sintetis. Informasi posisi tiga dimensi dikodekan dengan RoPE. Bobot setiap cabang ditentukan per voxel dan per kelas jaringan.

Pelatihan V3 berlangsung selama 16.000 iterasi pada ukuran 96³ voxel dan 8.000 iterasi pada 128³ voxel. Sebagai pembanding, V2.5 menjalani 12.000 dan 4.000 iterasi. Keduanya memakai seed 0. Dice dihitung sebelum pascapemrosesan dan hanya untuk pasien yang memiliki anotasi wilayah terkait.

### Hasil validasi segmentasi

**Tabel 2. Dice pada skenario S2 dan skor gabungan untuk pemilihan model (%).**

| Model | ET | NCR | TC | WT | Gabungan |
| :-- | --: | --: | --: | --: | --: |
| V2.5 · 128³ | 44,39 | 34,05 | 51,95 | 72,15 | 43,97 |
| V3 · 96³ | 46,15 | 29,94 | 52,76 | 73,06 | 44,71 |
| V3 · 128³ | 48,68 | 30,02 | 56,02 | 75,84 | 46,98 |

*TC mencakup ET dan NCR. WT mencakup seluruh tumor. Skor gabungan = 0,70 × ET + 0,15 × NCR + 0,15 × TC. Skenario S2 berbeda dari tahap kedua pelatihan.*

![Dice ET tanpa T1c lebih rendah daripada dengan empat sekuens pada semua model.](../weeks/reports/figures/week11.png)

*Gambar 1. Rerata Dice ET pada 56 pasien, seed 0. Lingkaran menandai S2, persegi menandai masukan lengkap. Garis menghubungkan kedua skor tiap model dan tidak menunjukkan interval kepercayaan.*

Pada S2, Dice ET V3 lebih tinggi 4,29 poin daripada V2.5. Dengan empat sekuens, selisihnya hanya −0,15 poin. Kenaikan pada S2 belum dapat dikaitkan dengan satu komponen V3 karena arsitektur, generator, dan jumlah iterasi berubah bersamaan.

### Validasi V3n: seberapa jauh skor NCR pulih?

V3n berawal dari bobot V3 pada tahap 96³. Pada tahap 128³, bobot NCR naik dari 2,0 menjadi 2,4, bobot ET turun dari 1,50 menjadi 1,45, dan regularisasi NCR diaktifkan. Pada S2, Dice NCR naik dari 30,02% menjadi 31,25%, tetapi Dice ET turun dari 48,68% menjadi 48,47%. Pengaruh tiap perubahan belum dapat dipisahkan. Karena fokus percobaan berikutnya adalah ET, V3 tetap menjadi acuan.

*Sumber: web/week11/ (generator, V3, V3n dan validation_seed0.csv) serta val_gate pada web/week10/romebrats__V25__128__seed0.json. Selisih dihitung sebelum pembulatan.*

## Week 12: Pelatihan ulang decoder dan uji tiga seed

### Apakah penalti tambahan membantu mengenali inti nekrotik?

Pada Week 11, tiga pengaturan berubah bersamaan. Untuk memisahkan pengaruh penalti inti nekrotik (NCR), dua salinan decoder V3 dilatih dengan data yang sama. Hanya bobot penalti Dice regional untuk NCR yang berbeda: 0 pada kontrol dan 1 pada varian perlakuan.

### Uji pendahuluan pada inti tumor

Dua modul kecil diuji lebih dahulu untuk membedakan ET dari NCR di dalam inti tumor hasil prediksi V3. Modul pertama menilai tiap voxel. Modul kedua juga memakai rerata fitur di sekitar voxel (5 × 5 × 5). Dari 24 pasien latih yang dipilih, 21 memiliki voxel yang memenuhi syarat. Setiap modul dilatih selama 300 iterasi dengan 86.016 sampel voxel dari 21 pasien tersebut.

**Tabel 1. Dice validasi (%) setelah penggantian label di dalam inti tumor.**

| Modul | Parameter baru | ET | NCR |
| :-- | --: | --: | --: |
| V3 tanpa modul | 0 | 48,67 | 30,00 |
| Per voxel | 49 | 49,78 | 24,45 |
| Dengan konteks spasial | 81 | 49,53 | 25,07 |

Kedua modul meningkatkan Dice ET, tetapi Dice NCR turun sekitar lima poin. Pelatihan decoder selanjutnya memakai V3 tanpa kedua modul.

### Perbandingan dua decoder

Encoder dan generator tetap dibekukan. Sebanyak 6.835.048 parameter decoder diperbarui selama 1.200 langkah dengan AdamW. Kedua varian memakai seed 12, dua potongan MRI berukuran 96³ voxel per langkah, serta urutan potongan dan augmentasi yang sama. Seluruh 270 pasien latih terwakili.

**Tabel 2. Rerata Dice (%) sebelum pascapemrosesan pada volume MRI utuh, skenario S2.**

| Model | ET | NCR | TC | WT |
| :-- | --: | --: | --: | --: |
| V3 awal | 48,67 | 30,00 | 56,01 | 75,84 |
| Kontrol | 50,05 | 31,54 | 57,26 | 77,32 |
| Penalti NCR | 49,83 | 31,57 | 57,25 | 77,31 |

*ET, TC, dan WT dihitung pada 56 pasien. NCR hanya dihitung pada 38 pasien yang memiliki anotasi NCR. TC = inti tumor, WT = seluruh tumor.*

Dibandingkan kontrol, penalti tambahan hanya mengubah Dice NCR sebesar +0,03 poin persentase (IK 95%: −0,43 hingga +0,46). Dice ET justru turun 0,22 poin (IK 95%: −0,34 hingga −0,11). Atas dasar hasil ini, hanya pelatihan decoder kontrol yang diulang.

### Seberapa konsisten hasil decoder kontrol?

Selain pelatihan dengan seed 12, dua pengulangan memakai seed 13 dan 14. Ketiganya berawal dari bobot V3 seed 0 yang sama. Perbandingan ini mengukur variasi akibat pelatihan ulang decoder, bukan variasi akibat melatih seluruh model dari awal.

**Tabel 3. Rerata Dice validasi (%) setiap decoder dan gabungan prediksinya.**

| Model | ET | NCR | TC | WT |
| :-- | --: | --: | --: | --: |
| Seed 12 | 50,05 | 31,54 | 57,26 | 77,32 |
| Seed 13 | 49,95 | 31,17 | 57,12 | 76,86 |
| Seed 14 | 49,56 | 31,13 | 56,83 | 76,91 |
| Rerata tiga seed | 49,85 | 31,28 | 57,07 | 77,03 |
| Prediksi gabungan | 49,91 | 31,26 | 57,12 | 77,07 |

*Rerata tiga seed dihitung dari tiga skor Dice. Untuk prediksi gabungan, logit ketiga decoder dirata-ratakan pada tiap voxel sebelum model memilih kelas dengan nilai tertinggi.*

Rentang Dice ET ketiga decoder adalah 49,56–50,05%. Simpangan bakunya 0,26 poin persentase. Ketiganya melampaui hasil evaluasi ulang V3 (48,67%). Acuan ini dihitung dalam alur evaluasi decoder, terpisah dari angka 48,68% pada Week 11.

### Pengaruh penggabungan prediksi

![Penalti NCR menurunkan Dice ET pada seed 12. Interval rerata tiga seed kontrol terhadap V3 melintasi nol.](../weeks/reports/figures/week12.png)

*Gambar 1. Titik menunjukkan rerata selisih Dice ET, garis menunjukkan IK 95% dari 5.000 sampel bootstrap berpasangan atas 56 pasien. Garis putus-putus menandai selisih nol. Kontrol 12 merujuk pada seed 12.*

Prediksi gabungan unggul 0,06 poin atas rerata tiga seed, tetapi tertinggal 0,14 poin dari seed 12. Interval kepercayaan untuk selisih terhadap seed 12 mencakup nol. Meski rerata kontrol lebih tinggi 1,18 poin daripada V3, respons tiap pasien berbeda: 25 membaik, 28 menurun, dan 3 tetap.

Ketiga decoder disimpan secara terpisah agar pengaruh pelatihan lanjutan dapat diukur pada tiap seed tanpa memilih satu hasil terbaik.

*Sumber: web/week12/v3_light_heads.json, decoder_ablation.json dan decoder_ensemble.json. Untuk perbandingan tiga seed, skor dirata-ratakan per pasien sebelum bootstrap.*

## Week 13: Pembobotan voxel ET yang sulit dikenali

### Apakah model terbantu jika kesalahan terbesar diberi bobot tambahan?

Pada Week 12, rerata Dice bagian tumor yang menyerap kontras (ET) mencapai 49,85% tanpa T1c. Pelatihan lanjutan menguji apakah penambahan bobot pada voxel dengan galat terbesar dapat meningkatkan Dice ET.

### Dua perlakuan dari bobot awal yang sama

Setiap decoder kontrol dari Week 12 disalin dua kali. Salinan pertama melanjutkan pelatihan tanpa penalti tambahan. Salinan kedua memakai Hard ET. Untuk tiap seed, kedua salinan menerima potongan MRI dan augmentasi yang sama. Dengan rancangan ini, pengaruh Hard ET dapat dibedakan dari pengaruh penambahan langkah pelatihan.

**Tabel 1. Pengaturan pelatihan per seed. Kedua varian memakai bobot awal yang sama untuk setiap pasangan.**

| Pengaturan | Kontrol lanjutan | Hard ET |
| :-- | --: | --: |
| Seed decoder awal | 12, 13, 14 | 12, 13, 14 |
| Langkah per seed | 4.000 | 4.000 |
| Potongan per langkah | 2 × 128³ voxel | 2 × 128³ voxel |
| Parameter yang dilatih | 6.835.048 | 6.835.048 |
| Bobot penalti Hard ET | 0 | 0,05 |

Enam pelatihan mencakup 24.000 langkah pembaruan decoder. Optimizer AdamW menggunakan laju belajar awal 1,5 × 10⁻⁵ dan akhir 1,5 × 10⁻⁶. Bobot encoder dan generator tidak berubah.

### Cara memilih voxel yang sulit

Untuk setiap potongan MRI, model membedakan ET dari semua kelas lain. Voxel dibagi menurut anotasi acuan: ET dan bukan ET. Dari setiap kelompok, paling banyak 4.096 voxel dengan galat terbesar dipilih untuk menghitung penalti tambahan.

Pemisahan tersebut memberi ruang bagi dua jenis kesalahan: bagian ET yang terlewat dan jaringan lain yang keliru ditandai sebagai ET. Tanpa pemisahan, kelompok bukan ET yang jauh lebih besar dapat mendominasi daftar voxel terpilih.

### Cara membaca hasil

Perbandingan utama adalah Hard ET terhadap kontrol lanjutan pada langkah ke-4.000. Perbandingan terhadap decoder awal menjawab pertanyaan lain: apakah salah satu cara melanjutkan pelatihan lebih baik daripada berhenti pada hasil Week 12?

### Hasil validasi tanpa T1c

**Tabel 2. Dice ET (%) pada 56 pasien. Kolom terakhir menunjukkan selisih dalam poin persentase.**

| Seed | Awal | Kontrol | Hard ET | Hard ET − kontrol |
| :-- | --: | --: | --: | --: |
| 12 | 50,05 | 49,65 | 49,58 | −0,07 |
| 13 | 49,95 | 49,53 | 49,45 | −0,08 |
| 14 | 49,56 | 49,60 | 49,43 | −0,17 |
| Rerata | 49,85 | 49,59 | 49,49 | −0,11 |

*Selisih dihitung sebelum pembulatan. “Awal” adalah decoder Week 12 untuk seed terkait.*

Pada ketiga seed, Dice ET setelah Hard ET sedikit lebih rendah daripada kontrol lanjutan. Jika skor tiga seed dirata-ratakan per pasien, 22 pasien membaik, 30 menurun, dan 4 tidak berubah dibandingkan kontrol.

![Rerata Dice ET Hard ET lebih rendah daripada kontrol dan model awal. Seluruh interval mencakup nol.](../weeks/reports/figures/week13.png)

*Gambar 1. Titik menunjukkan rerata selisih Dice ET, garis menunjukkan IK 95% dari 5.000 sampel bootstrap berpasangan atas 56 pasien. Garis putus-putus menandai selisih nol.*

Selisih Hard ET terhadap kontrol sebesar −0,11 poin persentase. Interval kepercayaan mencakup nol sehingga arah pengaruh Hard ET belum dapat dipastikan. Dibandingkan decoder awal, rerata kedua varian juga lebih rendah.

### Apakah wilayah tumor lain membaik?

**Tabel 3. Rerata Dice (%) tiga seed sebelum pascapemrosesan.**

| Model | ET | NCR | TC | WT |
| :-- | --: | --: | --: | --: |
| Decoder awal | 49,85 | 31,28 | 57,07 | 77,03 |
| Kontrol lanjutan | 49,59 | 30,16 | 57,29 | 76,78 |
| Hard ET | 49,49 | 30,12 | 57,01 | 76,80 |

*ET, TC, dan WT dihitung pada 56 pasien. NCR hanya dihitung pada 38 pasien yang memiliki anotasi NCR. TC = inti tumor, WT = seluruh tumor.*

Kontrol lanjutan mencatat Dice TC tertinggi, tetapi Dice NCR dan WT tetap lebih rendah daripada decoder awal. Karena Hard ET tidak memperbaiki rerata Dice ET, eksperimen berikutnya kembali memakai decoder Week 12 sebagai pembanding.

*Sumber: web/week13/hard_et.json dan hard_et_seed12.json hingga hard_et_seed14.json. Unit bootstrap adalah pasien, bukan pasangan pasien dan seed.*

## Week 14: Pemilihan lesi dan augmentasi saat inferensi

### Bagaimana memberi peluang yang sama kepada lesi kecil?

Jika pusat potongan MRI dipilih secara acak dari semua voxel ET, lesi besar lebih sering terpilih karena memuat lebih banyak voxel. Percobaan ini menguji dua perubahan secara terpisah: cara memilih pusat potongan saat pelatihan dan cara menggabungkan prediksi saat inferensi.

### Pemilihan pusat potongan saat pelatihan

Acuannya ialah tiga decoder Week 12 dengan peluang 10% untuk memilih pusat potongan dari ET. Dua skema baru menaikkan peluang ini menjadi 35%. Skema per voxel memilih langsung dari semua voxel ET. Skema per lesi memilih satu lesi secara seragam dalam pasien yang sama, lalu memilih satu voxel di dalam lesi itu.

Setiap lesi merupakan kelompok voxel ET yang tersambung menurut 26 arah ketetanggaan. Kedua skema baru berawal dari V3 seed 0, bukan hasil Hard ET. Masing-masing memakai seed 12, 13, dan 14, dengan 1.200 langkah per seed dan dua potongan 96³ voxel per langkah. Totalnya 7.200 langkah pelatihan baru.

### Delapan orientasi untuk setiap decoder

Saat inferensi, setiap volume diproses dalam orientasi asli dan tujuh kombinasi pencerminan pada tiga sumbu. Setelah dikembalikan ke orientasi asli, logit dari delapan prediksi dirata-ratakan sebelum penentuan kelas. Teknik ini disebut test-time augmentation (TTA). Satu decoder menjalankan delapan inferensi, tanpa pelatihan tambahan.

**Tabel 1. Rerata Dice (%) dari tiga seed pada volume validasi sebelum pascapemrosesan.**

| Model | ET | NCR | TC | WT |
| :-- | --: | --: | --: | --: |
| Acuan 10% | 49,85 | 31,28 | 57,07 | 77,03 |
| Voxel 35% | 49,78 | 31,20 | 57,04 | 76,99 |
| Lesi 35% | 49,84 | 31,31 | 57,10 | 77,12 |
| Acuan + TTA | 51,03 | 31,63 | 58,18 | 77,65 |
| Voxel + TTA | 50,97 | 31,59 | 58,16 | 77,63 |
| Lesi + TTA | 50,98 | 31,67 | 58,16 | 77,72 |

*ET, TC, dan WT dihitung pada 56 pasien. NCR hanya dihitung pada 38 pasien yang memiliki anotasi NCR. TC = inti tumor, WT = seluruh tumor.*

Tanpa TTA, pemilihan per lesi unggul 0,06 poin persentase atas pemilihan per voxel (IK 95%: −0,06 hingga +0,22). Keduanya belum melampaui acuan. Kenaikan terbesar tampak setelah penggunaan TTA.

### Perubahan Dice ET pada setiap seed

**Tabel 2. Dice ET (%) decoder acuan pada 56 pasien, sebelum dan sesudah TTA.**

| Seed | Tanpa TTA | Dengan TTA | Selisih (poin) |
| :-- | --: | --: | --: |
| 12 | 50,05 | 51,22 | +1,17 |
| 13 | 49,95 | 51,00 | +1,05 |
| 14 | 49,56 | 50,87 | +1,31 |
| Rerata | 49,85 | 51,03 | +1,18 |

TTA menaikkan Dice ET acuan dari 49,85% menjadi 51,03%. Setelah skor tiga seed dirata-ratakan per pasien, 38 pasien membaik, 15 menurun, dan 3 tidak berubah.

![TTA meningkatkan Dice ET pada ketiga skema. Selisih antara pemilihan lesi dan pemilihan voxel mendekati nol.](../weeks/reports/figures/week14.png)

*Gambar 1. Dua baris pertama membandingkan skema tanpa TTA. Tiga baris terakhir membandingkan setiap skema dengan dan tanpa TTA. Titik menunjukkan rerata selisih Dice ET, garis menunjukkan IK 95% dari 5.000 sampel bootstrap berpasangan atas 56 pasien. Garis putus-putus menandai selisih nol.*

### Apakah lebih banyak lesi kecil terdeteksi?

Anotasi validasi memuat 187 lesi ET berukuran paling banyak 1.000 voxel. Lesi dihitung terdeteksi jika prediksi ET mencakup sedikitnya 10% voxel lesi. Ukuran ini berbeda dari Dice yang menilai tumpang tindih seluruh wilayah ET.

**Tabel 3. Persentase lesi ET kecil yang terdeteksi, dirata-ratakan atas tiga seed.**

| Skema | Tanpa TTA | Dengan TTA |
| :-- | --: | --: |
| Acuan | 19,43 | 19,25 |
| Per voxel | 19,43 | 19,25 |
| Per lesi | 19,96 | 19,43 |

Pada decoder acuan, TTA menurunkan rerata voxel positif palsu per pasien dari 7.355 menjadi 7.163. Namun, deteksi lesi kecil turun dari 19,43% menjadi 19,25%. Acuan dengan TTA layak dipilih jika prioritasnya Dice ET dan tersedia waktu untuk delapan inferensi. Manfaat pada data uji belum diketahui.

*Sumber: web/week14/lesions_tta.json dan lesions_tta_seed12.json hingga lesions_tta_seed14.json. Selisih dihitung sebelum pembulatan.*

## Perangkat penyusunan laporan

T. Kassis, V. Agarwal, Y. He, D. Patel, dan A. M. Brueckner, “Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents,” arXiv:2609.00065, 2026. https://doi.org/10.48550/arXiv.2609.00065
