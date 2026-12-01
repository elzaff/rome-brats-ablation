# Update minggu ini (12 sampai 13 Oktober 2026)

Catatan ini untuk saya pakai saat menjelaskan ke Mba Sabrina. Isinya: apa yang saya kerjakan, bagaimana arsitektur M3AE bekerja, hasilnya, dan apa yang mau saya tanyakan.

## Ringkasnya

Minggu lalu Mba Sabrina meminta saya fokus ke satu model state of the art dan memperbaiki skenario 2 (T1c hilang). Saya memilih M3AE dan menjalankan kode resmi dari penulisnya, bukan versi ringkas yang saya tulis sendiri sebelumnya.

Hasilnya di luar dugaan. Dengan jadwal latih yang saya mampu bayar (30 epoch pretrain + 30 epoch fine-tune), kode resmi kalah dari versi ringkas saya di semua skenario. Selisih terbesar muncul tepat di skenario yang diminta: ET saat T1c hilang turun ke 15,6, sementara versi ringkas 35,9.

Saya juga mengecek metode yang lebih baru (UniME dari CVPR 2026 dan D3Seg dari Mei 2026). Di tabel paper mereka sendiri, keduanya hanya menambah 2 sampai 5 poin Dice ET dibanding M3AE saat T1c hilang.

## Konteks yang perlu diingat

- Data: BraTS 2023, 387 pasien campuran glioma (GLI), meningioma (MEN), dan metastasis (MET). Split 270 latih, 56 validasi, 61 uji. Pasien uji terdiri dari 18 glioma, 17 meningioma, dan 26 metastasis.
- Empat sekuens MRI: T1n, T1c (dengan kontras), T2w, T2f (FLAIR).
- Metrik: Dice per region. WT = seluruh tumor, TC = inti tumor, ET = bagian yang menyerap kontras, ditambah NCR dan ED.
- Skenario 2 = T1n + T2w + T2f tersedia, T1c hilang.
- Semua angka di dokumen ini dihitung pada 61 pasien uji yang sama, dengan fungsi metrik yang sama.

## Yang saya kerjakan, urut waktu

1. Saya menyalin kode resmi M3AE (github.com/ccarliu/m3ae) ke folder `third_party/m3ae/` dan menulis `m3ae_modal.py` untuk menjalankannya di GPU A100 lewat Modal. Data BraTS 2023 saya ubah ke format nama file BraTS 2018 karena kode resmi hanya membaca format itu. Label ET saya ubah dari 3 ke 4 (konvensi 2018).

2. Di kode resmi saya hanya mengubah empat hal, semuanya diberi komentar `# KP:`: lokasi data, lokasi checkpoint pretrain, file split (diganti split kita), dan satu baris import supaya jalan di Python 3.10. Kode aslinya ditulis untuk Python 3.6, dan Modal sudah tidak menyediakan versi itu.

3. Smoke test (latihan 2 sampai 3 epoch untuk mengecek alur) gagal tiga kali sebelum lolos. Penyebab terakhir ternyata bug di repo resmi: kalau fine-tune dijalankan dengan `--val 0`, kode memanggil fungsi `get_datasets_train` yang tidak ada di repo. Saya menghindarinya dengan menjalankan validasi resmi sekali di epoch terakhir.

4. Saya mengukur kecepatan sebelum memilih jadwal. Pretrain sekitar 100 detik per epoch, fine-tune sekitar 245 detik per epoch. Jadwal paper (600 + 300 epoch) akan memakan sekitar 44 jam GPU dan sekitar $150. Saya memilih 30 + 30 epoch. Nyatanya run itu makan 3,4 jam dan $11,38.

5. Run pertama berhenti di pretrain epoch 23 karena laptop saya kehabisan memori dan proses pengendalinya mati. Modal ikut membatalkan job-nya. Saya lalu memindahkan seluruh urutan (persiapan data, pretrain, fine-tune, evaluasi) ke satu fungsi yang berjalan di server, jadi laptop boleh mati. Karena kredit di akun pertama tinggal sedikit, saya memindahkan data ke akun Modal lain.

6. Run 30 + 30 selesai: pretrain 51 menit, fine-tune 2 jam 2 menit, evaluasi 15 kombinasi sekuens 32 menit.

7. Saya membaca dua paper terbaru (UniME, D3Seg) dan memeriksa repo kode UniME untuk memperkirakan biayanya.

8. Saya membandingkan kode resmi dengan versi ringkas baris per baris untuk mencari tahu kenapa versi ringkas lebih bagus. Satu dugaan saya uji langsung di checkpoint (detail di bagian "Kenapa versi ringkas lebih bagus").

9. Hasilnya saya tambahkan ke halaman `web/index3d.html`, termasuk rincian biaya.

## Arsitektur M3AE

M3AE (Liu dkk., AAAI 2023) melatih model dalam dua tahap. Tujuannya satu model yang tetap jalan berapa pun sekuens yang tersedia.

### Tahap 1: pretrain dengan masked autoencoder

```
4 sekuens MRI (potongan 128 x 128 x 128)
   |
   |  acak: 0 sampai 3 sekuens dibuang seluruhnya
   |  acak: 87,5% kubus kecil 16 x 16 x 16 ditutup
   v
3D U-Net  -->  rekonstruksi keempat sekuens yang utuh
```

Model belajar menebak sekuens dan bagian otak yang ditutup dari sisa yang terlihat. Dari sini model belajar hubungan antar sekuens, misalnya seperti apa T1c biasanya terlihat kalau T2f dan T2w diketahui.

Bagian yang ditutup tidak diisi nol. M3AE mengisinya dengan satu "gambar pengganti" yang ikut dipelajari selama pretrain (di kode namanya `limage`). Penulis menyebut bagian ini model inversion.

### Tahap 2: fine-tune untuk segmentasi

```
satu potongan latih
   |-- salinan A: sekuens dibuang acak, diisi gambar pengganti --+
   |-- salinan B: sekuens dibuang acak dengan pola lain ---------+
                                                                  v
                                  3D U-Net yang sama (bobot dari tahap 1)
                                                                  |
             peta ET, TC, WT  +  loss tambahan: fitur A dan B harus mirip
```

Satu potongan dipakai dua kali dengan pola sekuens hilang yang berbeda. Selain loss segmentasi biasa (Dice), ada loss yang memaksa fitur kedua salinan mirip. Penulis menyebutnya self-distillation: model belajar menghasilkan representasi yang sama walaupun sekuensnya berbeda. Ada juga deep supervision, yaitu loss tambahan di beberapa level decoder.

Saat inferensi, sekuens yang hilang diisi gambar pengganti, lalu model mengeluarkan tiga peta (ET, TC, WT). NCR dan ED saya turunkan dari situ: NCR = TC tanpa ET, ED = WT tanpa TC.

### Versi ringkas saya (pipeline3d.py)

Idenya sama, tapi saya tulis ulang dengan komponen yang lebih standar:

- Jaringan: DynUNet dari MONAI (U-Net residual ala nnU-Net, 5 level, kanal 32 sampai 320) dengan 8 kanal output, 4 untuk segmentasi dan 4 untuk rekonstruksi.
- Tahap 1: 2.000 iterasi rekonstruksi. Sekuens dibuang acak dan 50% kubus 16³ ditutup, lalu yang ditutup diisi nol.
- Tahap 2: 8.000 iterasi segmentasi. Dengan peluang 30% semua sekuens dipakai. Selebihnya dipilih salah satu dari 15 kombinasi secara acak.
- Self-distillation: model yang sama melihat input lengkap tanpa gradien dan jadi "guru" untuk input yang sekuensnya dibuang (KL per voxel).
- Potongan 96³, separuhnya berpusat di voxel tumor.

## Perbedaan setup yang terbukti dari kode

| Aspek | Versi ringkas | Kode resmi (30 + 30) |
|---|---|---|
| Potongan latih unik saat fine-tune | sekitar 16.000 (8.000 iterasi x 2) | sekitar 8.100 (30 epoch x 270 pasien) |
| Cara memilih potongan | 50% berpusat di tumor | acak di dalam kotak otak |
| Ukuran jaringan | 5 level, kanal 32 sampai 320 | 4 level, kanal 16 sampai 128 |
| Normalisasi intensitas | z-score per sekuens | min-max |
| Pengisi sekuens hilang | nol | gambar pengganti hasil pretrain |
| Ukuran potongan | 96³ | 128³ |

Di kode resmi, "batch 2" berisi potongan yang sama yang diduplikasi dengan dua pola sekuens hilang. Karena itu, potongan berbeda yang dilihat model hanya satu per iterasi.

## Hasil

Dice dalam persen, 61 pasien uji.

| Model | 4 sekuens ET | 4 sekuens TC | 4 sekuens WT | Skenario 2 ET | Skenario 2 TC | Skenario 2 WT |
|---|---|---|---|---|---|---|
| U-Net 3D tanpa modality dropout | 71,0 | 73,7 | 80,1 | 6,3 | 18,2 | 69,1 |
| M3AE versi ringkas | 71,9 | 72,9 | 79,0 | 35,9 | 44,3 | 73,2 |
| RFNet versi ringkas | 69,2 | 71,8 | 77,6 | 36,6 | 44,9 | 70,9 |
| M3AE kode resmi (30 + 30) | 67,2 | 68,0 | 77,4 | 15,6 | 30,8 | 68,3 |

Kalau dirata-rata di 7 kombinasi yang tidak memuat T1c, ET versi ringkas 27,8 dan kode resmi 13,3.

Pada 18 pasien glioma, dengan 4 sekuens lengkap kode resmi hampir menyamai versi ringkas (ET 75,6 vs 77,5). Di 7 kombinasi tanpa T1c, rata-rata ET kode resmi jatuh ke 15,7, sedangkan versi ringkas 33,7.

Baris pertama tabel saya taruh sebagai pembanding: tanpa modality dropout, ET di skenario 2 hanya 6,3. Semua metode yang dilatih dengan sekuens hilang menaikkannya, tapi tidak ada yang mendekati angka dengan T1c.

## Kenapa versi ringkas lebih bagus

Dugaan pertama saya ternyata salah. Gambar pengganti di M3AE diinisialisasi dengan noise acak. Saya kira dengan pretrain cuma 30 epoch, sekuens yang hilang akan diisi noise. Saya membuka checkpoint-nya dan mengukur gambar pengganti itu: nilainya hampir konstan di sekitar 0 untuk keempat sekuens (simpangan baku 0,0065). Jadi isinya praktis sama dengan isi nol di versi ringkas, dan itu bukan penyebabnya.

Yang tersisa adalah perbedaan setup di tabel di atas. Versi ringkas melihat sekitar dua kali lebih banyak potongan, separuhnya berisi tumor, dengan jaringan yang lebih besar. Normalisasi min-max di kode resmi juga menyempitkan kontras jaringan otak. Contohnya, satu volume T1c yang saya ukur punya rata-rata 0,13 dan simpangan 0,06 di dalam otak, dari rentang 0 sampai 1.

Kode resmi dirancang untuk jadwal panjang (paper: 600 epoch pretrain + 300 epoch fine-tune, di BraTS 2018 yang isinya glioma saja). Jadwal saya 20 kali lebih pendek untuk pretrain dan 10 kali lebih pendek untuk fine-tune, jadi model belum sempat belajar kombinasi yang sulit. Itu cocok dengan polanya: dengan 4 sekuens selisihnya kecil, tanpa T1c selisihnya besar.

Saya belum tahu faktor mana yang paling berpengaruh. Untuk memastikannya perlu ablation, misalnya kode resmi dengan normalisasi z-score, atau kode resmi dengan jadwal lebih panjang.

## Metode yang lebih baru

| Paper | Kode | ET rata-rata 7 kombinasi tanpa T1c | M3AE di tabel yang sama |
|---|---|---|---|
| UniME (CVPR 2026) | tersedia | 61,8 | 59,6 |
| D3Seg (arXiv, Mei 2026) | tidak saya temukan | 64,1 | 59,5 |

Kedua paper menjalankan ulang M3AE pada split mereka sendiri (BraTS 2023 glioma, 70/10/20), jadi angkanya hanya bisa dibandingkan di dalam tabel yang sama, tidak dengan angka saya. Kalau T1c tersedia, ET M3AE di tabel UniME ada di kisaran 84 sampai 86, dan UniME 87 sampai 88.

UniME belum saya jalankan. Encoder-nya ViT 3D yang besar dan butuh 600 + 600 epoch. Perkiraan saya $70 sampai $120, belum diukur. Kalau dipendekkan ke 30 + 30 epoch, ViT-nya kemungkinan kurang terlatih dan hasilnya tidak mewakili paper.

## Yang perlu saya sampaikan dengan jujur

- Satu seed per model. Selisih 1 sampai 2 poin antar model ringkas masih bisa berupa noise. Selisih ET sekitar 20 poin antara kode resmi dan versi ringkas di skenario 2 jauh di atas itu.
- Kode resmi saya jalankan dengan jadwal 10 sampai 20 kali lebih pendek dari paper. Hasil ini menunjukkan perilaku M3AE resmi dengan anggaran terbatas, bukan performa terbaiknya.
- Model dievaluasi di checkpoint terakhir, sementara paper memakai checkpoint terbaik di validasi.
- Data saya campuran tiga jenis tumor. Paper M3AE, UniME, dan D3Seg hanya memakai glioma.
- Biaya Modal untuk seluruh eksperimen M3AE resmi minggu ini sekitar $18, termasuk smoke test dan run yang gagal. Total proyek 3D sejauh ini sekitar $28.

## Rencana berikutnya

Pilihan yang saya usulkan: membuat metode yang menyasar T1c hilang secara langsung, dibangun di atas versi ringkas terbaik (M3AE atau RFNet). Misalnya guru yang melihat T1c mengajari murid yang tidak melihat T1c, atau bobot loss yang lebih besar untuk ET. Satu run sekitar $1 sampai $3.

Pilihan lain: menjalankan kode resmi lebih lama (100 + 100 epoch, sekitar $45) untuk membuktikan bahwa kekalahannya karena kurang latihan.

## Pertanyaan untuk Mba Sabrina

1. Untuk laporan, apakah cukup menulis bahwa kode resmi M3AE dengan jadwal pendek kalah dari implementasi ringkas, dengan analisis penyebab di atas? Atau perlu run panjang untuk membuktikannya?
2. Apakah saya lanjut ke metode yang menyasar T1c hilang, atau tetap mereproduksi satu metode SOTA sampai angkanya mendekati paper?
3. Apakah ada anggaran GPU lain yang bisa saya pakai kalau perlu run panjang?

## File terkait

- `third_party/m3ae/`: kode resmi M3AE dengan perubahan bertanda `# KP:`
- `m3ae_modal.py`: menjalankan persiapan data, pretrain, fine-tune, dan evaluasi di Modal
- `web/m3ae_official__hemat30.json`: hasil lengkap per kombinasi, per jenis tumor, dan per pasien
- `web/index3d.html`: halaman hasil (jalankan `python -m http.server -d web`, lalu buka `/index3d.html`)
- `pipeline3d.py`: versi ringkas dan 8 model pembanding
