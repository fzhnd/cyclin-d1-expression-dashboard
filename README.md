# Prediksi Ekspresi Cyclin D1 pada Kanker Serviks

## Masalah
Ekspresi Cyclin D1 diukur lewat pewarnaan jaringan (skor IRS). Penelitian ingin tahu apakah
ekspresinya berkaitan dengan infeksi HPV 16 dan mutasi onkogen E6/E7.

## Tujuan
Mengelompokkan ekspresi Cyclin D1 menjadi lemah (IRS 1) atau kuat (IRS 2) dari persentase HPV,
kategorinya, status mutasi, dan jenis mutasi.

## Data
31 pasien (20 lemah, 11 kuat). Sumber: Figshare, DOI 10.6084/m9.figshare.21786644.

## Cara
1. Kode ulang fitur. Jenis mutasi di-one-hot, fitur angka distandarkan **di dalam** pipeline
   sehingga hanya belajar dari data latih.
2. Evaluasi dengan 5-fold stratified yang diulang 20 kali, lalu leave-one-out untuk confusion matrix.
3. Bandingkan 7 model, termasuk pembanding sederhana (menebak kelas terbanyak dan satu ambang HPV%).
4. Model dipakai: Logistic Regression dengan bobot kelas seimbang.

## Hasil
| Model | Akurasi | Sensitivitas | Spesifisitas | AUC |
|---|---|---|---|---|
| Tebak kelas terbanyak | 64,8% | 0% | 100% | 0,500 |
| Hanya mutasi | 57,9% | 21,3% | 78,2% | 0,619 |
| Satu ambang HPV% | 95,1% | 95,2% | 95,0% | 0,951 |
| Logistic Regression, HPV% saja | 93,4% | 100% | 89,8% | 0,969 |
| **Logistic Regression, 4 fitur** | **96,8%** | 100% | 95,0% | 0,964 |
| SVC, 4 fitur | 96,8% | 100% | 95,0% | 0,960 |
| Random Forest, 4 fitur | 93,5% | 91,0% | 95,0% | 0,957 |

Leave-one-out: 30 dari 31 benar (96,8%). Satu-satunya salah adalah sampel nomor 28
(HPV 60%, mutasi E6, ekspresi lemah).

## Analisis
- **Hampir semua informasi ada pada persentase HPV.** Satu ambang sekitar 50% sudah mencapai 95%,
  sedangkan model yang hanya memakai status mutasi tidak lebih baik daripada menebak.
- **Fitur "kategori" turunan dari persentase HPV** ('-' sampai 4%, '+' 35 sampai 49%, '++' mulai 52%),
  jadi tidak menambah informasi baru.
- **Mengapa Logistic Regression:** hasil setara SVC dan lebih baik daripada Random Forest, tetapi
  jauh lebih sederhana dan koefisiennya mudah dibaca.

## Keterbatasan
- 31 sampel dari satu penelitian. Satu sampel salah mengubah akurasi sekitar 3 poin.
- Hanya 11 sampel ekspresi kuat.
- Model dan fitur dipilih dengan data yang sama dengan evaluasi, sehingga angkanya bisa optimistis.
- Batas kategori di dashboard (10% dan 50%) adalah perkiraan dari data.
- Menunjukkan hubungan pola, bukan sebab-akibat.

## Menjalankan
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Evaluasi di terminal: `python train.py`.
