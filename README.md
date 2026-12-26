# Deteksi Kerusakan Kompresor Udara dari Sinyal Suara/Getaran

Klasifikasi 8 kondisi kompresor memakai pemrosesan sinyal, XGBoost, dan dashboard Streamlit.

## Masalah
Kerusakan kompresor (bearing, katup, piston, dan lain-lain) yang terlambat diketahui dapat
menyebabkan mesin berhenti mendadak dan biaya perbaikan lebih besar. Pemeriksaan manual
memakan waktu dan bergantung pada pengalaman teknisi.

## Tujuan
Mengenali secara otomatis apakah kompresor sehat atau mengalami salah satu dari 7 kerusakan:
Bearing, Flywheel, LIV (katup masuk bocor), LOV (katup keluar bocor), NRV (katup satu arah),
Piston, dan Riderbelt.

## Data
1.800 rekaman (225 per kelas), masing-masing 50.000 sampel pada 50 kHz (1 detik).

## Cara
1. **Preprocessing:** detrend, notch filter 50 Hz dan 300 Hz, low-pass Butterworth orde 6 pada 12 kHz.
2. **Ekstraksi fitur:** FFT, lalu 13 fitur statistik spektrum.
3. **Pembagian data:** 80% latih (1.440) dan 20% uji (360), stratified, `random_state=42`.
4. **Model awal:** XGBoost dengan 11 fitur statistik (hasil seleksi RFECV).
5. **Perbaikan:** ditambah energi 60 pita frekuensi (tiap 200 Hz, 0 sampai 12 kHz), lalu
   StandardScaler dan Logistic Regression.
6. **Dashboard:** deteksi (contoh atau unggah file), ringkasan data, spektrum, fitur, performa model.

## Hasil
Validasi silang 5-fold pada data latih (dipakai untuk memilih model):

| Model | 13 fitur | 13 fitur + energi pita |
|---|---|---|
| XGBoost | 89,4% | 99,2% |
| Random Forest | 88,3% | 99,6% |
| SVM | 89,4% | 99,9% |
| kNN | 78,3% | 99,4% |
| Logistic Regression | 85,1% | 100% |

| Evaluasi | Model awal | Model baru |
|---|---|---|
| Split acak, 360 data uji | 90,00% | **100%** |
| Latih 80% rekaman awal, uji 20% terakhir | 88,89% | 99,72% |

## Analisis
### Model awal: XGBoost, 11 fitur (324 dari 360 benar)
| Kondisi | Benar dari 45 | Paling sering tertukar dengan |
|---|---|---|
| Healthy | 43 | Piston (2) |
| Riderbelt | 43 | LIV (1), Piston (1) |
| NRV | 41 | Riderbelt (2) |
| LIV | 40 | NRV (4) |
| Piston | 40 | Bearing (4) |
| Bearing | 39 | Flywheel (4) |
| Flywheel | 39 | Piston (4) |
| LOV | 39 | Healthy (3) |

- Kesalahan banyak terjadi antar komponen mekanis (Bearing, Flywheel, Piston) dan antar katup
  (LIV, NRV). Kemungkinan karena 13 angka ringkasan mereka mirip.
- Yang paling berisiko adalah 3 rekaman LOV yang terbaca Healthy, karena kerusakan lolos tanpa
  peringatan. Sebaliknya, 2 rekaman Healthy terbaca rusak (alarm palsu).

### Model baru: Logistic Regression, 13 fitur dan energi 60 pita (360 dari 360 benar)
- Tidak ada kerusakan yang lolos dan tidak ada alarm palsu pada data uji.
- Energi per pita menunjukkan di frekuensi mana perbedaan muncul. Bobot terbesar ada pada pita
  5.800 sampai 6.000 Hz. Bobot ini belum bisa diartikan sebagai penyebab fisik kerusakan.
- Peningkatan terutama berasal dari fitur: dengan fitur tambahan, kelima model mencapai minimal
  99% pada validasi silang.

### Alasan memilih Logistic Regression
1. **Hasil validasi silang tertinggi** (100% dengan fitur baru). Model dipilih dari data latih,
   sedangkan data uji dipakai untuk mengecek.
2. **Selisih dengan SVM sangat kecil** (99,9%), jadi SVM juga pilihan yang layak.
3. **Sederhana dan cepat** dilatih, sehingga ringan untuk dashboard.
4. **Mudah diperiksa:** tiap fitur punya bobot, dan skor tiap kelas tersedia langsung.

### Kesimpulan
Model baru dipakai di dashboard. Hasilnya menunjukkan 8 kondisi dapat dipisahkan dengan sangat
baik pada dataset ini, tetapi belum cukup untuk dipakai di lapangan tanpa uji pada mesin atau
sesi rekaman lain.

## Keterbatasan
- Data tampaknya berasal dari satu rangkaian pengukuran. Hasil yang hampir sempurna bisa jadi
  ikut mengenali ciri perekaman. Perlu diuji dengan mesin atau sesi rekaman lain.
- Skor model bukan probabilitas yang terkalibrasi.
- Model selalu memilih salah satu dari 8 kelas, termasuk untuk jenis kerusakan baru.
- Nama file asli (`preprocess_Reading*.dat`) mengisyaratkan data mungkin sudah diproses sebelumnya.

## Menjalankan
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Model dilatih otomatis dari `outputs/features.csv` saat aplikasi pertama dibuka.

## Struktur
```text
app.py               dashboard
features.py          preprocessing dan ekstraksi fitur
train.py             pelatihan dan evaluasi
summarize.py         membuat ringkasan data
outputs/features.csv fitur untuk melatih model
outputs/summary.csv  statistik dan fitur untuk dashboard
outputs/spectra.npz  spektrum rata-rata per kondisi
sample_data/         16 rekaman dari data uji
requirements.txt
```
