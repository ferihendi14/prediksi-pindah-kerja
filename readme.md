# Deployment Prediksi Keinginan Pindah Kerja (Streamlit)

Proyek ini berisi pipeline pemodelan bebas *data leakage* dan aplikasi web **Streamlit** siap deploy ke **Streamlit Cloud**.

## Struktur File
```text
.
├── app.py                 # Aplikasi Streamlit (UI prediksi + visualisasi + dokumentasi)
├── transformers.py        # Custom IQRClipper & fungsi pembersihan data (wajib satu folder dengan app.py)
├── train_model.py         # Script training, evaluasi, tuning & export model_terbaik.joblib
├── model_terbaik.joblib   # Dihasilkan setelah menjalankan train_model.py
├── requirements.txt       # Dependensi untuk lokal & Streamlit Cloud
└── README.md
```

## 1. Install Dependensi (Lokal)
```bash
pip install -r requirements.txt
```

## 2. Hasilkan Model Terbaik (`model_terbaik.joblib`)
Letakkan `UAS_DS_BENGKOD.csv` di folder proyek (atau arahkan lewat argumen `--data`), lalu jalankan:
```bash
python train_model.py --data UAS_DS_BENGKOD.csv --output model_terbaik.joblib
```
Script ini akan:
- Menghapus duplikat (selain `id_peserta`).
- Memperbaiki parsing `lama_pengalaman_thn` (`<1`, `>20`, `"tahun"`), `jeda_pindah_kerja_thn` (`Belum pernah`, `>4`), dan `ukuran_perusahaan` (`Oct-49` → `10-49`).
- Mengubah placeholder `"?"`, `"-"`, `"tidak diisi"` menjadi `NaN`.
- Membuang `id_peserta`, `kode_kota`, `kode_departemen_asal` (high-cardinality), serta `sudah_ajukan_resign` (data leakage).
- Melakukan evaluasi & hyperparameter tuning `Decision Tree`, `Random Forest`, dan `Voting Classifier`.
- Menyimpan model terbaik beserta preprocessing pipeline, tabel evaluasi, *confusion matrix*, dan *feature importance* ke `model_terbaik.joblib`.

## 3. Uji Coba Lokal
```bash
streamlit run app.py
```

## 4. Upload ke GitHub
```bash
git init
git add app.py transformers.py train_model.py requirements.txt model_terbaik.joblib README.md
git commit -m "Deploy aplikasi Streamlit prediksi pindah kerja"
git branch -M main
git remote add origin https://github.com/<username>/<nama-repo>.git
git push -u origin main
```

## 5. Deploy ke Streamlit Cloud
1. Buka [share.streamlit.io](https://www.google.com/search?q=https%3A%2F%2Fshare.streamlit.io) dan login dengan akun GitHub.
2. Klik **New app**.
3. Pilih repository, branch `main`, dan **Main file path**: `app.py`.
4. Klik **Deploy!** dan tunggu proses instalasi selesai hingga aplikasi dapat diakses publik.
