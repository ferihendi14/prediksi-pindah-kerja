"""Modul transformer dan fungsi pembersihan data untuk pipeline prediksi pindah kerja.

Menempatkan IQRClipper di modul terpisah agar joblib.load() di aplikasi Streamlit
tidak mengalami AttributeError: Can't get attribute 'IQRClipper' on <module '__main__'>.
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET_COL = "ingin_pindah_kerja"

# Kolom yang dibuang karena merupakan ID, high-cardinality, atau data leakage
DROP_COLS = [
    "id_peserta",
    "kode_kota",
    "kode_departemen_asal",
    "sudah_ajukan_resign",  # Data leakage (Cramér's V = 0.703)
]

PLACEHOLDER_VALUES = {"?", "-", "tidak diisi", "nan", "none", "null", ""}

# Pemetaan normalisasi khusus kolom ukuran_perusahaan
UKURAN_PERUSAHAAN_MAP = {
    "Oct-49": "10-49",
    "10-49": "10-49",
    "<10": "<10",
    "50-99": "50-99",
    "100-500": "100-500",
    "500-999": "500-999",
    "1000-4999": "1000-4999",
    "5000-9999": "5000-9999",
    "10000+": "10000+",
}


class IQRClipper(BaseEstimator, TransformerMixin):
    """Membatasi nilai ekstrem numerik berdasarkan rentang IQR data training."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.q1_ = np.nanpercentile(X_arr, 25, axis=0)
        self.q3_ = np.nanpercentile(X_arr, 75, axis=0)
        iqr = self.q3_ - self.q1_
        self.lower_ = self.q1_ - (self.factor * iqr)
        self.upper_ = self.q3_ + (self.factor * iqr)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_, self.upper_)


def _normalize_text(val):
    """Merapikan spasi, kapitalisasi, dan mengubah placeholder menjadi NaN."""
    if pd.isna(val):
        return np.nan
    s = re.sub(r"\s+", " ", str(val).strip())
    if s.lower() in PLACEHOLDER_VALUES:
        return np.nan
    return s.title()


def parse_lama_pengalaman(val) -> float:
    """Mengonversi teks lama_pengalaman_thn (termasuk '<1', '>20', '4 tahun') ke numerik."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in PLACEHOLDER_VALUES:
        return np.nan
    if s == "<1":
        return 0.5
    if s == ">20":
        return 21.0
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def parse_jeda_pindah(val) -> float:
    """Mengonversi teks jeda_pindah_kerja_thn (termasuk 'Belum pernah', '>4') ke numerik."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in PLACEHOLDER_VALUES:
        return np.nan
    if "belum" in s:
        return 0.0
    if s == ">4":
        return 5.0
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan dataset mentah UAS_DS_BENGKOD.csv secara konsisten tanpa kebocoran data."""
    data = df.copy()

    # 1. Hapus duplikat berdasarkan seluruh kolom selain id_peserta
    kolom_tanpa_id = [c for c in data.columns if c != "id_peserta"]
    if len(kolom_tanpa_id) < len(data.columns):
        data = data.drop_duplicates(subset=kolom_tanpa_id, keep="first").copy()
    else:
        data = data.drop_duplicates(keep="first").copy()

    # 2. Konversi kolom lama_pengalaman_thn & jeda_pindah_kerja_thn SEBELUM normalisasi umum
    if "lama_pengalaman_thn" in data.columns:
        data["lama_pengalaman_thn"] = data["lama_pengalaman_thn"].apply(parse_lama_pengalaman)

    if "jeda_pindah_kerja_thn" in data.columns:
        data["jeda_pindah_kerja_thn"] = data["jeda_pindah_kerja_thn"].apply(parse_jeda_pindah)

    # 3. Ekstraksi tahun & bulan dari tanggal_daftar
    if "tanggal_daftar" in data.columns:
        tanggal = pd.to_datetime(data["tanggal_daftar"], errors="coerce")
        data["tahun_daftar"] = tanggal.dt.year
        data["bulan_daftar"] = tanggal.dt.month
        data = data.drop(columns=["tanggal_daftar"])

    # 4. Normalisasi teks & placeholder pada kolom kategorikal
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].apply(_normalize_text)

    # 5. Perbaiki artefak Excel 'Oct-49' -> '10-49' pada ukuran_perusahaan
    if "ukuran_perusahaan" in data.columns:
        data["ukuran_perusahaan"] = (
            data["ukuran_perusahaan"]
            .replace(UKURAN_PERUSAHAAN_MAP)
        )

    # 6. Pastikan kolom numerik bertipe float/numeric
    numeric_cols = [
        "indeks_pembangunan_kota",
        "lama_pengalaman_thn",
        "jeda_pindah_kerja_thn",
        "jam_pelatihan",
        "skor_tes_awal",
        "jumlah_modul_selesai",
        "skor_kepuasan_kerja",
        "persentase_kenaikan_gaji",
        "jarak_rumah_ke_kantor_km",
        "estimasi_gaji_bulanan_juta",
        "tahun_daftar",
        "bulan_daftar",
    ]
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # 7. Tandai nilai di luar rentang logis sebagai NaN
    rentang_logis = {
        "lama_pengalaman_thn": (0, None),
        "jeda_pindah_kerja_thn": (0, None),
        "estimasi_gaji_bulanan_juta": (0, None),
        "indeks_pembangunan_kota": (0, 1),
        "skor_tes_awal": (0, 100),
        "skor_kepuasan_kerja": (0, 100),
        "persentase_kenaikan_gaji": (0, 100),
        "jarak_rumah_ke_kantor_km": (0, None),
        "jam_pelatihan": (0, None),
        "jumlah_modul_selesai": (0, None),
    }
    for col, (bawah, atas) in rentang_logis.items():
        if col not in data.columns:
            continue
        mask = pd.Series(False, index=data.index)
        if bawah is not None:
            mask |= data[col] < bawah
        if atas is not None:
            mask |= data[col] > atas
        data.loc[mask, col] = np.nan

    return data