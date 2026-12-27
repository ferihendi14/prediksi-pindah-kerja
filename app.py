"""Aplikasi Streamlit untuk Prediksi Keinginan Pindah Kerja Peserta.

Menjalankan secara lokal:
    streamlit run app.py
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# Wajib diimpor agar joblib.load() bisa menemukan kelas kustom IQRClipper
from transformers import IQRClipper  # noqa: F401

# ---------------------------------------------------------------------------
# Konfigurasi halaman & CSS modern (adaptif Dark Mode & Light Mode)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Pindah Kerja",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* Layout global lebih lega */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }

        /* Hero Header Card */
        .hero-card {
            position: relative;
            overflow: hidden;
            background: radial-gradient(circle at 85% 20%, rgba(56, 189, 248, 0.35), transparent 45%),
                        radial-gradient(circle at 15% 85%, rgba(99, 102, 241, 0.38), transparent 45%),
                        linear-gradient(125deg, #0b1120 0%, #172554 52%, #1d4ed8 100%);
            border: 1px solid rgba(147, 197, 253, 0.25);
            padding: 2rem 2.2rem;
            border-radius: 20px;
            color: #ffffff;
            margin-bottom: 1.4rem;
            box-shadow: 0 14px 36px rgba(2, 6, 23, 0.35);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #e0f2fe;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            padding: 0.3rem 0.78rem;
            border-radius: 999px;
            margin-bottom: 0.85rem;
            backdrop-filter: blur(8px);
        }
        .hero-card h1 {
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff !important;
            line-height: 1.2;
        }
        .hero-card p {
            margin: 0.55rem 0 1.2rem 0;
            font-size: 0.98rem;
            color: #dbeafe !important;
            max-width: 720px;
            line-height: 1.55;
        }
        .hero-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
        }
        .hero-chip {
            background: rgba(15, 23, 42, 0.45);
            border: 1px solid rgba(148, 163, 184, 0.28);
            color: #f8fafc;
            border-radius: 10px;
            padding: 0.42rem 0.85rem;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .hero-chip strong {
            color: #7dd3fc;
        }

        /* Sidebar modern */
        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.18);
        }
        .sb-brand {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 14px;
            padding: 1rem 1.05rem;
            margin-bottom: 1rem;
        }
        .sb-brand-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0;
        }
        .sb-brand-sub {
            font-size: 0.78rem;
            color: #bfdbfe;
            margin: 0.2rem 0 0 0;
        }
        .sb-status {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.72rem;
            font-weight: 600;
            color: #34d399;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            margin-top: 0.6rem;
        }
        .sb-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.75rem;
        }
        .sb-card-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.72;
            color: var(--text-color);
            margin-bottom: 0.2rem;
        }
        .sb-card-value {
            font-size: 0.98rem;
            font-weight: 700;
            color: var(--text-color);
        }
        .sb-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.55rem;
            margin-bottom: 0.9rem;
        }
        .sb-kpi {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 0.72rem 0.65rem;
            text-align: center;
        }
        .sb-kpi-lbl {
            font-size: 0.72rem;
            opacity: 0.72;
            color: var(--text-color);
        }
        .sb-kpi-val {
            font-size: 1.18rem;
            font-weight: 800;
            color: #60a5fa;
            margin-top: 0.1rem;
        }
        .sb-step {
            display: flex;
            align-items: flex-start;
            gap: 0.6rem;
            padding: 0.45rem 0;
            font-size: 0.82rem;
            color: var(--text-color);
            opacity: 0.9;
        }
        .sb-step-num {
            flex-shrink: 0;
            width: 22px;
            height: 22px;
            border-radius: 50%;
            background: rgba(59, 130, 246, 0.2);
            color: #60a5fa;
            font-weight: 700;
            font-size: 0.75rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }

        /* Tabs lebih rapi */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            padding: 0.6rem 1.1rem !important;
        }

        /* Form card adaptif */
        div[data-testid="stForm"] {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 18px;
            padding: 1.6rem 1.8rem;
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.18);
        }
        .section-title {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--text-color);
            border-left: 4px solid #3b82f6;
            padding-left: 0.7rem;
            margin: 1.1rem 0 0.85rem 0;
        }
        div[data-testid="stForm"] label,
        div[data-testid="stForm"] label p {
            color: var(--text-color) !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }

        /* Tombol prediksi gradient */
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background: linear-gradient(90deg, #2563eb 0%, #3b82f6 50%, #0ea5e9 100%) !important;
            border: none !important;
            color: #ffffff !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
            padding: 0.72rem 1.4rem !important;
            box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            transform: translateY(-1px) !important;
            box-shadow: 0 10px 26px rgba(37, 99, 235, 0.48) !important;
        }

        /* Kartu hasil prediksi */
        .result-card-pos {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.18), rgba(153, 27, 27, 0.12));
            border: 1.5px solid rgba(248, 113, 113, 0.65);
            border-left: 6px solid #ef4444;
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 0.8rem;
        }
        .result-card-neg {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 95, 70, 0.12));
            border: 1.5px solid rgba(52, 211, 153, 0.65);
            border-left: 6px solid #10b981;
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 0.8rem;
        }
        .result-title {
            font-size: 1.32rem;
            font-weight: 800;
            margin-bottom: 0.35rem;
        }
        .prob-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
        }
        .tip-box {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.75rem 1rem;
            font-size: 0.9rem;
            color: var(--text-color);
        }

        /* Metric boxes tab visualisasi */
        .metric-box {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            text-align: center;
        }
        .metric-box .label {
            font-size: 0.82rem;
            opacity: 0.78;
            margin-bottom: 0.2rem;
            color: var(--text-color);
        }
        .metric-box .value {
            font-size: 1.45rem;
            font-weight: 800;
            color: var(--text-color);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Metadata label, penjelasan, dan pembersihan opsi dropdown
# ---------------------------------------------------------------------------
INVALID_OPTIONS = {"?", "-", "tidak diisi", "nan", "none", "null", ""}

DISPLAY_MAP = {
    "Oct-49": "10-49",
    "Sd": "SD",
    "Sma": "SMA",
    "Stem": "STEM",
    "Lsm": "LSM",
    "Swasta (Pt)": "Swasta (PT)",
}

CUSTOM_ORDER = {
    "pendidikan": ["Sd", "Sma", "S1", "S2", "S3"],
    "ukuran_perusahaan": [
        "<10",
        "Oct-49",
        "10-49",
        "50-99",
        "100-500",
        "500-999",
        "1000-4999",
        "5000-9999",
        "10000+",
    ],
    "akses_lamaran_linkedin": ["Tidak Pernah", "Kadang", "Sering"],
    "pengalaman_relevan": ["Tidak Ada", "Ada"],
    "sudah_ajukan_resign": ["Belum", "Sudah"],
}

FITUR_META = {
    "indeks_pembangunan_kota": (
        "Indeks Pembangunan Kota",
        "Skor indeks pembangunan wilayah tempat tinggal (skala 0.00–1.00).",
    ),
    "jenis_kelamin": ("Jenis Kelamin", "Identitas jenis kelamin peserta."),
    "pengalaman_relevan": (
        "Pengalaman Kerja Relevan",
        "Apakah peserta memiliki pengalaman yang relevan dengan bidang saat ini.",
    ),
    "status_kuliah": (
        "Status Kuliah",
        "Status keaktifan pendidikan tinggi peserta saat mendaftar.",
    ),
    "pendidikan": (
        "Tingkat Pendidikan Terakhir",
        "Jenjang pendidikan formal tertinggi yang telah diselesaikan.",
    ),
    "jurusan": (
        "Jurusan Pendidikan",
        "Rumpun bidang studi pendidikan terakhir peserta.",
    ),
    "lama_pengalaman_thn": (
        "Lama Pengalaman Kerja (Tahun)",
        "Total masa kerja peserta (0.5 ≈ kurang dari 1 tahun, 21 ≈ lebih dari 20 tahun).",
    ),
    "ukuran_perusahaan": (
        "Ukuran Perusahaan",
        "Estimasi jumlah karyawan di perusahaan saat ini.",
    ),
    "tipe_perusahaan": (
        "Tipe Perusahaan",
        "Jenis badan hukum atau sektor tempat peserta bekerja.",
    ),
    "jeda_pindah_kerja_thn": (
        "Jeda Pindah Kerja Terakhir (Tahun)",
        "Lamanya jeda sejak terakhir kali pindah kerja (0 = belum pernah, 5 ≈ >4 tahun).",
    ),
    "jam_pelatihan": (
        "Total Jam Pelatihan",
        "Jumlah jam pelatihan yang diikuti oleh peserta.",
    ),
    "sumber_info": (
        "Sumber Informasi Program",
        "Kanal pertama tempat peserta mengetahui program.",
    ),
    "skor_tes_awal": (
        "Skor Tes Awal",
        "Nilai asesmen/tes awal peserta (skala 0–100).",
    ),
    "jumlah_modul_selesai": (
        "Jumlah Modul Selesai",
        "Banyaknya modul pembelajaran yang sudah dituntaskan peserta.",
    ),
    "sudah_ajukan_resign": (
        "Sudah Ajukan Resign",
        "Status apakah peserta sudah pernah mengajukan pengunduran diri (resign).",
    ),
    "skor_kepuasan_kerja": (
        "Skor Kepuasan Kerja",
        "Tingkat kepuasan peserta terhadap pekerjaannya saat ini (skala 0–100).",
    ),
    "persentase_kenaikan_gaji": (
        "Persentase Kenaikan Gaji (%)",
        "Besaran persentase kenaikan gaji terakhir peserta.",
    ),
    "jarak_rumah_ke_kantor_km": (
        "Jarak Rumah ke Kantor (km)",
        "Estimasi jarak tempuh satu arah dari rumah ke tempat kerja.",
    ),
    "kegiatan_ekstrakurikuler": (
        "Kegiatan Ekstrakurikuler",
        "Aktivitas non-pekerjaan yang paling aktif diikuti peserta.",
    ),
    "akses_lamaran_linkedin": (
        "Aktivitas Melamar di LinkedIn",
        "Seberapa sering peserta mengakses atau melamar pekerjaan melalui LinkedIn.",
    ),
    "estimasi_gaji_bulanan_juta": (
        "Estimasi Gaji Bulanan (Juta Rp)",
        "Perkiraan penghasilan bulanan peserta dalam satuan juta rupiah.",
    ),
    "sertifikasi_it": (
        "Sertifikasi IT",
        "Sertifikasi bidang teknologi/data yang dimiliki peserta.",
    ),
    "tahun_daftar": (
        "Tahun Pendaftaran",
        "Tahun saat peserta mendaftar program.",
    ),
    "bulan_daftar": (
        "Bulan Pendaftaran",
        "Bulan saat peserta mendaftar program (1–12).",
    ),
}

# Data evaluasi terverifikasi dari eksperimen BengkelKoding.ipynb
# Digunakan otomatis apabila model_terbaik.joblib lama belum menyimpan metadata grafik
FALLBACK_PERBANDINGAN = [
    {"Skenario": "Direct Modeling", "Model": "Decision Tree", "Accuracy": 0.8773, "Precision": 0.7566, "Recall": 0.7487, "F1-score": 0.7526},
    {"Skenario": "Direct Modeling", "Model": "Random Forest", "Accuracy": 0.9123, "Precision": 0.8513, "Recall": 0.7853, "F1-score": 0.8170},
    {"Skenario": "Direct Modeling", "Model": "Voting Classifier", "Accuracy": 0.9040, "Precision": 0.8301, "Recall": 0.7728, "F1-score": 0.8004},
    {"Skenario": "Preprocessing", "Model": "Decision Tree", "Accuracy": 0.8000, "Precision": 0.5900, "Recall": 0.6500, "F1-score": 0.6182},
    {"Skenario": "Preprocessing", "Model": "Random Forest", "Accuracy": 0.8500, "Precision": 0.7400, "Recall": 0.5900, "F1-score": 0.6534},
    {"Skenario": "Preprocessing", "Model": "Voting Classifier", "Accuracy": 0.8200, "Precision": 0.6400, "Recall": 0.6600, "F1-score": 0.6481},
    {"Skenario": "Hyperparameter Tuning", "Model": "Decision Tree", "Accuracy": 0.8200, "Precision": 0.6300, "Recall": 0.7000, "F1-score": 0.6624},
    {"Skenario": "Hyperparameter Tuning", "Model": "Random Forest", "Accuracy": 0.8100, "Precision": 0.5800, "Recall": 0.7700, "F1-score": 0.6643},
    {"Skenario": "Hyperparameter Tuning", "Model": "Voting Classifier", "Accuracy": 0.8400, "Precision": 0.6600, "Recall": 0.7200, "F1-score": 0.6924},
]

FALLBACK_IMPORTANCE = [
    {"Fitur": "sudah_ajukan_resign", "Importance": 0.4337},
    {"Fitur": "akses_lamaran_linkedin", "Importance": 0.0556},
    {"Fitur": "skor_kepuasan_kerja", "Importance": 0.0304},
    {"Fitur": "indeks_pembangunan_kota", "Importance": 0.0224},
    {"Fitur": "persentase_kenaikan_gaji", "Importance": 0.0161},
    {"Fitur": "ukuran_perusahaan", "Importance": 0.0121},
    {"Fitur": "pendidikan", "Importance": 0.0031},
    {"Fitur": "kegiatan_ekstrakurikuler", "Importance": 0.0028},
    {"Fitur": "tipe_perusahaan", "Importance": 0.0015},
    {"Fitur": "jumlah_modul_selesai", "Importance": 0.0015},
    {"Fitur": "skor_tes_awal", "Importance": 0.0009},
    {"Fitur": "estimasi_gaji_bulanan_juta", "Importance": 0.0009},
    {"Fitur": "lama_pengalaman_thn", "Importance": 0.0005},
    {"Fitur": "pengalaman_relevan", "Importance": 0.0004},
    {"Fitur": "bulan_daftar", "Importance": 0.0003},
]

FALLBACK_DISTRIBUSI = {
    "Tidak Ingin Pindah (0)": 14381,
    "Ingin Pindah (1)": 4777,
}


def get_label(col: str) -> str:
    return FITUR_META.get(col, (col.replace("_", " ").title(), ""))[0]


def get_help(col: str) -> str:
    return FITUR_META.get(col, ("", "Masukkan nilai sesuai kondisi peserta."))[1]


def clean_dropdown_options(col_name: str, raw_options: list) -> list:
    cleaned = []
    seen = set()
    for opt in raw_options:
        if pd.isna(opt):
            continue
        s = str(opt).strip()
        if s.lower() in INVALID_OPTIONS:
            continue
        if s not in seen:
            seen.add(s)
            cleaned.append(s)

    if not cleaned:
        return [str(o) for o in raw_options if pd.notna(o)]

    if col_name in CUSTOM_ORDER:
        order_list = CUSTOM_ORDER[col_name]
        cleaned.sort(key=lambda x: (order_list.index(x) if x in order_list else 999, x.lower()))
    else:
        cleaned.sort(key=lambda x: x.lower())

    return cleaned


def format_option(val: str) -> str:
    return DISPLAY_MAP.get(str(val), str(val))


def style_dark_ax(ax, fig):
    """Menyelaraskan warna grafik matplotlib dengan tema gelap/modern."""
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#475569")
    ax.grid(axis="y", color="#334155", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Pemuatan model
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle(model_path: str = "model_terbaik.joblib") -> dict:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"File model '{model_path}' tidak ditemukan. "
            "Letakkan model_terbaik.joblib di folder yang sama dengan app.py."
        )
    return joblib.load(path)


try:
    bundle = load_bundle("model_terbaik.joblib")
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

model = bundle["model"]
nama_model = bundle.get("nama_model", "Random Forest")
skenario = bundle.get("skenario", "Direct Modeling")
fitur_model = bundle["fitur"]
info_fitur = bundle["informasi_fitur"]
fitur_aktif_ui = [
    f for f in fitur_model if f not in {"id_peserta", "kode_kota", "kode_departemen_asal"}
]

# Ambil metrik dari bundle; jika kosong, ambil baris model terbaik dari tabel evaluasi
tabel_comp = bundle.get("tabel_perbandingan") or FALLBACK_PERBANDINGAN
metrik = bundle.get("metrik")
if not metrik:
    df_tmp = pd.DataFrame(tabel_comp)
    match = df_tmp[(df_tmp["Model"] == nama_model) & (df_tmp["Skenario"] == skenario)]
    best_row = match.iloc[0] if len(match) else df_tmp.sort_values("F1-score", ascending=False).iloc[0]
    metrik = {
        "Accuracy": float(best_row["Accuracy"]),
        "Precision": float(best_row["Precision"]),
        "Recall": float(best_row["Recall"]),
        "F1-score": float(best_row["F1-score"]),
    }

feature_importance = bundle.get("feature_importance") or FALLBACK_IMPORTANCE
distribusi_target = bundle.get("distribusi_target") or FALLBACK_DISTRIBUSI
cm_data = bundle.get("confusion_matrix")

# ---------------------------------------------------------------------------
# Sidebar modern
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <p class="sb-brand-title">💼 Career Shift</p>
            <p class="sb-brand-sub">Employee Turnover Prediction</p>
            <div class="sb-status">● Model Ready</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sb-card">
            <div class="sb-card-label">Model Aktif</div>
            <div class="sb-card-value">{nama_model}</div>
        </div>
        <div class="sb-card">
            <div class="sb-card-label">Skenario Evaluasi</div>
            <div class="sb-card-value">{skenario}</div>
        </div>
        <div class="sb-card">
            <div class="sb-card-label">Fitur Input Form</div>
            <div class="sb-card-value">{len(fitur_aktif_ui)} Fitur</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sb-grid">
            <div class="sb-kpi">
                <div class="sb-kpi-lbl">Accuracy</div>
                <div class="sb-kpi-val">{metrik.get('Accuracy', 0):.3f}</div>
            </div>
            <div class="sb-kpi">
                <div class="sb-kpi-lbl">F1-Score</div>
                <div class="sb-kpi-val">{metrik.get('F1-score', 0):.3f}</div>
            </div>
            <div class="sb-kpi">
                <div class="sb-kpi-lbl">Precision</div>
                <div class="sb-kpi-val">{metrik.get('Precision', 0):.3f}</div>
            </div>
            <div class="sb-kpi">
                <div class="sb-kpi-lbl">Recall</div>
                <div class="sb-kpi-val">{metrik.get('Recall', 0):.3f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sb-card">
            <div class="sb-card-label" style="margin-bottom:0.45rem;">Panduan Singkat</div>
            <div class="sb-step"><span class="sb-step-num">1</span><span>Lengkapi data profil peserta pada tab <strong>Prediksi</strong>.</span></div>
            <div class="sb-step"><span class="sb-step-num">2</span><span>Klik <strong>Prediksi Sekarang</strong> untuk melihat hasil &amp; probabilitas.</span></div>
            <div class="sb-step"><span class="sb-step-num">3</span><span>Buka tab <strong>Analisis &amp; Visualisasi</strong> untuk grafik performa model.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Hero Header Utama
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-badge">✨ MACHINE LEARNING • HR ANALYTICS</div>
        <h1>Prediksi Keinginan Pindah Kerja Peserta</h1>
        <p>Sistem pendukung keputusan interaktif untuk memprediksi kecenderungan peserta berpindah kerja berdasarkan profil karier, tingkat kepuasan, dan aktivitas pelatihan.</p>
        <div class="hero-chips">
            <div class="hero-chip">Model: <strong>{nama_model}</strong></div>
            <div class="hero-chip">Akurasi: <strong>{metrik.get('Accuracy', 0)*100:.1f}%</strong></div>
            <div class="hero-chip">F1-Score: <strong>{metrik.get('F1-score', 0):.3f}</strong></div>
            <div class="hero-chip">Total Input: <strong>{len(fitur_aktif_ui)} Fitur</strong></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs utama
# ---------------------------------------------------------------------------
tab_pred, tab_viz, tab_about = st.tabs([
    "🔮 Prediksi",
    "📊 Analisis & Visualisasi",
    "ℹ️ Tentang Model & Fitur",
])

# === TAB 1: PREDIKSI ===
with tab_pred:
    kelompok_profil = [
        "jenis_kelamin",
        "pendidikan",
        "jurusan",
        "status_kuliah",
        "indeks_pembangunan_kota",
        "jarak_rumah_ke_kantor_km",
        "kegiatan_ekstrakurikuler",
        "sertifikasi_it",
    ]
    kelompok_karier = [
        "pengalaman_relevan",
        "lama_pengalaman_thn",
        "jeda_pindah_kerja_thn",
        "ukuran_perusahaan",
        "tipe_perusahaan",
        "estimasi_gaji_bulanan_juta",
        "persentase_kenaikan_gaji",
        "skor_kepuasan_kerja",
        "akses_lamaran_linkedin",
        "sudah_ajukan_resign",
    ]
    kelompok_pelatihan = [
        "sumber_info",
        "jam_pelatihan",
        "skor_tes_awal",
        "jumlah_modul_selesai",
        "tahun_daftar",
        "bulan_daftar",
    ]

    fitur_terdaftar = set(kelompok_profil + kelompok_karier + kelompok_pelatihan)
    fitur_sisa = [
        f
        for f in fitur_model
        if f not in fitur_terdaftar and f not in {"id_peserta", "kode_kota", "kode_departemen_asal"}
    ]

    input_data: dict = {}

    def render_widget(col_name: str):
        meta = info_fitur[col_name]
        label = get_label(col_name)
        help_text = get_help(col_name)

        if meta["tipe"] == "numerik":
            min_v = float(meta["nilai_min"])
            max_v = float(meta["nilai_max"])

            if meta.get("integer", False) or col_name in {"jumlah_modul_selesai", "tahun_daftar", "bulan_daftar"}:
                return st.number_input(
                    label,
                    min_value=int(min_v),
                    max_value=int(max(max_v, min_v + 1)),
                    value=None,
                    step=1,
                    placeholder=f"Contoh: {int(round(float(meta['nilai_default'])))}",
                    help=help_text,
                    key=f"inp_{col_name}",
                )
            step_val = 0.01 if (max_v - min_v) <= 2 else 0.5
            return st.number_input(
                label,
                min_value=round(min_v, 3),
                max_value=round(max_v, 3),
                value=None,
                step=step_val,
                placeholder=f"Contoh: {round(float(meta['nilai_default']), 2)}",
                help=help_text,
                key=f"inp_{col_name}",
            )

        pilihan_bersih = clean_dropdown_options(col_name, meta["pilihan"])
        return st.selectbox(
            label,
            options=pilihan_bersih,
            index=None,
            placeholder="-- Pilih salah satu --",
            format_func=format_option,
            help=help_text,
            key=f"inp_{col_name}",
        )

    with st.form("form_prediksi"):
        bagian = [
            ("👤 1. Profil Pribadi & Pendidikan", kelompok_profil),
            ("💼 2. Riwayat Karier & Kepuasan Kerja", kelompok_karier),
            ("🎓 3. Aktivitas Pelatihan & Pendaftaran", kelompok_pelatihan + fitur_sisa),
        ]

        for judul, daftar_kolom in bagian:
            kolom_tampil = [f for f in daftar_kolom if f in fitur_model and f in info_fitur]
            if not kolom_tampil:
                continue
            st.markdown(f'<div class="section-title">{judul}</div>', unsafe_allow_html=True)
            cols = st.columns(2, gap="medium")
            for idx, col_name in enumerate(kolom_tampil):
                with cols[idx % 2]:
                    input_data[col_name] = render_widget(col_name)

        for f in ["id_peserta", "kode_kota", "kode_departemen_asal"]:
            if f in fitur_model:
                if f in info_fitur and info_fitur[f]["tipe"] == "kategori" and info_fitur[f]["pilihan"]:
                    input_data[f] = info_fitur[f]["pilihan"][0]
                else:
                    input_data[f] = np.nan

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "🚀 Prediksi Sekarang",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        kolom_kosong = [
            get_label(k)
            for k in fitur_aktif_ui
            if input_data.get(k) is None
        ]
        if kolom_kosong:
            st.warning(
                "Mohon lengkapi semua kolom yang masih kosong terlebih dahulu "
                f"({len(kolom_kosong)} kolom belum diisi): "
                + ", ".join(kolom_kosong[:6])
                + (" ..." if len(kolom_kosong) > 6 else ".")
            )
        else:
            with st.spinner("⏳ Menganalisis profil peserta dan menjalankan model..."):
                time.sleep(1.1)
                df_input = pd.DataFrame([{col: input_data.get(col, np.nan) for col in fitur_model}])
                prediksi = int(model.predict(df_input)[0])

                prob_pindah = None
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(df_input)[0]
                    prob_pindah = float(proba[1]) if len(proba) > 1 else float(proba[0])

                st.session_state["last_prediction"] = {
                    "prediksi": prediksi,
                    "prob_pindah": prob_pindah,
                    "input_data": dict(input_data),
                }

    if "last_prediction" in st.session_state:
        last_pred = st.session_state["last_prediction"]
        prediksi = last_pred["prediksi"]
        prob_pindah = last_pred["prob_pindah"]
        saved_input = last_pred["input_data"]
        st.markdown("### Hasil Prediksi")
        col_res, col_prob = st.columns([1.35, 1], gap="large")

        with col_res:
            if prediksi == 1:
                st.markdown(
                    """
                    <div class="result-card-pos">
                        <div class="result-title" style="color:#f87171;">⚠️ Berpotensi Ingin Pindah Kerja (Kelas 1)</div>
                        <p style="margin:0; opacity:0.92;">
                            Model memprediksi peserta memiliki kecenderungan <strong>tinggi</strong> untuk mencari peluang kerja baru.
                        </p>
                    </div>
                    <div class="tip-box">
                        <strong>Saran Tindak Lanjut:</strong> Evaluasi kepuasan kerja, tinjau kompensasi/kenaikan gaji,
                        dan lakukan diskusi pengembangan karier (<em>1-on-1 retention check</em>).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-card-neg">
                        <div class="result-title" style="color:#34d399;">✅ Cenderung Bertahan / Tidak Ingin Pindah (Kelas 0)</div>
                        <p style="margin:0; opacity:0.92;">
                            Model memprediksi peserta cenderung <strong>stabil</strong> dan belum menunjukkan indikasi kuat untuk pindah kerja.
                        </p>
                    </div>
                    <div class="tip-box">
                        <strong>Saran Tindak Lanjut:</strong> Pertahankan keterlibatan melalui program pelatihan berkelanjutan
                        dan umpan balik berkala.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_prob:
            if prob_pindah is not None:
                prob_stay = 1.0 - prob_pindah
                st.markdown(
                    f"""
                    <div class="prob-card">
                        <div style="font-size:0.86rem; font-weight:700; margin-bottom:0.6rem;">Distribusi Probabilitas Prediksi</div>
                        <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-bottom:0.25rem;">
                            <span>Ingin Pindah (1)</span><strong>{prob_pindah * 100:.1f}%</strong>
                        </div>
                        <div style="background:rgba(148,163,184,0.22); border-radius:999px; height:10px; overflow:hidden; margin-bottom:0.75rem;">
                            <div style="width:{prob_pindah * 100:.1f}%; height:100%; background:linear-gradient(90deg,#f97316,#ef4444); border-radius:999px;"></div>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-bottom:0.25rem;">
                            <span>Bertahan (0)</span><strong>{prob_stay * 100:.1f}%</strong>
                        </div>
                        <div style="background:rgba(148,163,184,0.22); border-radius:999px; height:10px; overflow:hidden;">
                            <div style="width:{prob_stay * 100:.1f}%; height:100%; background:linear-gradient(90deg,#10b981,#34d399); border-radius:999px;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        with st.expander("📋 Lihat ringkasan data yang dikirim ke model"):
            tampil = {
                get_label(k): format_option(v) if isinstance(v, str) else v
                for k, v in saved_input.items()
                if k not in {"id_peserta", "kode_kota", "kode_departemen_asal"}
            }
            st.dataframe(
                pd.DataFrame([tampil]).T.rename(columns={0: "Nilai Input"}),
                use_container_width=True,
            )

# === TAB 2: ANALISIS & VISUALISASI ===
with tab_viz:
    st.subheader("Performa Model & Analisis Fitur")

    if "last_prediction" not in st.session_state:
        st.info(
            "📊 Grafik analisis akan muncul otomatis setelah kamu melakukan prediksi. "
            "Silakan isi formulir pada tab **Prediksi** lalu klik **Prediksi Sekarang**."
        )
    else:
        lp = st.session_state["last_prediction"]
        if lp["prob_pindah"] is not None:
            p_pindah = lp["prob_pindah"] * 100
            p_bertahan = (1.0 - lp["prob_pindah"]) * 100
            st.markdown("#### Grafik Probabilitas Hasil Prediksi Terbaru")
            fig_p, ax_p = plt.subplots(figsize=(7.5, 2.2))
            bars_p = ax_p.barh(
                ["Bertahan (0)", "Ingin Pindah (1)"],
                [p_bertahan, p_pindah],
                color=["#10b981", "#ef4444"],
                height=0.52,
            )
            style_dark_ax(ax_p, fig_p)
            ax_p.grid(axis="x", color="#334155", linestyle="--", linewidth=0.6, alpha=0.55)
            ax_p.grid(axis="y", visible=False)
            ax_p.set_xlim(0, 112)
            ax_p.set_xlabel("Probabilitas (%)")
            for b, v in zip(bars_p, [p_bertahan, p_pindah]):
                ax_p.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", color="#f8fafc", fontsize=10, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig_p, transparent=True)
            plt.close(fig_p)
            st.divider()

        df_comp = pd.DataFrame(tabel_comp)

        col_c1, col_c2 = st.columns([1.25, 1], gap="large")
        with col_c1:
            st.markdown("#### Perbandingan F1-Score Antar Model & Skenario")
            fig_f1, ax_f1 = plt.subplots(figsize=(7.2, 4.4))
            sns.barplot(
                data=df_comp,
                x="Model",
                y="F1-score",
                hue="Skenario",
                ax=ax_f1,
                palette=["#3b82f6", "#10b981", "#f59e0b"],
            )
            style_dark_ax(ax_f1, fig_f1)
            ax_f1.set_ylim(0, 1.02)
            ax_f1.set_xlabel("")
            ax_f1.set_ylabel("F1-Score")
            ax_f1.legend(
                title="Skenario",
                frameon=False,
                labelcolor="#e2e8f0",
                title_fontsize=9,
                fontsize=8.5,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                ncol=3,
            )
            plt.tight_layout()
            st.pyplot(fig_f1, transparent=True)
            plt.close(fig_f1)

        with col_c2:
            if cm_data is not None:
                st.markdown(f"#### Confusion Matrix — {nama_model}")
                fig_cm, ax_cm = plt.subplots(figsize=(5.2, 4.4))
                sns.heatmap(
                    np.array(cm_data),
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=["Bertahan (0)", "Ingin Pindah (1)"],
                    yticklabels=["Bertahan (0)", "Ingin Pindah (1)"],
                    ax=ax_cm,
                    cbar=False,
                )
                fig_cm.patch.set_alpha(0.0)
                ax_cm.set_xlabel("Prediksi", color="#e2e8f0")
                ax_cm.set_ylabel("Aktual", color="#e2e8f0")
                ax_cm.tick_params(colors="#cbd5e1")
                plt.tight_layout()
                st.pyplot(fig_cm, transparent=True)
                plt.close(fig_cm)
            else:
                st.markdown(f"#### Ringkasan Metrik — {nama_model}")
                m_labels = ["Accuracy", "Precision", "Recall", "F1-score"]
                m_vals = [metrik.get(k, 0) for k in m_labels]
                fig_m, ax_m = plt.subplots(figsize=(5.2, 4.4))
                bars = ax_m.bar(m_labels, m_vals, color=["#3b82f6", "#0ea5e9", "#10b981", "#8b5cf6"], width=0.58)
                style_dark_ax(ax_m, fig_m)
                ax_m.set_ylim(0, 1.08)
                ax_m.set_ylabel("Skor")
                for b, v in zip(bars, m_vals):
                    ax_m.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", color="#f8fafc", fontsize=9.5, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig_m, transparent=True)
                plt.close(fig_m)

        st.markdown("#### Tabel Perbandingan Evaluasi Model")
        st.dataframe(
            df_comp.style.format(
                {c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"] if c in df_comp.columns}
            ),
            use_container_width=True,
            hide_index=True,
        )

        col_fi, col_dist = st.columns([1.45, 1], gap="large")
        with col_fi:
            st.markdown("#### 15 Fitur Paling Berpengaruh (Permutation Importance)")
            df_fi = pd.DataFrame(feature_importance).head(15).copy()
            df_fi["Label"] = df_fi["Fitur"].apply(get_label)
            fig_fi, ax_fi = plt.subplots(figsize=(7.6, 5.1))
            sns.barplot(data=df_fi, x="Importance", y="Label", color="#3b82f6", ax=ax_fi)
            style_dark_ax(ax_fi, fig_fi)
            ax_fi.grid(axis="x", color="#334155", linestyle="--", linewidth=0.6, alpha=0.55)
            ax_fi.grid(axis="y", visible=False)
            ax_fi.set_xlabel("Rata-rata Penurunan F1-Score")
            ax_fi.set_ylabel("")
            plt.tight_layout()
            st.pyplot(fig_fi, transparent=True)
            plt.close(fig_fi)

        with col_dist:
            st.markdown("#### Distribusi Kelas Target")
            labels_d = list(distribusi_target.keys())
            vals_d = list(distribusi_target.values())
            total_d = sum(vals_d)

            fig_d, ax_d = plt.subplots(figsize=(5.0, 3.8))
            wedges, texts, autotexts = ax_d.pie(
                vals_d,
                labels=None,
                autopct="%1.1f%%",
                startangle=90,
                colors=["#10b981", "#ef4444"],
                wedgeprops={"width": 0.45, "edgecolor": "#0f172a", "linewidth": 2},
                pctdistance=0.77,
            )
            for at in autotexts:
                at.set_color("#ffffff")
                at.set_fontweight("bold")
                at.set_fontsize(10)
            fig_d.patch.set_alpha(0.0)
            ax_d.legend(
                wedges,
                [f"{lbl} ({val:,})" for lbl, val in zip(labels_d, vals_d)],
                loc="lower center",
                bbox_to_anchor=(0.5, -0.14),
                frameon=False,
                labelcolor="#e2e8f0",
                fontsize=9,
            )
            plt.tight_layout()
            st.pyplot(fig_d, transparent=True)
            plt.close(fig_d)

            d1, d2 = st.columns(2)
            for col_ui, (k, v) in zip([d1, d2], distribusi_target.items()):
                col_ui.markdown(
                    f"""
                    <div class="metric-box">
                        <div class="label">{k}</div>
                        <div class="value">{v:,}</div>
                        <div class="label">{v / total_d * 100:.1f}% data</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# === TAB 3: TENTANG MODEL & FITUR ===
with tab_about:
    st.subheader("Arsitektur Pipeline & Dokumentasi Fitur")
    st.markdown(
        """
        Aplikasi ini memuat **Scikit-Learn Pipeline** yang menyatukan tahap *preprocessing* dan model
        klasifikasi sehingga setiap input baru diproses secara konsisten dengan data pelatihan:
        - **Numerik:** Imputasi Median (serta *IQR Clipping* dan `StandardScaler` pada skenario *Preprocessing/Tuning*).
        - **Kategorikal:** Imputasi Modus dan `OneHotEncoder(handle_unknown="ignore")`.
        - **Prediksi & Probabilitas:** Menghasilkan klasifikasi biner (`0` = Bertahan, `1` = Ingin Pindah Kerja) beserta estimasi probabilitas.
        """
    )

    st.markdown("#### Daftar Fitur Input Model")
    rows_meta = []
    for col in fitur_model:
        if col in {"id_peserta", "kode_kota", "kode_departemen_asal"}:
            continue
        meta = info_fitur.get(col, {})
        tipe = meta.get("tipe", "-").title()
        if meta.get("tipe") == "kategori":
            opsi = [format_option(x) for x in clean_dropdown_options(col, meta.get("pilihan", []))]
            contoh = ", ".join(opsi[:6]) + (" ..." if len(opsi) > 6 else "")
        elif meta.get("tipe") == "numerik":
            contoh = f"{meta.get('nilai_min', '-')} s/d {meta.get('nilai_max', '-')}"
        else:
            contoh = "-"
        rows_meta.append({
            "Nama Kolom": col,
            "Label UI": get_label(col),
            "Tipe": tipe,
            "Rentang / Opsi": contoh,
            "Penjelasan": get_help(col),
        })
    st.dataframe(pd.DataFrame(rows_meta), use_container_width=True, hide_index=True)