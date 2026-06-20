import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import io
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, ConfusionMatrixDisplay
)
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="DCC Leads Predictor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #0f0f1a !important;
    border-right: 1px solid #1e1e30;
    min-width: 220px !important;
    max-width: 220px !important;
}
[data-testid="stSidebar"] * {
    color: #c8c8d8 !important;
}

.sidebar-brand {
    padding: 24px 20px 20px;
    border-bottom: 1px solid #1e1e30;
    margin-bottom: 8px;
}
.sidebar-brand .brand-name {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #9b8fef !important;
    margin: 0;
}
.sidebar-brand .brand-sub {
    font-size: 0.7rem;
    color: #666680 !important;
    margin: 2px 0 0;
    font-weight: 400;
}

.nav-section-label {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #444460 !important;
    padding: 16px 20px 6px;
}

.nav-btn {
    display: block;
    width: 100%;
    padding: 9px 20px;
    font-size: 0.82rem;
    font-weight: 500;
    color: #8888a8 !important;
    background: transparent;
    border: none;
    border-left: 2px solid transparent;
    cursor: pointer;
    text-align: left;
    transition: all 0.15s ease;
    text-decoration: none;
    letter-spacing: 0.01em;
}
.nav-btn:hover {
    color: #e0e0f0 !important;
    background: #1a1a2e;
    border-left-color: #5b4fcf;
}
.nav-btn.active {
    color: #e0e0f0 !important;
    background: #1a1a2e;
    border-left-color: #7c6fdf;
    font-weight: 600;
}

/* ── MAIN CONTENT ── */
.block-container {
    padding: 2rem 2.5rem 3rem !important;
    max-width: 1200px;
}

.page-header {
    margin-bottom: 28px;
    padding-bottom: 16px;
    border-bottom: 1px solid #e8e0f0;
}
.page-header h2 {
    font-size: 1.35rem;
    font-weight: 700;
    color: #0f0f1a;
    margin: 0 0 4px;
    letter-spacing: -0.01em;
}
.page-header p {
    font-size: 0.82rem;
    color: #888;
    margin: 0;
    font-weight: 400;
}

.metric-card {
    background: white;
    border: 1px solid #e8e0f0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.metric-card .value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #3d1070;
    letter-spacing: -0.02em;
}
.metric-card .label {
    font-size: 0.72rem;
    color: #999;
    font-weight: 500;
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ── RESULT BOX (single predict) ── */
.result-box {
    border-radius: 12px;
    padding: 1.6rem;
    margin-top: 1rem;
    border: 1.5px solid;
}
.result-client   { background:#f0faf4; border-color:#4caf84; }
.result-hot      { background:#fff5f5; border-color:#e05555; }
.result-warm     { background:#fffbf0; border-color:#e0a830; }
.result-cold     { background:#f0f6fc; border-color:#5588c8; }
.result-bukan    { background:#f5f5f8; border-color:#aaaacc; }

.result-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #888;
    margin-bottom: 4px;
}
.result-value {
    font-size: 1.5rem;
    font-weight: 800;
    color: #0f0f1a;
    margin-bottom: 4px;
}
.result-confidence {
    font-size: 0.78rem;
    color: #666;
    margin-bottom: 14px;
    font-weight: 500;
}

/* ── ACTION CARD ── */
.action-card {
    background: white;
    border: 1px solid #e8e0f0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-top: 1rem;
}
.action-card-title {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7c6fdf;
    margin-bottom: 10px;
}
.action-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid #f0eef8;
    font-size: 0.84rem;
    color: #2a2a3a;
    line-height: 1.45;
}
.action-item:last-child { border-bottom: none; }
.action-icon {
    font-size: 1rem;
    flex-shrink: 0;
    margin-top: 1px;
}
.action-tag {
    display: inline-block;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 20px;
    margin-bottom: 8px;
}
.tag-urgent { background:#fff0f0; color:#c0392b; border:1px solid #f5c6c6; }
.tag-normal { background:#f0f4ff; color:#3455c0; border:1px solid #c6d4f5; }
.tag-low    { background:#f5f5f8; color:#666680; border:1px solid #d0d0e0; }

/* ── PRIORITY BADGE (batch) ── */
.priority-urgent { color: #c0392b; font-weight: 700; }
.priority-normal { color: #2980b9; font-weight: 600; }
.priority-low    { color: #95a5a6; font-weight: 500; }

.step-box {
    background: #faf8ff;
    border: 1px solid #e8e0f8;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
    color: #2a2a3a;
    line-height: 1.4;
}

.section-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #888;
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid #eee;
}

/* ── BLASTING BOX ── */
.blast-box {
    background: #faf8ff;
    border: 1px solid #d8d0f0;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    margin-top: 0.5rem;
}
.blast-box pre {
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    color: #2a2a3a;
    white-space: pre-wrap;
    word-wrap: break-word;
    margin: 0;
    line-height: 1.6;
}

.stButton > button {
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    letter-spacing: 0.02em !important;
    border-radius: 8px !important;
}

.stTabs [data-baseweb="tab"] {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: #666 !important;
}

.stSelectbox label, .stTextInput label, .stTextArea label {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: #444 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}

/* ── SUMMARY STAT BAR ── */
.stat-bar {
    display:flex; gap:12px; flex-wrap:wrap; margin-bottom:16px;
}
.stat-pill {
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 700;
    border: 1.5px solid;
}
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ──
for key in ['model', 'encoders', 'feature_values', 'config', 'df_clean', 'trained', 'page']:
    if key not in st.session_state:
        st.session_state[key] = None

if st.session_state.page is None:
    st.session_state.page = "Upload & Training"

# ── CONSTANTS ──
JENIS_MAP = {
    'client': 'Client', 'hot/prospect': 'Hot/Prospect', 'hot': 'Hot/Prospect',
    'prospect': 'Hot/Prospect', 'warm': 'Warm', 'cold/no respond': 'Cold/No Respond',
    'cold': 'Cold/No Respond', 'no respond': 'Cold/No Respond',
    'tidak respond': 'Cold/No Respond', 'bukan target': 'Bukan Target',
    'alumni': 'Bukan Target', 'mahasiswa aktif': 'Bukan Target',
}

CLASS_STYLE = {
    'Client'         : ('result-client',  '#2ecc71'),
    'Hot/Prospect'   : ('result-hot',     '#e74c3c'),
    'Warm'           : ('result-warm',    '#f39c12'),
    'Cold/No Respond': ('result-cold',    '#3498db'),
    'Bukan Target'   : ('result-bukan',   '#95a5a6'),
}

# ── KATA KUNCI STATUS "FOLLOW UP" PADA KOLOM PROSES REGISTRASI ──
# Jika nilai proses_registrasi mengandung salah satu kata kunci ini (case-insensitive),
# maka leads dianggap MASIH dalam status "Follow Up" (belum selesai prosesnya).
# Sesuaikan daftar ini dengan istilah yang dipakai di dataset kamu apabila berbeda.
FOLLOWUP_STATUS_KEYWORDS = ['follow up', 'followup', 'fu']

# Level urgensi follow-up — HANYA dipakai untuk leads yang memang PERLU di-follow up
# (lihat fungsi get_followup_status). Leads dengan jenis_market 'Client',
# 'Bukan Target', atau proses_registrasi yang BUKAN 'Follow Up' selalu
# mendapat level 5 (SKIP), apa pun jenis_market-nya.
FOLLOWUP_PRIORITY = {
    'Hot/Prospect'   : 1,   # follow up hari ini juga
    'Warm'           : 3,   # follow up dalam 1-3 hari
    'Cold/No Respond': 4,   # follow up dalam minggu ini
}

PRIORITY_LABEL = {
    1: (' URGENT',   'priority-urgent', 'tag-urgent'),
    2: (' SEGERA',   'priority-urgent', 'tag-urgent'),
    3: (' NORMAL',   'priority-normal', 'tag-normal'),
    4: (' RENDAH',   'priority-low',    'tag-low'),
    5: (' SKIP',     'priority-low',    'tag-low'),
}

# Detailed action plans per class
ACTION_PLAN = {
    'Client': {
        'tag'     : ('SUDAH KONVERSI', 'tag-low'),
        'urgency' : ' Tindak lanjut administratif — bukan prioritas follow-up penjualan',
        'actions' : [
            ( 'Konfirmasi pembayaran pendaftaran dan kirim bukti penerimaan resmi.'),
            ( 'Kirim welcome kit: jadwal orientasi, link grup mahasiswa baru, dan info akun portal.'),
            ( 'Hubungi untuk verifikasi kelengkapan berkas (ijazah, foto, KTP).'),
            ( 'Tambahkan ke grup WhatsApp angkatan baru.'),
        ],
        'blasting': (
            "Selamat, {nama}! \n\n"
            "Pendaftaran Anda di Digital Creative Center telah *BERHASIL DIKONFIRMASI*.\n\n"
            "Langkah selanjutnya:\n"
            "1️ Lengkapi berkas administrasi\n"
            "2️ Simpan jadwal orientasi mahasiswa baru\n"
            "3️ Bergabung ke grup angkatan\n\n"
            "Selamat datang di keluarga DCC! \n"
            "— Tim DCC"
        ),
    },
    'Hot/Prospect': {
        'tag'     : ('PRIORITAS TINGGI', 'tag-urgent'),
        'urgency' : ' Follow up hari ini juga',
        'actions': [
    'Telepon langsung dalam 2 jam — calon ini menunjukkan minat tinggi.',
    'Tawarkan opsi cicilan, beasiswa, atau promo pendaftaran yang sedang berjalan.',
    'Ajukan jadwal tes seleksi atau sesi konsultasi tatap muka / online.',
],
        'blasting': (
            "Halo {nama}! \n\n"
            "Terima kasih sudah tertarik dengan program DCC.\n\n"
            "Kami ingin mengundang Anda untuk sesi *konsultasi gratis* dengan tim kami — "
            "kita bisa bahas program yang paling sesuai dengan tujuan Anda!\n\n"
            " Kapan Anda ada waktu? Balas pesan ini atau klik link berikut:\n"
            "[LINK JADWAL KONSULTASI]\n\n"
            "Slot terbatas ya! Segera konfirmasi \n"
            "— Tim Admisi DCC"
        ),
    },
    'Warm': {
        'tag'     : ('PROSPEK HANGAT', 'tag-normal'),
        'urgency' : ' Follow up dalam 1–3 hari',
        'actions' : [
            ( 'Kirim brosur lengkap: kurikulum, biaya kuliah, dan fasilitas DCC.'),
            ( 'Undang ke open house atau webinar program terdekat.'),
            ( 'Tanyakan hambatan utama: biaya, waktu, atau keraguan tentang program.'),
            ( 'Kirim konten edukatif (carousel IG, video singkat) tentang karir di bidang DCC.'),
            ( 'Jadwalkan re-engagement dalam 7 hari jika belum ada respons.'),
        ],
        'blasting': (
            "Halo {nama}! \n\n"
            "Kami senang mendengar ketertarikan Anda pada program DCC.\n\n"
            "Tahukah Anda? Alumni DCC telah berhasil bekerja di perusahaan seperti:\n"
            " [Nama Perusahaan 1] | [Nama Perusahaan 2] | [Nama Perusahaan 3]\n\n"
            "Yuk, hadir di *Open House DCC* — GRATIS!\n"
            " [TANGGAL] |  [LOKASI / ONLINE]\n\n"
            "Daftar sekarang: [LINK REGISTRASI]\n"
            "— Tim DCC"
        ),
    },
    'Cold/No Respond': {
        'tag'     : ('PERLU RE-ENGAGE', 'tag-low'),
        'urgency' : ' Jadwalkan dalam minggu ini',
        'actions' : [
            ( 'Coba hubungi via saluran alternatif: Instagram DM, email, atau LINE.'),
            ( 'Masukkan ke segmen retargeting iklan Meta Ads / Google Ads.'),
            ( 'Tawarkan konten gratis (e-book, webinar, mini-kursus) sebagai pintu masuk.'),
            ( 'Jika 3x percobaan tidak respons, pindahkan ke daftar nurturing pasif.'),
        ],
        'blasting': (
            "Halo {nama}! \n\n"
            "Kami rindu kabar dari Anda!\n\n"
            "Sebagai bentuk apresiasi, kami mengundang Anda untuk mengikuti *webinar gratis*:\n"
            " \"[JUDUL WEBINAR RELEVAN]\"\n"
            " [TANGGAL] | Gratis untuk 50 pendaftar pertama!\n\n"
            "Klik di sini untuk daftar: [LINK]\n\n"
            "Salam hangat,\n"
            "— Tim DCC"
        ),
    },
    'Bukan Target': {
        'tag'     : ('BUKAN TARGET', 'tag-low'),
        'urgency' : '⬛ Tidak perlu ditindaklanjuti',
        'actions' : [
            ( 'Lewati dari pipeline penerimaan mahasiswa baru.'),
            ( 'Jika alumni, arahkan ke layanan pengembangan karir atau komunitas alumni.'),
            ( 'Jika mahasiswa aktif, arahkan ke portal akademik atau unit kemahasiswaan.'),
            ( 'Arsipkan data untuk keperluan riset tanpa alokasi resource follow-up.'),
        ],
        'blasting': None,
    },
}


def ekstrak_keterangan(teks):
    if pd.isna(teks) or str(teks).strip() == '':
        return 'Tidak Ada Catatan'
    t = str(teks).lower()
    if any(kw in t for kw in ['periode', 'semester', 'angkatan', 'ta 20']):
        return 'Tidak Relevan'
    return str(teks).strip().title()[:100]


def get_followup_status(pred, proses_registrasi):
    """
    Tentukan apakah sebuah leads benar-benar PERLU di-follow up / blasting,
    serta level urgensinya.

    Aturan:
    - Jika jenis_market == 'Client'       -> sudah konversi, TIDAK perlu follow up/blasting.
    - Jika jenis_market == 'Bukan Target' -> bukan target penerimaan, TIDAK perlu follow up/blasting.
    - Jika proses_registrasi TIDAK berstatus 'Follow Up' (misal sudah daftar/selesai)
                                           -> TIDAK perlu follow up/blasting, apa pun jenis_market-nya.
    - Selain itu (proses masih 'Follow Up' & jenis_market Hot/Prospect, Warm,
      atau Cold/No Respond)                -> PERLU follow up, level urgensi
                                              mengikuti FOLLOWUP_PRIORITY.

    Returns:
        perlu_followup (bool), prio_level (int, 1-5 sesuai PRIORITY_LABEL)
    """
    proses_lower = str(proses_registrasi).strip().lower()
    is_status_followup = any(kw in proses_lower for kw in FOLLOWUP_STATUS_KEYWORDS)

    if pred in ('Client', 'Bukan Target'):
        perlu = False
    elif not is_status_followup:
        perlu = False
    else:
        perlu = True

    prio_lvl = FOLLOWUP_PRIORITY.get(pred, 5) if perlu else 5
    return perlu, prio_lvl


def train_model(df_clean):
    FEATURES = ['informasi_dibutuhkan', 'proses_registrasi', 'sumber', 'keterangan_bersih']
    TARGET   = 'jenis_market'

    encoders = {}
    df_enc = df_clean.copy()
    for col in FEATURES:
        le = LabelEncoder()
        df_enc[col + '_enc'] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le
    le_target = LabelEncoder()
    df_enc['target_enc'] = le_target.fit_transform(df_enc[TARGET])
    encoders['target'] = le_target

    X = df_enc[[f + '_enc' for f in FEATURES]].values
    y = df_enc['target_enc'].values

    try:
        from imblearn.over_sampling import SMOTE
        counts = np.bincount(y)
        min_c  = counts.min()
        if min_c >= 2:
            sm = SMOTE(random_state=42, k_neighbors=min(min_c - 1, 5))
            X, y = sm.fit_resample(X, y)
    except Exception:
        pass

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    param_grid = {
        'max_depth'        : [3, 5, 7, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf' : [1, 2, 4],
        'criterion'        : ['gini', 'entropy'],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid, cv=5, scoring='accuracy', n_jobs=-1
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    cv_sc  = cross_val_score(model, X, y, cv=10, scoring='accuracy')
    report = classification_report(y_test, y_pred,
                                   target_names=le_target.classes_,
                                   output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    feature_values = {}
    for col in FEATURES:
        feature_values[col] = sorted(df_clean[col].unique().tolist())

    config = {
        'features'          : FEATURES,
        'target'            : TARGET,
        'target_classes'    : list(le_target.classes_),
        'accuracy'          : float(acc),
        'cv_mean'           : float(cv_sc.mean()),
        'cv_std'            : float(cv_sc.std()),
        'n_train'           : int(len(X_train)),
        'n_test'            : int(len(X_test)),
        'best_params'       : grid.best_params_,
        'report'            : report,
        'cm'                : cm.tolist(),
        'feature_importance': model.feature_importances_.tolist(),
    }
    return model, encoders, feature_values, config


def preprocess(df_raw, col_map):
    df = df_raw.rename(columns=col_map)
    df['jenis_market'] = (
        df['jenis_market'].astype(str).str.strip().str.lower()
        .map(JENIS_MAP)
        .fillna(df['jenis_market'].astype(str).str.strip().str.lower())
    )
    df['nomor_telpon'] = (
        df['nomor_telpon'].fillna('').astype(str)
        .str.replace(r'\.0$', '', regex=True).str.strip()
    )
    df = df.drop_duplicates(subset='nomor_telpon', keep='last').reset_index(drop=True)
    df = df.dropna(subset=['jenis_market'])
    for col in ['informasi_dibutuhkan', 'proses_registrasi', 'sumber']:
        df[col] = df[col].fillna('Tidak Diketahui').astype(str).str.strip()
    df['keterangan_bersih'] = df['keterangan'].apply(ekstrak_keterangan)
    return df


def encode_safe(encoder, value):
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    return encoder.transform(['Tidak Diketahui'])[0] \
        if 'Tidak Diketahui' in encoder.classes_ else 0


def predict_one(model, encoders, info, proses, sumber, keterangan=''):
    ket = ekstrak_keterangan(keterangan)
    X = np.array([[
        encode_safe(encoders['informasi_dibutuhkan'], info),
        encode_safe(encoders['proses_registrasi'],    proses),
        encode_safe(encoders['sumber'],               sumber),
        encode_safe(encoders['keterangan_bersih'],    ket),
    ]])
    pred     = model.predict(X)[0]
    proba    = model.predict_proba(X)[0]
    classes  = encoders['target'].classes_
    pred_lbl = encoders['target'].inverse_transform([pred])[0]
    return pred_lbl, dict(zip(classes, proba.tolist()))


# ── SIDEBAR ──
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <p class="brand-name">DCC Leads Predictor</p>
        <p class="brand-sub">Digital Creative Center</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-section-label">Dataset</div>', unsafe_allow_html=True)
    nav_items_data = ["Upload & Training"]
    nav_items_pred = ["Prediksi Tunggal", "Prediksi Batch"]
    nav_items_eval = ["Evaluasi Model", "Visualisasi Pohon", "Unduh Model"]

    for item in nav_items_data:
        if st.button(item, key=f"nav_{item}", use_container_width=True, type="secondary"):
            st.session_state.page = item
            st.rerun()

    st.markdown('<div class="nav-section-label">Prediksi</div>', unsafe_allow_html=True)
    for item in nav_items_pred:
        if st.button(item, key=f"nav_{item}", use_container_width=True, type="secondary"):
            st.session_state.page = item
            st.rerun()

    st.markdown('<div class="nav-section-label">Analisis</div>', unsafe_allow_html=True)
    for item in nav_items_eval:
        if st.button(item, key=f"nav_{item}", use_container_width=True, type="secondary"):
            st.session_state.page = item
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    if st.session_state.trained:
        cfg = st.session_state.config
        st.markdown(f"""
        <div style="padding:12px 0; border-top:1px solid #1e1e30; margin-top:8px;">
            <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#2ecc71;margin-right:8px;vertical-align:middle;"></span>
            <span style="font-size:0.72rem;color:#666680;vertical-align:middle;">Model aktif</span>
            <div style="margin-top:10px;">
                <div style="font-size:0.7rem;color:#555568;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;">Akurasi</div>
                <div style="font-size:1.1rem;font-weight:700;color:#9b8fef;">{cfg['accuracy']*100:.1f}%</div>
            </div>
            <div style="margin-top:6px;">
                <div style="font-size:0.7rem;color:#555568;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;">Data Latih</div>
                <div style="font-size:0.9rem;font-weight:600;color:#8888a8;">{cfg['n_train']:,}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="padding:12px 0; border-top:1px solid #1e1e30; margin-top:8px;">
            <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#444460;margin-right:8px;vertical-align:middle;"></span>
            <span style="font-size:0.72rem;color:#444460;vertical-align:middle;">Belum ada model</span>
        </div>
        """, unsafe_allow_html=True)

page = st.session_state.page


# ══════════════════════════════════════════════
# PAGE: UPLOAD & TRAINING
# ══════════════════════════════════════════════
if page == "Upload & Training":
    st.markdown("""
    <div class="page-header">
<h2 style="color: white;">Upload Dataset</h2>
        <p>Muat file data leads dan latih model Decision Tree</p>
    </div>
    """, unsafe_allow_html=True)

    col_steps, col_up = st.columns([1, 1], gap="large")
    with col_steps:
        st.markdown('<div class="section-title">Panduan</div>', unsafe_allow_html=True)
        for step in [
            "Siapkan file Excel (.xlsx) atau CSV (.csv)",
            "Pastikan ada kolom: Nomor Telpon, Informasi Dibutuhkan, Proses Registrasi, Keterangan, Sumber, Jenis Market",
            "Upload file, atur mapping kolom, lalu klik Latih Model",
        ]:
            st.markdown(f'<div class="step-box">{step}</div>', unsafe_allow_html=True)
    with col_up:
        uploaded = st.file_uploader("File dataset", type=['xlsx', 'xls', 'csv'], label_visibility="collapsed")

    if uploaded:
        try:
            if uploaded.name.endswith(('.xlsx', '.xls')):
                df_raw = pd.read_excel(uploaded)
            else:
                df_raw = pd.read_csv(uploaded)

            st.success(f"File dimuat: **{uploaded.name}** — {df_raw.shape[0]:,} baris, {df_raw.shape[1]} kolom")
            with st.expander("Preview data (10 baris pertama)"):
                st.dataframe(df_raw.head(10), use_container_width=True)

            st.markdown('<div class="section-title" style="margin-top:20px;">Mapping Kolom</div>', unsafe_allow_html=True)
            cols = df_raw.columns.tolist()
            placeholder = ["— pilih —"] + cols

            def sel(label, default_hint, key):
                guess = next((c for c in cols if default_hint.lower() in c.lower()), None)
                idx   = placeholder.index(guess) if guess else 0
                return st.selectbox(label, placeholder, index=idx, key=key)

            c1, c2, c3 = st.columns(3)
            with c1:
                m_telp   = sel("Nomor Telpon *",              "telpon",     "m_telp")
                m_info   = sel("Informasi Dibutuhkan *",      "informasi",  "m_info")
            with c2:
                m_proses = sel("Proses Registrasi *",         "registrasi", "m_proses")
                m_ket    = sel("Keterangan",                  "keterangan", "m_ket")
            with c3:
                m_sumber = sel("Sumber *",                    "sumber",     "m_sumber")
                m_market = sel("Jenis Market (Target) *",     "market",     "m_market")

            required  = {'m_telp': m_telp, 'm_info': m_info,
                         'm_proses': m_proses, 'm_sumber': m_sumber, 'm_market': m_market}
            all_mapped = all(v != "— pilih —" for v in required.values())

            if not all_mapped:
                st.warning("Lengkapi mapping kolom yang wajib (*) terlebih dahulu.")
            else:
                if st.button("Latih Model Decision Tree", type="primary", use_container_width=True):
                    _ket_col = m_ket if m_ket != "— pilih —" else m_info
                    col_map  = {
                        m_telp   : 'nomor_telpon',
                        m_info   : 'informasi_dibutuhkan',
                        m_proses : 'proses_registrasi',
                        _ket_col : 'keterangan',
                        m_sumber : 'sumber',
                        m_market : 'jenis_market',
                    }
                    with st.spinner("Preprocessing dan training model..."):
                        df_clean = preprocess(df_raw, col_map)
                        model, encoders, feature_values, config = train_model(df_clean)

                    st.session_state.model          = model
                    st.session_state.encoders       = encoders
                    st.session_state.feature_values = feature_values
                    st.session_state.config         = config
                    st.session_state.df_clean       = df_clean
                    st.session_state.trained        = True

                    st.success("Model berhasil dilatih.")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.markdown(f'<div class="metric-card"><div class="value">{config["accuracy"]*100:.1f}%</div><div class="label">Akurasi Test</div></div>', unsafe_allow_html=True)
                    m2.markdown(f'<div class="metric-card"><div class="value">{config["cv_mean"]*100:.1f}%</div><div class="label">CV 10-Fold</div></div>', unsafe_allow_html=True)
                    m3.markdown(f'<div class="metric-card"><div class="value">{config["n_train"]:,}</div><div class="label">Data Latih</div></div>', unsafe_allow_html=True)
                    m4.markdown(f'<div class="metric-card"><div class="value">{len(config["target_classes"])}</div><div class="label">Kelas Label</div></div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Error: {e}")


# ══════════════════════════════════════════════
# PAGE: PREDIKSI TUNGGAL
# ══════════════════════════════════════════════
elif page == "Prediksi Tunggal":
    st.markdown("""
    <div class="page-header">
        <h2>Prediksi Tunggal</h2>
        <p>Klasifikasi satu calon mahasiswa — lengkap dengan rencana tindak lanjut dan template pesan</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.trained:
        st.warning("Latih model terlebih dahulu di menu Upload & Training.")
        st.stop()

    fv = st.session_state.feature_values

    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)
        with c1:
            nama   = st.text_input("Nama Calon Mahasiswa", placeholder="Contoh: Budi Santoso")
            notelp = st.text_input("Nomor Telepon / WhatsApp", placeholder="Contoh: 08123456789")
            info   = st.selectbox("Informasi Yang Dibutuhkan", fv['informasi_dibutuhkan'])
            proses = st.selectbox("Proses Registrasi",         fv['proses_registrasi'])
        with c2:
            sumber = st.selectbox("Sumber Leads",              fv['sumber'])
            ket    = st.text_area("Keterangan (opsional)",      height=120)
        submitted = st.form_submit_button("Jalankan Prediksi", type="primary", use_container_width=True)

    if submitted:
        pred, proba = predict_one(
            st.session_state.model, st.session_state.encoders,
            info, proses, sumber, ket
        )

        # ── Tentukan status & prioritas follow-up berdasarkan kombinasi
        #    jenis_market hasil prediksi DAN proses_registrasi ──
        perlu_followup, prio_lvl = get_followup_status(pred, proses)
        prio_label, _, prio_tag_class = PRIORITY_LABEL[prio_lvl]

        style, color = CLASS_STYLE.get(pred, CLASS_STYLE['Bukan Target'])
        ap = ACTION_PLAN.get(pred, ACTION_PLAN['Bukan Target'])

        if perlu_followup:
            tag_text, tag_class = ap['tag']
            urgency_text = ap['urgency']
        else:
            tag_class = 'tag-low'
            if pred == 'Client':
                tag_text     = 'SUDAH KONVERSI'
                urgency_text = 'Proses administratif — bukan prioritas follow-up penjualan'
            elif pred == 'Bukan Target':
                tag_text     = 'BUKAN TARGET'
                urgency_text = 'Tidak perlu ditindaklanjuti'
            else:
                tag_text     = 'TIDAK PERLU FOLLOW UP'
                urgency_text = f"Proses Registrasi: '{proses}' (bukan status 'Follow Up')"

        top_conf = max(proba.values()) * 100
        display_nama = nama.strip() if nama.strip() else "Calon Mahasiswa"

        # ── Result header ──
        st.markdown(f"""
        <div class="result-box {style}">
            <div class="result-label">Hasil Klasifikasi untuk {display_nama}</div>
            <div class="result-value">{pred}</div>
            <div class="result-confidence">Tingkat keyakinan model: <strong>{top_conf:.1f}%</strong></div>
            <span class="action-tag {tag_class}">{tag_text}</span>&nbsp;
            <span class="action-tag {prio_tag_class}">{prio_label}</span>&nbsp;
            <span style="font-size:0.78rem;color:#555;font-weight:500;">{urgency_text}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Two-column: action plan + probability ──
        col_act, col_prob = st.columns([1.1, 0.9], gap="large")

        with col_act:
            st.markdown('<div class="section-title">Rencana Tindak Lanjut</div>', unsafe_allow_html=True)
            st.markdown('<div class="action-card">', unsafe_allow_html=True)
            st.markdown(f'<div class="action-card-title">Langkah yang Direkomendasikan</div>', unsafe_allow_html=True)
            for text in ap['actions']:
                st.markdown(f'<div class="action-item"><span>{text}</span></div>', unsafe_allow_html=True)

        with col_prob:
            st.markdown('<div class="section-title">Distribusi Probabilitas</div>', unsafe_allow_html=True)
            proba_df = pd.DataFrame({
                'Jenis Market': list(proba.keys()),
                'Probabilitas': list(proba.values()),
            }).sort_values('Probabilitas', ascending=False)

            fig, ax = plt.subplots(figsize=(6, 3.2))
            bar_colors = [CLASS_STYLE.get(c, ('', '#ccc'))[1] for c in proba_df['Jenis Market']]
            bars = ax.barh(proba_df['Jenis Market'], proba_df['Probabilitas'],
                           color=bar_colors, alpha=0.85, edgecolor='none', height=0.55)
            ax.set_xlim(0, 1.15)
            ax.set_xlabel('Probabilitas', fontsize=8.5)
            ax.tick_params(axis='both', labelsize=8.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_facecolor('#fafafa')
            fig.patch.set_facecolor('#fafafa')
            for bar, val in zip(bars, proba_df['Probabilitas']):
                ax.text(val + 0.015, bar.get_y() + bar.get_height()/2,
                        f'{val:.1%}', va='center', fontsize=8.5, fontweight='600', color='#333')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)

        # ── Blasting template ──
        st.markdown('<div class="section-title" style="margin-top:1.5rem;">Template Pesan WhatsApp / Blasting</div>', unsafe_allow_html=True)

        if perlu_followup and ap['blasting']:
            msg = ap['blasting'].replace('{nama}', display_nama)
            st.markdown('<div class="blast-box">', unsafe_allow_html=True)
            st.markdown(f'<pre>{msg}</pre>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.caption(" Salin pesan di atas dan sesuaikan [LINK], [TANGGAL], dan detail program sebelum dikirim.")
        else:
            if pred == 'Client':
                reason = "leads ini sudah berstatus **Client** (sudah konversi), sehingga tidak perlu di-follow up/blasting untuk penjualan."
            elif pred == 'Bukan Target':
                reason = "leads ini diklasifikasikan sebagai **Bukan Target**, sehingga tidak perlu ditindaklanjuti."
            else:
                reason = (
                    f"Proses Registrasi saat ini berstatus **'{proses}'** (bukan status 'Follow Up'), "
                    f"sehingga leads ini tidak perlu di-follow up/blasting lagi."
                )
            st.info(f" Tidak diperlukan follow up / blasting — {reason}")

        # ── Contact info summary ──
        if notelp.strip():
            st.markdown('<div class="section-title" style="margin-top:1.5rem;">Informasi Kontak</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.markdown(f'<div class="metric-card"><div class="value" style="font-size:1rem;">{display_nama}</div><div class="label">Nama</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metric-card"><div class="value" style="font-size:1rem;">{notelp.strip()}</div><div class="label">Nomor WA/Telpon</div></div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════
# PAGE: PREDIKSI BATCH
# ══════════════════════════════════════════════
elif page == "Prediksi Batch":
    st.markdown("""
    <div class="page-header">
        <h2>Prediksi Batch</h2>
        <p>Klasifikasi massal leads — hasilkan daftar prioritas follow-up dan segmentasi blasting siap pakai</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.trained:
        st.warning("Latih model terlebih dahulu di menu Upload & Training.")
        st.stop()

    st.info("Upload file leads tanpa label. Sistem akan memprediksi, memprioritaskan, dan menyiapkan segmentasi blasting otomatis.")
    batch_file = st.file_uploader("File batch", type=['xlsx', 'csv'], key="batch_up", label_visibility="collapsed")

    if batch_file:
        try:
            df_b = pd.read_excel(batch_file) if batch_file.name.endswith(('.xlsx', '.xls')) \
                   else pd.read_csv(batch_file)
            st.success(f" {len(df_b):,} baris siap diprediksi.")

            cols_b = ["— pilih —"] + df_b.columns.tolist()

            def smart_sel_b(label, hint, key):
                guess = next((c for c in df_b.columns if hint.lower() in c.lower()), None)
                idx = cols_b.index(guess) if guess else 0
                return st.selectbox(label, cols_b, index=idx, key=key)

            st.markdown('<div class="section-title" style="margin-top:12px;">Mapping Kolom File Batch</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                bm_nama   = smart_sel_b("Nama (opsional)",       "nama",      "bm_nama")
                bm_telp   = smart_sel_b("No. Telpon (opsional)", "telpon",    "bm_telp")
            with c2:
                bm_info   = smart_sel_b("Informasi Dibutuhkan",  "informasi", "bm_info")
                bm_proses = smart_sel_b("Proses Registrasi",     "registrasi","bm_proses")
            with c3:
                bm_sumber = smart_sel_b("Sumber",                "sumber",    "bm_sumber")
                bm_ket    = smart_sel_b("Keterangan (opsional)", "keterangan","bm_ket")

            if bm_proses == "— pilih —":
                st.warning(" Kolom **Proses Registrasi** belum dipetakan. Status 'Perlu Follow Up' tidak bisa dihitung secara akurat tanpa kolom ini.")

            if st.button(" Jalankan Prediksi Batch", type="primary", use_container_width=True):
                results = []
                progress = st.progress(0)
                total = len(df_b)

                for i, (_, row) in enumerate(df_b.iterrows()):
                    info   = str(row.get(bm_info,   'Tidak Diketahui')) if bm_info   != "— pilih —" else 'Tidak Diketahui'
                    proses = str(row.get(bm_proses, 'Tidak Diketahui')) if bm_proses != "— pilih —" else 'Tidak Diketahui'
                    sumber = str(row.get(bm_sumber, 'Tidak Diketahui')) if bm_sumber != "— pilih —" else 'Tidak Diketahui'
                    ket    = str(row.get(bm_ket,    ''))                if bm_ket    != "— pilih —" else ''

                    pred, proba = predict_one(
                        st.session_state.model, st.session_state.encoders,
                        info, proses, sumber, ket
                    )
                    top_conf  = max(proba.values()) * 100

                    # ── Status & prioritas follow-up: kombinasi jenis_market + proses_registrasi ──
                    perlu_followup, prio_lvl = get_followup_status(pred, proses)
                    prio_txt  = PRIORITY_LABEL[prio_lvl][0]

                    ap        = ACTION_PLAN.get(pred, ACTION_PLAN['Bukan Target'])
                    rek_text  = ap['actions'][0] if ap['actions'] else '-'

                    results.append({
                        'Prediksi Jenis Market' : pred,
                        'Perlu Follow Up'       : 'Ya' if perlu_followup else 'Tidak',
                        'Prioritas Follow Up'   : prio_txt,
                        'Tingkat Keyakinan (%)' : round(top_conf, 1),
                        'Rekomendasi Utama'     : rek_text,
                        '_prio_sort'            : prio_lvl,
                    })
                    progress.progress((i + 1) / total)

                progress.empty()
                df_result = pd.concat([df_b.reset_index(drop=True), pd.DataFrame(results)], axis=1)
                # Urutkan: yang PERLU follow up & paling urgent ditampilkan paling atas
                df_result = df_result.sort_values('_prio_sort').drop(columns=['_prio_sort']).reset_index(drop=True)

                # ── SUMMARY STATS ──
                counts = df_result['Prediksi Jenis Market'].value_counts()
                total_leads = len(df_result)
                n_client = counts.get('Client', 0)
                n_hot    = counts.get('Hot/Prospect', 0)
                n_warm   = counts.get('Warm', 0)
                n_cold   = counts.get('Cold/No Respond', 0)
                n_bukan  = counts.get('Bukan Target', 0)
                n_followup = int((df_result['Perlu Follow Up'] == 'Ya').sum())

                st.markdown("---")
                st.markdown('<div class="section-title">Ringkasan Hasil Prediksi</div>', unsafe_allow_html=True)

                s1, s2, s3, s4, s5, s6 = st.columns(6)
                s1.markdown(f'<div class="metric-card"><div class="value">{total_leads}</div><div class="label">Total Leads</div></div>', unsafe_allow_html=True)
                s2.markdown(f'<div class="metric-card"><div class="value" style="color:#2ecc71;">{n_client}</div><div class="label">Client</div></div>', unsafe_allow_html=True)
                s3.markdown(f'<div class="metric-card"><div class="value" style="color:#e74c3c;">{n_hot}</div><div class="label">Hot/Prospect</div></div>', unsafe_allow_html=True)
                s4.markdown(f'<div class="metric-card"><div class="value" style="color:#f39c12;">{n_warm}</div><div class="label">Warm</div></div>', unsafe_allow_html=True)
                s5.markdown(f'<div class="metric-card"><div class="value" style="color:#3498db;">{n_cold}</div><div class="label">Cold</div></div>', unsafe_allow_html=True)
                s6.markdown(f'<div class="metric-card"><div class="value" style="color:#c0392b;">{n_followup}</div><div class="label">Perlu Follow Up</div></div>', unsafe_allow_html=True)

                # ── TABS: Tabel | Segmentasi Blasting ──
                st.markdown("<br>", unsafe_allow_html=True)
                tab1, tab2, tab3 = st.tabs([" Daftar Prioritas", " Distribusi Segmen", " Segmentasi Blasting"])

                with tab1:
                    st.markdown('<div class="section-title">Leads diurutkan berdasarkan prioritas follow-up</div>', unsafe_allow_html=True)
                    st.caption(
                        "Kolom **Perlu Follow Up** = 'Ya' hanya untuk leads yang jenis_market-nya "
                        "Hot/Prospect, Warm, atau Cold/No Respond DAN Proses Registrasi-nya masih "
                        "berstatus 'Follow Up'. Leads dengan jenis_market Client, Bukan Target, "
                        "atau Proses Registrasi yang sudah selesai otomatis 'Tidak'."
                    )
                    st.dataframe(df_result.drop(columns=['Rekomendasi Utama'], errors='ignore'),
                                 use_container_width=True)

                    col_dl1, col_dl2, col_dl3 = st.columns(3)
                    with col_dl1:
                        buf = io.BytesIO()
                        df_result.to_excel(buf, index=False)
                        buf.seek(0)
                        st.download_button(
                            "⬇ Download Semua Hasil (.xlsx)",
                            buf, f"dcc_hasil_prediksi_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                            mime="application/vnd.ms-excel", use_container_width=True
                        )
                    with col_dl2:
                        df_followup = df_result[df_result['Perlu Follow Up'] == 'Ya']
                        if not df_followup.empty:
                            buf2 = io.BytesIO()
                            df_followup.to_excel(buf2, index=False)
                            buf2.seek(0)
                            st.download_button(
                                f" Download Perlu Follow Up/Blasting ({len(df_followup)} data)",
                                buf2, f"dcc_perlu_followup_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                                mime="application/vnd.ms-excel", use_container_width=True
                            )
                        else:
                            st.caption("Tidak ada leads yang perlu di-follow up/blasting saat ini.")
                    with col_dl3:
                        df_skip = df_result[df_result['Perlu Follow Up'] == 'Tidak']
                        if not df_skip.empty:
                            buf3 = io.BytesIO()
                            df_skip.to_excel(buf3, index=False)
                            buf3.seek(0)
                            st.download_button(
                                f" Download Tidak Perlu Follow Up ({len(df_skip)} data)",
                                buf3, f"dcc_skip_followup_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                                mime="application/vnd.ms-excel", use_container_width=True
                            )

                with tab2:
                    fig2, axes = plt.subplots(1, 2, figsize=(12, 4.5))
                    # Pie chart
                    pie_labels = counts.index.tolist()
                    pie_vals   = counts.values.tolist()
                    pie_colors = [CLASS_STYLE.get(l, ('', '#ccc'))[1] for l in pie_labels]
                    axes[0].pie(pie_vals, labels=pie_labels, colors=pie_colors,
                                autopct='%1.1f%%', startangle=90,
                                textprops={'fontsize': 9})
                    axes[0].set_title('Komposisi Segmen Leads', fontweight='bold', fontsize=11)

                    # Bar chart sorted by priority
                    ordered_classes = ['Client', 'Hot/Prospect', 'Warm', 'Cold/No Respond', 'Bukan Target']
                    ordered_vals    = [counts.get(c, 0) for c in ordered_classes]
                    ordered_colors  = [CLASS_STYLE.get(c, ('', '#ccc'))[1] for c in ordered_classes]
                    bars = axes[1].bar(ordered_classes, ordered_vals,
                                       color=ordered_colors, edgecolor='none', alpha=0.87)
                    axes[1].set_title('Jumlah per Segmen', fontweight='bold', fontsize=11)
                    axes[1].set_ylabel('Jumlah Leads', fontsize=9)
                    axes[1].tick_params(axis='x', labelsize=8, rotation=10)
                    axes[1].spines['top'].set_visible(False)
                    axes[1].spines['right'].set_visible(False)
                    for bar, val in zip(bars, ordered_vals):
                        if val > 0:
                            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                                         str(val), ha='center', fontsize=9, fontweight='700')
                    plt.tight_layout()
                    st.pyplot(fig2, use_container_width=True)

                with tab3:
                    st.markdown('<div class="section-title">Template Blasting per Segmen — Salin dan Kirim via WA Blast / CRM</div>', unsafe_allow_html=True)
                    st.caption(
                        "Hanya leads dengan status **Perlu Follow Up = Ya** yang ditampilkan di sini. "
                        "Leads dengan jenis_market Client / Bukan Target, atau Proses Registrasi yang "
                        "sudah selesai, tidak dimasukkan ke segmentasi blasting."
                    )

                    seg_with_followup = [
                        seg for seg in ['Hot/Prospect', 'Warm', 'Cold/No Respond']
                        if not df_result[
                            (df_result['Prediksi Jenis Market'] == seg) &
                            (df_result['Perlu Follow Up'] == 'Ya')
                        ].empty
                    ]

                    if not seg_with_followup:
                        st.info("Tidak ada leads yang perlu di-follow up/blasting pada batch ini. 🎉")

                    for seg in ['Hot/Prospect', 'Warm', 'Cold/No Respond']:
                        ap  = ACTION_PLAN[seg]
                        grp = df_result[
                            (df_result['Prediksi Jenis Market'] == seg) &
                            (df_result['Perlu Follow Up'] == 'Ya')
                        ]
                        if grp.empty:
                            continue

                        # Build name list
                        if bm_nama != "— pilih —" and bm_nama in grp.columns:
                            names = grp[bm_nama].fillna('').astype(str).tolist()
                        else:
                            names = [f"Leads #{i+1}" for i in range(len(grp))]

                        if bm_telp != "— pilih —" and bm_telp in grp.columns:
                            phones = grp[bm_telp].fillna('').astype(str).tolist()
                        else:
                            phones = ['-'] * len(grp)

                        style_cls, color = CLASS_STYLE.get(seg, ('result-bukan', '#999'))
                        tag_text, tag_class = ap['tag']

                        with st.expander(f"{tag_text}  ·  {seg}  ({len(grp)} leads)", expanded=(seg == 'Hot/Prospect')):
                            # Contact list
                            st.markdown(f"**Daftar kontak yang masuk segmen ini ({len(grp)} orang):**")
                            contact_df = pd.DataFrame({'Nama': names, 'Nomor Telpon': phones})
                            st.dataframe(contact_df, use_container_width=True, hide_index=True)

                            # Download contact list
                            buf_c = io.BytesIO()
                            contact_df.to_excel(buf_c, index=False)
                            buf_c.seek(0)
                            st.download_button(
                                f"⬇ Download Kontak {seg}",
                                buf_c, f"kontak_{seg.replace('/','-').replace(' ','_')}.xlsx",
                                mime="application/vnd.ms-excel", key=f"dl_contact_{seg}"
                            )

                            st.markdown("---")
                            st.markdown("**Template pesan blasting:**")

                            if ap['blasting']:
                                # Use first name as example
                                sample_name = names[0] if names else "Calon Mahasiswa"
                                msg_preview = ap['blasting'].replace('{nama}', sample_name)
                                st.markdown('<div class="blast-box">', unsafe_allow_html=True)
                                st.markdown(f'<pre>{msg_preview}</pre>', unsafe_allow_html=True)
                                st.markdown('</div>', unsafe_allow_html=True)
                                st.caption(" Template di atas menggunakan nama pertama dari daftar sebagai contoh. Sesuaikan [LINK], [TANGGAL], dan detail program sebelum blasting.")

                                # Generate per-person messages as downloadable text
                                all_msgs = []
                                for n, p in zip(names, phones):
                                    personal_msg = ap['blasting'].replace('{nama}', n if n else 'Kak')
                                    all_msgs.append(f"=== {n} | {p} ===\n{personal_msg}\n")
                                full_txt = "\n".join(all_msgs)
                                st.download_button(
                                    f" Download Pesan Personal ({len(grp)} pesan)",
                                    full_txt.encode('utf-8'),
                                    f"pesan_{seg.replace('/','-').replace(' ','_')}.txt",
                                    mime="text/plain", key=f"dl_msg_{seg}"
                                )
                            else:
                                st.info("Segmen ini tidak memerlukan blasting.")

                            st.markdown("---")
                            st.markdown("**Langkah tindak lanjut:**")
                            for act in ap['actions']:
                                st.markdown(f"- {act}")

        except Exception as e:
            st.error(f"Error: {e}")
            import traceback
            st.code(traceback.format_exc())


# ══════════════════════════════════════════════
# PAGE: EVALUASI MODEL
# ══════════════════════════════════════════════
elif page == "Evaluasi Model":
    st.markdown("""
    <div class="page-header">
        <h2>Evaluasi Model</h2>
        <p>Performa dan metrik Decision Tree yang telah dilatih</p>
    </div>
    """, unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("Latih model terlebih dahulu.")
        st.stop()

    cfg = st.session_state.config
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="metric-card"><div class="value">{cfg["accuracy"]*100:.1f}%</div><div class="label">Test Accuracy</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="metric-card"><div class="value">{cfg["cv_mean"]*100:.1f}%</div><div class="label">CV Mean (10-Fold)</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="metric-card"><div class="value">±{cfg["cv_std"]*100:.1f}%</div><div class="label">CV Std Dev</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="metric-card"><div class="value">{cfg["n_train"]+cfg["n_test"]:,}</div><div class="label">Total Data</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "Feature Importance"])

    with tab1:
        cm     = np.array(cfg['cm'])
        labels = cfg['target_classes']
        fig, ax = plt.subplots(figsize=(7, 5))
        disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        disp.plot(ax=ax, colorbar=True, cmap='Purples')
        ax.set_title(f"Confusion Matrix — Akurasi {cfg['accuracy']*100:.2f}%",
                     fontweight='bold', fontsize=11)
        plt.xticks(rotation=15, fontsize=8.5)
        plt.yticks(fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    with tab2:
        report = cfg['report']
        rows = []
        for cls in labels:
            if cls in report:
                r = report[cls]
                rows.append({
                    'Kelas'    : cls,
                    'Precision': f"{r['precision']:.3f}",
                    'Recall'   : f"{r['recall']:.3f}",
                    'F1-Score' : f"{r['f1-score']:.3f}",
                    'Support'  : int(r['support']),
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab3:
        feat_labels = [f.replace('_', ' ').title() for f in cfg['features']]
        fi  = np.array(cfg['feature_importance'])
        idx = np.argsort(fi)[::-1]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        palette = ['#5b4fcf', '#7b6fdf', '#9b8fef', '#bbaff0']
        ax.bar([feat_labels[i] for i in idx], fi[idx], color=palette[:len(idx)], edgecolor='none')
        ax.set_ylabel('Importance Score', fontsize=9)
        ax.set_title('Feature Importance', fontweight='bold', fontsize=11)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=9)
        for i, v in enumerate(fi[idx]):
            ax.text(i, v + 0.005, f'{v:.3f}', ha='center', fontweight='600', fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    with st.expander("Hyperparameter Terbaik (GridSearchCV)"):
        st.json(cfg['best_params'])


# ══════════════════════════════════════════════
# PAGE: VISUALISASI POHON
# ══════════════════════════════════════════════
elif page == "Visualisasi Pohon":
    st.markdown("""
    <div class="page-header">
        <h2>Visualisasi Decision Tree</h2>
        <p>Struktur dan alur pengambilan keputusan model</p>
    </div>
    """, unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("Latih model terlebih dahulu.")
        st.stop()

    model  = st.session_state.model
    cfg    = st.session_state.config
    feat_l = [f.replace('_', ' ').title() for f in cfg['features']]
    max_d  = st.slider("Kedalaman pohon yang ditampilkan", 1, 6, 4)

    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(model, feature_names=feat_l, class_names=cfg['target_classes'],
              filled=True, rounded=True, max_depth=max_d, fontsize=8, ax=ax)
    ax.set_title("Decision Tree — Prediksi Konversi Calon Mahasiswa DCC",
                 fontsize=13, fontweight='bold', pad=16)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    with st.expander("Representasi Teks Pohon"):
        st.text(export_text(model, feature_names=feat_l, max_depth=max_d))


# ══════════════════════════════════════════════
# PAGE: UNDUH MODEL
# ══════════════════════════════════════════════
elif page == "Unduh Model":
    st.markdown("""
    <div class="page-header">
        <h2>Unduh Model</h2>
        <p>Export model terlatih beserta encoder dan konfigurasi</p>
    </div>
    """, unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("Latih model terlebih dahulu.")
        st.stop()

    import shutil, tempfile
    st.markdown('<div class="section-title">Isi Paket Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="step-box">decision_tree_model.pkl — model Decision Tree yang telah dilatih</div>
    <div class="step-box">encoders.pkl — encoder untuk setiap fitur dan label target</div>
    <div class="step-box">feature_values.json — nilai valid untuk setiap fitur input</div>
    <div class="step-box">config.json — hyperparameter, metrik evaluasi, dan konfigurasi lengkap</div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        joblib.dump(st.session_state.model,    os.path.join(tmpdir, 'decision_tree_model.pkl'))
        joblib.dump(st.session_state.encoders, os.path.join(tmpdir, 'encoders.pkl'))
        with open(os.path.join(tmpdir, 'feature_values.json'), 'w', encoding='utf-8') as f:
            json.dump(st.session_state.feature_values, f, ensure_ascii=False, indent=2)
        cfg_save = {k: v for k, v in st.session_state.config.items() if k != 'cm'}
        with open(os.path.join(tmpdir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(cfg_save, f, ensure_ascii=False, indent=2)

        zip_path = os.path.join(tempfile.gettempdir(), 'dcc_model_package')
        shutil.make_archive(zip_path, 'zip', tmpdir)
        with open(zip_path + '.zip', 'rb') as zf:
            st.download_button(
                "⬇ Download dcc_model_package.zip",
                zf.read(), "dcc_model_package.zip",
                mime="application/zip",
                use_container_width=True,
                type="primary",
            )