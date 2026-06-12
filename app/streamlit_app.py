"""
Water Potability Prediction — Aplikasi Streamlit REDESIGN UNGU
Athalla Rizqy Erlangga (241730077) | UAS Kecerdasan Buatan
UIN Sultan Maulana Hasanuddin Banten
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib

warnings.filterwarnings("ignore")

# ── Path Setup ─────────────────────────────────────────────────────────────
def find_base_dir():
    candidates = [
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        os.path.dirname(os.path.abspath(__file__)),
        os.getcwd(),
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "06_Model")):
            return c
        if os.path.exists(os.path.join(c, "04_Dataset")):
            return c
    return candidates[0]

BASE_DIR  = find_base_dir()
MODEL_DIR = os.path.join(BASE_DIR, "06_Model")
PROC_DIR  = os.path.join(BASE_DIR, "04_Dataset", "Processed_Dataset")
VIS_DIR   = os.path.join(BASE_DIR, "08_Visualisasi")
EXP_DIR   = os.path.join(BASE_DIR, "07_Hasil_Eksperimen")
RAW_PATH  = os.path.join(BASE_DIR, "04_Dataset", "Raw_Dataset", "water_potability.csv")

# ── Auto-Train Pipeline (untuk Streamlit Cloud) ────────────────────────────
def auto_train_pipeline(status_placeholder):
    """Jalankan pipeline otomatis jika model belum ada (untuk cloud deployment)."""
    import urllib.request
    from sklearn.experimental import enable_iterative_imputer  # noqa
    from sklearn.impute import IterativeImputer
    from sklearn.preprocessing import RobustScaler
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    RANDOM_STATE = 42
    FEATURES_LOCAL = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
                      "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    os.makedirs(EXP_DIR, exist_ok=True)

    # 1. Download dataset jika belum ada
    if not os.path.exists(RAW_PATH):
        status_placeholder.info("⬇️ Mengunduh dataset Water Potability...")
        mirror = "https://raw.githubusercontent.com/MainakRepositor/Datasets/master/water_potability.csv"
        try:
            urllib.request.urlretrieve(mirror, RAW_PATH)
        except Exception as e:
            status_placeholder.error(f"Gagal unduh dataset: {e}")
            return False

    # 2. Load & preprocess
    status_placeholder.info("🧊 Preprocessing dengan MICE Imputation...")
    df = pd.read_csv(RAW_PATH)
    X_raw = df[FEATURES_LOCAL].values
    y = df["Potability"].values

    mice = IterativeImputer(max_iter=10, random_state=RANDOM_STATE, verbose=0)
    X_imputed = mice.fit_transform(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    preprocessor = {"imputer": mice, "scaler": scaler, "features": FEATURES_LOCAL}
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.pkl"))

    np.save(os.path.join(PROC_DIR, "X_train.npy"), X_train_s)
    np.save(os.path.join(PROC_DIR, "X_test.npy"),  X_test_s)
    np.save(os.path.join(PROC_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROC_DIR, "y_test.npy"),  y_test)

    # 3. Train XGBoost + Optuna (20 trial agar cepat di cloud)
    status_placeholder.info("⚡ Melatih XGBoost + Optuna (20 trial)...")
    from sklearn.metrics import roc_auc_score

    def xgb_obj(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": RANDOM_STATE, "verbosity": 0,
        }
        m = XGBClassifier(**params)
        m.fit(X_train_s, y_train)
        return roc_auc_score(y_test, m.predict_proba(X_test_s)[:, 1])

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(xgb_obj, n_trials=20)

    best_xgb = XGBClassifier(**study.best_params, random_state=RANDOM_STATE, verbosity=0)
    best_xgb.fit(X_train_s, y_train)

    y_pred = best_xgb.predict(X_test_s)
    y_prob = best_xgb.predict_proba(X_test_s)[:, 1]

    from sklearn.metrics import accuracy_score, f1_score
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc":  round(float(roc_auc_score(y_test, y_prob)), 4),
        "train_time_s": 0.0,
    }

    joblib.dump(best_xgb, os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(best_xgb, os.path.join(MODEL_DIR, "xgb_optuna.pkl"))

    # Baseline cepat
    lr = LogisticRegression(max_iter=500, random_state=RANDOM_STATE)
    lr.fit(X_train_s, y_train)
    joblib.dump(lr, os.path.join(MODEL_DIR, "baseline_lr.pkl"))

    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_optuna.pkl"))

    # Metadata
    metadata = {
        "best_model_name": "XGBoost (Optuna)",
        "best_model_file": "xgb_optuna.pkl",
        "metrics": {"XGBoost (Optuna)": metrics},
        "features": FEATURES_LOCAL,
    }
    with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Comparison CSV
    df_cmp = pd.DataFrame([{
        "Model": "XGBoost (Optuna)",
        "Accuracy": metrics["accuracy"],
        "F1-Score": metrics["f1_score"],
        "ROC-AUC": metrics["roc_auc"],
        "Train Time (s)": 0.0,
    }])
    df_cmp.to_csv(os.path.join(EXP_DIR, "model_comparison.csv"), index=False)

    status_placeholder.success("Model siap digunakan!")
    return True


FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

FEATURE_DESC = {
    "ph":              ("pH Air",         "0 – 14",   "Tingkat keasaman/kebasaan. WHO: 6.5–8.5"),
    "Hardness":        ("Kekerasan",      "mg/L",     "Kandungan mineral Ca & Mg"),
    "Solids":          ("TDS",            "ppm",      "Total dissolved solids. Ideal <500 ppm"),
    "Chloramines":     ("Kloramina",      "ppm",      "Klorin + amonia sebagai desinfektan"),
    "Sulfate":         ("Sulfat",         "mg/L",     "Ion sulfat. Batas WHO: 250 mg/L"),
    "Conductivity":    ("Konduktivitas",  "uS/cm",    "Kemampuan menghantarkan listrik"),
    "Organic_carbon":  ("Karbon Organik", "ppm",      "Senyawa organik terlarut"),
    "Trihalomethanes": ("Trihalometan",   "ug/L",     "Produk sampingan klorinasi"),
    "Turbidity":       ("Kekeruhan",      "NTU",      "Kejernihan air. Ideal <4 NTU"),
}

FEATURE_ICONS = {
    "ph":              "⚗️",
    "Hardness":        "🪨",
    "Solids":          "🧂",
    "Chloramines":     "🧪",
    "Sulfate":         "🌋",
    "Conductivity":    "⚡",
    "Organic_carbon":  "🍃",
    "Trihalomethanes": "☁️",
    "Turbidity":       "🌊",
}

FEATURE_RANGES = {
    "ph":              (0.0,    14.0,   7.0,     0.01),
    "Hardness":        (50.0,   350.0,  196.0,   0.5),
    "Solids":          (1000.0, 60000.0,20000.0, 100.0),
    "Chloramines":     (1.0,    14.0,   7.0,     0.1),
    "Sulfate":         (100.0,  500.0,  368.0,   0.5),
    "Conductivity":    (100.0,  800.0,  400.0,   1.0),
    "Organic_carbon":  (2.0,    30.0,   14.0,    0.1),
    "Trihalomethanes": (1.0,    125.0,  66.0,    0.5),
    "Turbidity":       (1.0,    7.0,    3.99,    0.01),
}

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AquaML — Water Quality AI | 241730077",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS UNGU PREMIUM THEME ──────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Orbitron:wght@700;900&display=swap');

  * { font-family: 'Space Grotesk', sans-serif; box-sizing: border-box; }

  /* ── BACKGROUND ── */
  .stApp {
    background: radial-gradient(ellipse at 20% 10%, #1a0533 0%, #0d0119 40%, #0a0015 70%, #050010 100%);
    min-height: 100vh;
  }

  /* ── SIDEBAR ── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #120025 0%, #1e0040 50%, #120025 100%) !important;
    border-right: 1px solid rgba(167,139,250,0.25) !important;
  }
  section[data-testid="stSidebar"] * { color: #c4b5fd !important; }

  /* ── GLASSMORPHISM CARDS ── */
  .glass-card {
    background: linear-gradient(135deg, rgba(139,92,246,0.12) 0%, rgba(88,28,135,0.08) 100%);
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 20px;
    padding: 22px 26px;
    margin: 10px 0;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
  }
  .glass-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(216,180,254,0.6), transparent);
  }
  .glass-card:hover {
    transform: translateY(-3px);
    border-color: rgba(216,180,254,0.4);
    box-shadow: 0 12px 40px rgba(139,92,246,0.2);
  }

  /* ── HERO TITLE ── */
  .hero-brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 3.2rem;
    font-weight: 900;
    background: linear-gradient(135deg, #e879f9, #a855f7, #7c3aed, #c026d3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    text-shadow: none;
    letter-spacing: -1px;
  }
  .hero-sub {
    font-size: 1.05rem;
    color: #c4b5fd;
    margin-top: 6px;
    font-weight: 400;
    letter-spacing: 0.5px;
  }

  /* ── SECTION HEADER ── */
  .sec-head {
    font-size: 1.1rem;
    font-weight: 700;
    color: #e879f9;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 28px 0 14px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(232,121,249,0.2);
    letter-spacing: 0.5px;
    text-transform: uppercase;
  }

  /* ── BADGES ── */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 14px;
    border-radius: 50px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px;
    letter-spacing: 0.3px;
  }
  .badge-purple { background: rgba(139,92,246,0.2); color: #c4b5fd; border: 1px solid rgba(139,92,246,0.4); }
  .badge-pink   { background: rgba(236,72,153,0.15); color: #f9a8d4; border: 1px solid rgba(236,72,153,0.35); }
  .badge-violet { background: rgba(167,139,250,0.15); color: #ddd6fe; border: 1px solid rgba(167,139,250,0.35); }
  .badge-fuchsia{ background: rgba(232,121,249,0.15); color: #f5d0fe; border: 1px solid rgba(232,121,249,0.35); }

  /* ── RESULT CARDS ── */
  .result-safe {
    background: linear-gradient(135deg, rgba(139,92,246,0.2) 0%, rgba(109,40,217,0.15) 100%);
    border: 2px solid rgba(167,139,250,0.6);
    border-radius: 24px;
    padding: 36px 28px;
    text-align: center;
    animation: purplePulse 2.5s infinite;
    position: relative;
    overflow: hidden;
  }
  .result-safe::after {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 50% 0%, rgba(216,180,254,0.15), transparent 60%);
  }
  @keyframes purplePulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(167,139,250,0.3), inset 0 0 30px rgba(139,92,246,0.05); }
    50%       { box-shadow: 0 0 30px 10px rgba(139,92,246,0.15), inset 0 0 50px rgba(139,92,246,0.1); }
  }

  .result-unsafe {
    background: linear-gradient(135deg, rgba(236,72,153,0.15) 0%, rgba(185,28,105,0.1) 100%);
    border: 2px solid rgba(249,168,212,0.5);
    border-radius: 24px;
    padding: 36px 28px;
    text-align: center;
    animation: pinkPulse 2.5s infinite;
  }
  @keyframes pinkPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(236,72,153,0.3); }
    50%       { box-shadow: 0 0 25px 8px rgba(236,72,153,0.12); }
  }

  /* ── INFO BOX ── */
  .info-box {
    background: rgba(88,28,135,0.15);
    border-left: 3px solid #a855f7;
    border-radius: 0 12px 12px 0;
    padding: 14px 18px;
    margin: 10px 0;
    color: #c4b5fd;
    font-size: 0.9rem;
    line-height: 1.7;
  }

  /* ── PARAMETER CARD ── */
  .param-card {
    background: linear-gradient(135deg, rgba(88,28,135,0.18) 0%, rgba(49,10,101,0.12) 100%);
    border: 1px solid rgba(139,92,246,0.2);
    border-radius: 16px;
    padding: 18px 20px;
    margin: 6px 0;
    transition: border-color 0.3s;
  }
  .param-card:hover { border-color: rgba(216,180,254,0.4); }
  .param-icon { font-size: 1.6rem; margin-bottom: 4px; }
  .param-label { color: #ddd6fe; font-weight: 600; font-size: 0.9rem; }
  .param-unit  { color: #9061f9; font-size: 0.75rem; }

  /* ── OVERRIDE STREAMLIT ELEMENTS ── */
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #a855f7, #c026d3) !important;
    color: white !important;
    border: none !important;
    border-radius: 50px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.65rem 2.5rem !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    transition: all 0.3s ease !important;
    width: 100%;
    box-shadow: 0 4px 20px rgba(139,92,246,0.4) !important;
  }
  .stButton > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 10px 35px rgba(139,92,246,0.5) !important;
  }

  .stSlider > div > div > div { background: rgba(139,92,246,0.4) !important; }
  .stSlider > div > div > div > div { background: #a855f7 !important; }

  .stTabs [data-baseweb="tab-list"] {
    background: rgba(49,10,101,0.4);
    border-radius: 50px;
    padding: 4px;
    border: 1px solid rgba(139,92,246,0.2);
    gap: 2px;
  }
  .stTabs [data-baseweb="tab"] {
    color: #9061f9 !important;
    border-radius: 50px !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #a855f7) !important;
    color: white !important;
  }

  div[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(88,28,135,0.2), rgba(49,10,101,0.15));
    border: 1px solid rgba(139,92,246,0.2);
    border-radius: 16px;
    padding: 14px;
  }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e879f9 !important;
    font-weight: 700 !important;
  }
  div[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    color: #c4b5fd !important;
  }

  .stSelectbox > div > div {
    background: rgba(49,10,101,0.4) !important;
    border: 1px solid rgba(139,92,246,0.3) !important;
    border-radius: 12px !important;
    color: #ddd6fe !important;
  }

  h1, h2, h3, h4, h5 { color: #e9d5ff !important; }
  p, li { color: #c4b5fd; }
  .stMarkdown { color: #c4b5fd; }

  div.stSuccess { background: rgba(139,92,246,0.15) !important; border: 1px solid rgba(167,139,250,0.35) !important; color: #ddd6fe !important; }
  div.stError   { background: rgba(236,72,153,0.12) !important; border: 1px solid rgba(249,168,212,0.3) !important; }
  div.stInfo    { background: rgba(88,28,135,0.15)  !important; border: 1px solid rgba(139,92,246,0.3) !important; }
  div.stWarning { background: rgba(217,119,6,0.1)   !important; border: 1px solid rgba(251,191,36,0.25) !important; }

  .stDataFrame { border: 1px solid rgba(139,92,246,0.2) !important; border-radius: 12px; }

  /* ── SIDEBAR LOGO ── */
  .sidebar-logo {
    text-align: center;
    padding: 20px 0 10px 0;
  }
  .sidebar-logo .logo-icon {
    font-size: 3.5rem;
    display: block;
    filter: drop-shadow(0 0 16px rgba(216,180,254,0.6));
    animation: floatLogo 3s ease-in-out infinite;
  }
  @keyframes floatLogo {
    0%, 100% { transform: translateY(0px); }
    50%       { transform: translateY(-6px); }
  }
  .sidebar-logo .logo-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #c4b5fd !important;
    letter-spacing: 2px;
    margin-top: 6px;
  }
  .sidebar-logo .logo-sub {
    font-size: 0.7rem;
    color: #7c3aed !important;
    letter-spacing: 1px;
    text-transform: uppercase;
  }

  /* ── GLOW LINE ── */
  .glow-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #a855f7, #e879f9, #a855f7, transparent);
    margin: 20px 0;
    border: none;
    opacity: 0.5;
  }

  /* ── NAV ITEMS ── */
  .stRadio > div { gap: 6px !important; }
  .stRadio label {
    background: rgba(49,10,101,0.3) !important;
    border: 1px solid rgba(139,92,246,0.15) !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
    transition: all 0.2s !important;
    cursor: pointer !important;
  }
  .stRadio label:hover {
    border-color: rgba(167,139,250,0.4) !important;
    background: rgba(88,28,135,0.25) !important;
  }

  /* ── SCROLLBAR ── */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0a0015; }
  ::-webkit-scrollbar-thumb { background: #7c3aed; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="🔮 Memuat model AI...")
def load_model_assets():
    prep_path  = os.path.join(MODEL_DIR, "preprocessor.pkl")
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    meta_path  = os.path.join(MODEL_DIR, "model_metadata.json")
    result = {"ready": False, "error": None}
    if not os.path.exists(prep_path):
        result["error"] = f"preprocessor.pkl tidak ditemukan di {MODEL_DIR}"
        return result
    if not os.path.exists(model_path):
        result["error"] = f"best_model.pkl tidak ditemukan di {MODEL_DIR}"
        return result
    try:
        from sklearn.experimental import enable_iterative_imputer  # noqa
        result["preprocessor"] = joblib.load(prep_path)
        result["model"]        = joblib.load(model_path)
        result["ready"]        = True
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                result["metadata"] = json.load(f)
    except Exception as e:
        result["error"] = str(e)
    return result

@st.cache_data
def load_dataset():
    if os.path.exists(RAW_PATH):
        return pd.read_csv(RAW_PATH)
    return None

@st.cache_data
def load_comparison():
    cmp_path = os.path.join(EXP_DIR, "model_comparison.csv")
    if os.path.exists(cmp_path):
        return pd.read_csv(cmp_path)
    return None

def plotly_purple():
    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor":  "rgba(14,3,30,0.6)",
        "font": {"color": "#e9d5ff", "family": "Space Grotesk"},
        "xaxis": {"gridcolor": "#1e0040", "linecolor": "#3b0764", "zerolinecolor": "#3b0764"},
        "yaxis": {"gridcolor": "#1e0040", "linecolor": "#3b0764", "zerolinecolor": "#3b0764"},
    }

def make_gauge(prob: float, label: str) -> go.Figure:
    is_safe = label.startswith("Layak") or "Layak" in label
    color = "#a855f7" if is_safe else "#ec4899"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 44, "color": "#e9d5ff", "family": "Orbitron"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1,
                     "tickcolor": "#581c87", "tickfont": {"color": "#9061f9"}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(14,3,30,0.5)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40],   "color": "rgba(236,72,153,0.08)"},
                {"range": [40, 65],  "color": "rgba(168,85,247,0.08)"},
                {"range": [65, 100], "color": "rgba(139,92,246,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#e879f9", "width": 2},
                "thickness": 0.75,
                "value": 50,
            },
        },
        title={"text": label, "font": {"color": "#9061f9", "size": 13, "family": "Space Grotesk"}},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Space Grotesk"},
        height=240,
        margin=dict(l=20, r=20, t=50, b=10),
    )
    return fig

PURPLE_SCALE = [
    [0.0,  "#0d0119"],
    [0.2,  "#2e1065"],
    [0.4,  "#5b21b6"],
    [0.6,  "#7c3aed"],
    [0.8,  "#a855f7"],
    [1.0,  "#e879f9"],
]

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
      <span class="logo-icon">🔮</span>
      <div class="logo-title">AQUA ML</div>
      <div class="logo-sub">Water Quality AI</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    page = st.radio(
        "menu",
        ["🏛️ &nbsp; Beranda",
         "🧬 &nbsp; Prediksi Kualitas",
         "📡 &nbsp; Analisis Model",
         "🎓 &nbsp; Tentang Riset"],
        label_visibility="collapsed"
    )

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:0.78rem; line-height:2.1; padding: 4px 0;">
      <div style="color:#6d28d9; font-size:0.65rem; text-transform:uppercase; letter-spacing:2px; margin-bottom:6px;">▸ PENELITI</div>
      <div style="color:#e9d5ff; font-weight:600;">Athalla Rizqy Erlangga</div>
      <div style="color:#a855f7; font-size:1rem; font-weight:800; letter-spacing:2px;">241730077</div>
      <br>
      <div style="color:#6d28d9; font-size:0.65rem; text-transform:uppercase; letter-spacing:2px; margin-bottom:6px;">▸ INSTITUSI</div>
      <div style="color:#c4b5fd;">UIN SMH Banten</div>
      <div style="color:#c4b5fd;">Teknik Informatika</div>
      <br>
      <div style="color:#6d28d9; font-size:0.65rem; text-transform:uppercase; letter-spacing:2px; margin-bottom:6px;">▸ DATASET</div>
      <div style="color:#c4b5fd;">Water Potability</div>
      <div style="color:#c4b5fd;">Kaggle · 3,276 records</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;">
      <div style="display:inline-flex; align-items:center; gap:6px;
           background: rgba(139,92,246,0.15); border: 1px solid rgba(139,92,246,0.3);
           border-radius:50px; padding: 6px 14px; font-size:0.72rem; color:#c4b5fd;">
        <span>⚡</span> Powered by XGBoost + Optuna
      </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN: BERANDA
# ═══════════════════════════════════════════════════════════════════════════════
if "Beranda" in page:

    # Hero
    st.markdown("""
    <div style="padding: 10px 0 4px 0;">
      <div class="hero-brand">AQUA<span style="color:#e879f9;">ML</span></div>
      <div style="font-family:'Orbitron',sans-serif; font-size:0.85rem; color:#6d28d9;
           letter-spacing:4px; text-transform:uppercase; margin-top:2px;">
        Water Quality Intelligence System
      </div>
      <div class="hero-sub" style="margin-top:12px; max-width:600px;">
        Sistem prediksi kelayakan air minum berbasis Machine Learning menggunakan
        <strong style="color:#e879f9;">MICE Imputation</strong> &amp;
        <strong style="color:#a855f7;">Ensemble + Optuna HPO</strong>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Tech badges
    st.markdown("""
    <div style="margin: 16px 0 24px 0; display:flex; flex-wrap:wrap; gap:6px;">
      <span class="badge badge-purple">🧬 3,276 Sampel</span>
      <span class="badge badge-fuchsia">🎯 Binary Classification</span>
      <span class="badge badge-violet">🤖 XGBoost + RandomForest</span>
      <span class="badge badge-pink">⚡ Optuna HPO</span>
      <span class="badge badge-purple">🧊 MICE Imputation</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # Stats row
    df = load_dataset()
    assets = load_model_assets()

    col1, col2, col3, col4 = st.columns(4)
    if df is not None:
        with col1:
            st.metric("🔬 Total Sampel", f"{len(df):,}")
        with col2:
            layak = (df["Potability"] == 1).sum()
            st.metric("✅ Layak Minum", f"{layak:,}", delta=f"{layak/len(df)*100:.1f}%")
        with col3:
            tidak = (df["Potability"] == 0).sum()
            st.metric("⛔ Tidak Layak", f"{tidak:,}", delta=f"-{tidak/len(df)*100:.1f}%", delta_color="inverse")
        with col4:
            st.metric("🔧 Missing Ditangani", "1,434", delta="via MICE")

    # Status model
    st.markdown('<div class="sec-head">⚡ Status Sistem AI</div>', unsafe_allow_html=True)
    if assets["ready"]:
        meta = assets.get("metadata", {})
        best_name = meta.get("best_model_name", "Model Terbaik")
        st.success(f"🔮 Model **{best_name}** aktif & siap prediksi")
        if "metrics" in meta and best_name in meta["metrics"]:
            bm = meta["metrics"][best_name]
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("🎯 Accuracy", f"{bm.get('accuracy',0):.4f}")
            with c2: st.metric("📊 F1-Score", f"{bm.get('f1_score',0):.4f}")
            with c3: st.metric("📈 ROC-AUC", f"{bm.get('roc_auc',0):.4f}")
    else:
        st.error(f"🚫 Model belum aktif. {assets.get('error','')}")

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # EDA Tabs
    if df is not None:
        st.markdown('<div class="sec-head">🔭 Eksplorasi Dataset</div>', unsafe_allow_html=True)
        tab_dist, tab_corr, tab_box = st.tabs([
            "🥧 Distribusi Kelas", "🌡️ Heatmap Korelasi", "📦 Boxplot Fitur"])

        with tab_dist:
            col_a, col_b = st.columns([1, 2])
            with col_a:
                st.markdown("""
                <div class="glass-card">
                  <div style="color:#e879f9; font-weight:700; margin-bottom:12px; font-size:1rem;">🎯 Class Balance</div>
                  <div style="color:#c4b5fd; font-size:0.9rem; line-height:2.2;">
                    <span style="color:#a855f7;">⬡</span> Tidak Layak (0): <strong style="color:#e9d5ff;">1,998</strong> (61%)<br>
                    <span style="color:#e879f9;">⬡</span> Layak Minum (1): <strong style="color:#e9d5ff;">1,278</strong> (39%)<br><br>
                    <span style="color:#9061f9; font-size:0.8rem;">Rasio 1.56:1 — imbalance ringan</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            with col_b:
                fig_pie = go.Figure(go.Pie(
                    labels=["Tidak Layak (0)", "Layak Minum (1)"],
                    values=[1998, 1278],
                    hole=0.6,
                    marker=dict(
                        colors=["#7c3aed", "#e879f9"],
                        line=dict(color="#0d0119", width=3)
                    ),
                    textfont={"size": 13, "color": "#e9d5ff"},
                ))
                fig_pie.add_annotation(
                    text="3,276<br><span style='font-size:10px'>Sampel</span>",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=18, color="#e9d5ff", family="Orbitron"),
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#e9d5ff", "family": "Space Grotesk"},
                    legend={"font": {"color": "#9061f9"}},
                    height=290, margin=dict(l=0, r=0, t=10, b=0),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        with tab_corr:
            corr = df[FEATURES + ["Potability"]].corr()
            fig_hm = go.Figure(go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.index.tolist(),
                colorscale=PURPLE_SCALE,
                text=[[f"{v:.2f}" for v in row] for row in corr.values],
                texttemplate="%{text}",
                textfont={"size": 9, "color": "#e9d5ff"},
                hoverongaps=False,
                zmin=-1, zmax=1,
            ))
            fig_hm.update_layout(
                **plotly_purple(), height=460,
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        with tab_box:
            feat_sel = st.selectbox("🔎 Pilih parameter:", FEATURES,
                                    format_func=lambda f: f"{FEATURE_ICONS[f]} {FEATURE_DESC[f][0]}",
                                    key="box_feat")
            fig_box = go.Figure()
            violin_colors = [
                ("Tidak Layak", 0, "#7c3aed", "rgba(124,58,237,0.2)"),
                ("Layak Minum", 1, "#e879f9", "rgba(232,121,249,0.2)"),
            ]
            for label, val, line_col, fill_col in violin_colors:
                subset = df[df["Potability"] == val][feat_sel].dropna()
                fig_box.add_trace(go.Violin(
                    y=subset, name=label,
                    box_visible=True, meanline_visible=True,
                    fillcolor=fill_col,
                    line_color=line_col,
                    points="outliers",
                ))
            desc = FEATURE_DESC[feat_sel]
            fig_box.update_layout(
                title=f"{FEATURE_ICONS[feat_sel]} {desc[0]} ({desc[1]}) — {desc[2]}",
                title_font=dict(color="#e9d5ff", size=13),
                **plotly_purple(), height=420,
                legend={"font": {"color": "#9061f9"}},
            )
            st.plotly_chart(fig_box, use_container_width=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # Missing values
    st.markdown('<div class="sec-head">🧊 Penanganan Missing Values — MICE</div>',
                unsafe_allow_html=True)
    col_mv1, col_mv2 = st.columns([2, 1])
    with col_mv1:
        miss_data = {"Fitur": ["ph", "Sulfate", "Trihalomethanes"],
                     "Jumlah": [491, 781, 162], "Persen": [15.0, 23.8, 4.9]}
        df_miss = pd.DataFrame(miss_data)
        fig_miss = go.Figure()
        fig_miss.add_trace(go.Bar(
            x=df_miss["Fitur"], y=df_miss["Persen"],
            marker=dict(
                color=["#7c3aed", "#a855f7", "#c026d3"],
                line=dict(color="#e879f9", width=1)
            ),
            text=[f"<b>{r['Jumlah']}</b> ({r['Persen']}%)" for _, r in df_miss.iterrows()],
            textposition="outside",
            textfont={"color": "#e9d5ff", "size": 11},
        ))
        fig_miss.update_layout(
            title="Missing Values per Fitur (sebelum MICE)",
            title_font=dict(color="#e9d5ff", size=12),
            yaxis_title="Persentase (%)",
            **plotly_purple(), height=300,
            margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig_miss, use_container_width=True)
    with col_mv2:
        st.markdown("""
        <div class="glass-card" style="margin-top:20px;">
          <div style="color:#e879f9; font-weight:700; margin-bottom:12px;">🧊 Kenapa MICE?</div>
          <div style="color:#c4b5fd; font-size:0.85rem; line-height:2;">
            ▸ 38.6% baris memiliki missing value<br>
            ▸ Listwise deletion = data hilang masif<br>
            ▸ Mean/median = abaikan korelasi<br>
            ▸ <strong style="color:#e879f9;">MICE</strong> estimasi via regresi iteratif<br>
            ▸ Memanfaatkan hubungan antar fitur
          </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN: PREDIKSI
# ═══════════════════════════════════════════════════════════════════════════════
elif "Prediksi" in page:

    st.markdown("""
    <div style="padding-bottom:8px;">
      <div class="hero-brand" style="font-size:2.2rem;">🧬 PREDIKSI KUALITAS AIR</div>
      <div class="hero-sub">Masukkan 9 parameter untuk analisis kelayakan air minum secara real-time</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    assets = load_model_assets()
    if not assets["ready"]:
        st.error(f"🚫 Model tidak ditemukan. {assets.get('error','')}")
        st.code("python 05_Source_Code/Script/preprocessing.py\npython 05_Source_Code/Script/train.py")
        st.stop()

    preprocessor = assets["preprocessor"]
    model        = assets["model"]
    scaler       = preprocessor["scaler"]

    st.markdown('<div class="sec-head">🎛️ Parameter Input Air</div>', unsafe_allow_html=True)

    input_values = {}
    cols = st.columns(3)
    feat_groups = [FEATURES[:3], FEATURES[3:6], FEATURES[6:]]

    for col_idx, group in enumerate(feat_groups):
        with cols[col_idx]:
            for feat in group:
                desc = FEATURE_DESC[feat]
                icon = FEATURE_ICONS[feat]
                lo, hi, default, step = FEATURE_RANGES[feat]

                st.markdown(f"""
                <div class="param-card">
                  <div class="param-icon">{icon}</div>
                  <div class="param-label">{desc[0]}</div>
                  <div class="param-unit">{desc[1]} — {desc[2][:35]}...</div>
                </div>
                """, unsafe_allow_html=True)

                val = st.slider(
                    f"_{feat}_",
                    min_value=lo, max_value=hi,
                    value=default, step=step,
                    label_visibility="collapsed",
                    key=f"sl_{feat}"
                )
                input_values[feat] = val

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    btn_col, _ = st.columns([1, 2])
    with btn_col:
        go_btn = st.button("🔮  ANALISIS SEKARANG", key="predict_btn")

    if go_btn:
        X = np.array([[input_values[f] for f in FEATURES]])
        X_scaled = scaler.transform(X)
        pred = int(model.predict(X_scaled)[0])
        prob = model.predict_proba(X_scaled)[0]
        prob_layak = float(prob[1])
        prob_tidak = float(prob[0])

        st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">🔭 Hasil Analisis</div>', unsafe_allow_html=True)

        res_col, g1, g2 = st.columns([2, 1, 1])

        with res_col:
            if pred == 1:
                st.markdown(f"""
                <div class="result-safe">
                  <div style="font-size:4rem; margin-bottom:10px; filter:drop-shadow(0 0 20px rgba(216,180,254,0.8));">🔮</div>
                  <div style="font-family:'Orbitron',sans-serif; font-size:1.6rem; font-weight:900;
                       background:linear-gradient(135deg,#e879f9,#a855f7);
                       -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                       background-clip:text;">AIR LAYAK MINUM</div>
                  <div style="color:#c4b5fd; font-size:0.95rem; margin-top:10px;">
                    Sampel air diprediksi <strong>aman</strong> untuk dikonsumsi
                  </div>
                  <div style="margin-top:18px;">
                    <span class="badge badge-purple">✨ Probabilitas Layak: {prob_layak*100:.1f}%</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-unsafe">
                  <div style="font-size:4rem; margin-bottom:10px;">⚠️</div>
                  <div style="font-family:'Orbitron',sans-serif; font-size:1.6rem; font-weight:900; color:#f9a8d4;">
                    AIR TIDAK LAYAK
                  </div>
                  <div style="color:#c4b5fd; font-size:0.95rem; margin-top:10px;">
                    Sampel air diprediksi <strong>tidak aman</strong> untuk diminum
                  </div>
                  <div style="margin-top:18px;">
                    <span class="badge badge-pink">⛔ Probabilitas Tidak Layak: {prob_tidak*100:.1f}%</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

        with g1:
            st.plotly_chart(make_gauge(prob_layak, "Layak Minum"), use_container_width=True)
        with g2:
            st.plotly_chart(make_gauge(prob_tidak, "Tidak Layak"), use_container_width=True)

        # Summary table
        st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">📋 Ringkasan Parameter</div>', unsafe_allow_html=True)
        df_sum = pd.DataFrame([{
            "Ikon": FEATURE_ICONS[f],
            "Parameter": FEATURE_DESC[f][0],
            "Nilai": f"{input_values[f]:.3f}",
            "Satuan": FEATURE_DESC[f][1],
            "Keterangan": FEATURE_DESC[f][2],
        } for f in FEATURES])
        st.dataframe(df_sum, use_container_width=True, hide_index=True)

    else:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:50px 20px; margin-top:16px;">
          <div style="font-size:4rem; margin-bottom:16px; filter:drop-shadow(0 0 16px rgba(216,180,254,0.5));">🎛️</div>
          <div style="font-family:'Orbitron',sans-serif; font-size:1rem; color:#6d28d9; letter-spacing:2px;">
            ATUR PARAMETER AIR
          </div>
          <div style="color:#7c3aed; margin-top:8px; font-size:0.9rem;">
            Geser slider di atas lalu klik tombol <strong style="color:#a855f7;">ANALISIS SEKARANG</strong>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN: ANALISIS MODEL
# ═══════════════════════════════════════════════════════════════════════════════
elif "Analisis" in page:

    st.markdown("""
    <div style="padding-bottom:8px;">
      <div class="hero-brand" style="font-size:2.2rem;">📡 ANALISIS MODEL</div>
      <div class="hero-sub">Perbandingan performa Baseline vs Metode Usulan dengan visualisasi interaktif</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    df_cmp = load_comparison()

    if df_cmp is None:
        st.warning("⚠️ Data perbandingan belum ada. Jalankan `test.py` dahulu.")
    else:
        # Tabel
        st.markdown('<div class="sec-head">🏆 Tabel Perbandingan Metrik</div>',
                    unsafe_allow_html=True)

        MODEL_ICONS = {
            "Logistic Regression":    "📐",
            "Decision Tree":          "🌲",
            "Random Forest (Optuna)": "🌳",
            "XGBoost (Optuna)":       "⚡",
            "Voting Ensemble":        "🔮",
        }
        df_display = df_cmp.copy()
        df_display.insert(0, "🏷️", [MODEL_ICONS.get(m, "🤖") for m in df_display["Model"]])

        def highlight_best(s):
            max_val = s.max()
            return ["background:rgba(139,92,246,0.3);color:#e879f9;font-weight:800;"
                    if v == max_val else "" for v in s]

        styled = (df_display.style
                  .apply(highlight_best, subset=["Accuracy", "F1-Score", "ROC-AUC"])
                  .format({"Accuracy": "{:.4f}", "F1-Score": "{:.4f}",
                           "ROC-AUC": "{:.4f}", "Train Time (s)": "{:.2f}"}))
        st.dataframe(styled, use_container_width=True, hide_index=True)

        st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">📊 Visualisasi Interaktif</div>',
                    unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["📊 Bar Chart", "🕸️ Radar Chart", "⏱️ Waktu Training"])

        with tab1:
            metrics = ["Accuracy", "F1-Score", "ROC-AUC"]
            colors  = ["#7c3aed", "#a855f7", "#e879f9"]
            fig_bar = go.Figure()
            for metric, color in zip(metrics, colors):
                fig_bar.add_trace(go.Bar(
                    name=metric, x=df_cmp["Model"], y=df_cmp[metric],
                    marker=dict(color=color, opacity=0.85,
                                line=dict(color=color.replace(")", ",0.6)").replace("rgb","rgba")
                                          if "rgb" in color else color, width=1)),
                    text=[f"{v:.4f}" for v in df_cmp[metric]],
                    textposition="outside",
                    textfont={"color": "#e9d5ff", "size": 10},
                ))
            fig_bar.add_hline(y=0.70, line_dash="dash", line_color="#e879f9",
                              annotation_text="🎯 Target 0.70",
                              annotation_font_color="#e879f9")
            fig_bar.update_layout(
                barmode="group", yaxis_range=[0, 1.05],
                **plotly_purple(), height=450,
                legend={"font": {"color": "#9061f9"}},
                margin=dict(t=30, b=80),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with tab2:
            radar_m = ["Accuracy", "F1-Score", "ROC-AUC"]
            r_colors = ["#4c1d95", "#fbbf24", "#7c3aed", "#a855f7", "#e879f9"]
            fig_radar = go.Figure()
            for i, row in df_cmp.iterrows():
                icon = MODEL_ICONS.get(row["Model"], "🤖")
                fig_radar.add_trace(go.Scatterpolar(
                    r=[row[m] for m in radar_m] + [row[radar_m[0]]],
                    theta=radar_m + [radar_m[0]],
                    fill="toself",
                    name=f"{icon} {row['Model']}",
                    line_color=r_colors[i % len(r_colors)],
                    fillcolor=r_colors[i % len(r_colors)],
                    opacity=0.3,
                ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor="rgba(14,3,30,0.6)",
                    radialaxis=dict(visible=True, range=[0, 1],
                                    tickfont={"color": "#9061f9"},
                                    gridcolor="#2e1065"),
                    angularaxis=dict(tickfont={"color": "#e9d5ff"},
                                     gridcolor="#2e1065"),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "#e9d5ff", "family": "Space Grotesk"},
                legend={"font": {"color": "#9061f9"}},
                height=450,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with tab3:
            bar_colors = [MODEL_ICONS.get(m, "🤖") and
                          ("#4c1d95" if "Regression" in m or "Tree" == m.split()[-1]
                           else "#a855f7")
                          for m in df_cmp["Model"]]
            fig_time = go.Figure(go.Bar(
                x=df_cmp["Model"],
                y=df_cmp["Train Time (s)"],
                marker_color=["#4c1d95" if "Regression" in m or m == "Decision Tree"
                               else "#a855f7" for m in df_cmp["Model"]],
                text=[f"⏱ {v:.2f}s" for v in df_cmp["Train Time (s)"]],
                textposition="outside",
                textfont={"color": "#e9d5ff"},
            ))
            fig_time.update_layout(
                title="Waktu Training per Model",
                title_font=dict(color="#e9d5ff"),
                yaxis_title="Detik (s)",
                **plotly_purple(), height=380,
                margin=dict(t=50, b=80),
            )
            st.plotly_chart(fig_time, use_container_width=True)

    # Visualisasi gambar
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-head">🖼️ Visualisasi Hasil (dari Eksperimen)</div>',
                unsafe_allow_html=True)

    vis_files = {
        "🔲 Confusion Matrices":  "confusion_matrices_all.png",
        "📈 ROC Curve":           "roc_curve_all.png",
        "🌟 Feature Importance":  "feature_importance.png",
        "📊 Metric Comparison":   "metric_comparison.png",
    }
    available = {k: os.path.join(VIS_DIR, v)
                 for k, v in vis_files.items()
                 if os.path.exists(os.path.join(VIS_DIR, v))}

    if available:
        tab_vis = st.tabs(list(available.keys()))
        for tab, (name, path) in zip(tab_vis, available.items()):
            with tab:
                st.image(path, use_container_width=True)
    else:
        st.info("🔮 Gambar belum tersedia. Jalankan `test.py` untuk membuatnya.")

    # Metodologi card
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-head">⚙️ Metodologi Pipeline</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="glass-card">
          <div style="font-size:2rem; margin-bottom:8px;">🧊</div>
          <div style="color:#e879f9; font-weight:700; margin-bottom:8px;">Preprocessing</div>
          <ul style="color:#c4b5fd; font-size:0.85rem; line-height:2.2; padding-left:16px;">
            <li>Load CSV (3276 baris)</li>
            <li>MICE Imputation</li>
            <li>RobustScaler</li>
            <li>Stratified Split 80/20</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="glass-card">
          <div style="font-size:2rem; margin-bottom:8px;">🤖</div>
          <div style="color:#a855f7; font-weight:700; margin-bottom:8px;">Modeling</div>
          <ul style="color:#c4b5fd; font-size:0.85rem; line-height:2.2; padding-left:16px;">
            <li>Baseline: LR + DecTree</li>
            <li>RF + Optuna (50 trial)</li>
            <li>XGB + Optuna (50 trial)</li>
            <li>Soft Voting Ensemble</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="glass-card">
          <div style="font-size:2rem; margin-bottom:8px;">📡</div>
          <div style="color:#c4b5fd; font-weight:700; margin-bottom:8px;">Evaluasi</div>
          <ul style="color:#c4b5fd; font-size:0.85rem; line-height:2.2; padding-left:16px;">
            <li>Accuracy, F1-Score</li>
            <li>ROC-AUC</li>
            <li>Confusion Matrix</li>
            <li>Feature Importance</li>
          </ul>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN: TENTANG
# ═══════════════════════════════════════════════════════════════════════════════
elif "Tentang" in page:

    st.markdown("""
    <div style="padding-bottom:8px;">
      <div class="hero-brand" style="font-size:2.2rem;">🎓 TENTANG RISET</div>
      <div class="hero-sub">Informasi penelitian, metodologi, dan identitas peneliti</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    col_id, col_logo = st.columns([3, 1])
    with col_id:
        st.markdown("""
        <div class="glass-card">
          <div style="color:#e879f9; font-size:1.1rem; font-weight:700; margin-bottom:18px;">
            🪪 Identitas Peneliti
          </div>
          <table style="color:#c4b5fd; font-size:0.95rem; border-collapse:collapse; width:100%;">
            <tr>
              <td style="padding:8px 0; color:#6d28d9; width:38%;">👤 Nama</td>
              <td style="color:#e9d5ff; font-weight:600;">Athalla Rizqy Erlangga</td>
            </tr>
            <tr>
              <td style="padding:8px 0; color:#6d28d9;">🎫 NIM</td>
              <td style="color:#e879f9; font-weight:800; font-size:1.1rem; font-family:'Orbitron',sans-serif;">241730077</td>
            </tr>
            <tr>
              <td style="padding:8px 0; color:#6d28d9;">🏛️ Prodi</td>
              <td style="color:#e9d5ff;">Teknik Informatika</td>
            </tr>
            <tr>
              <td style="padding:8px 0; color:#6d28d9;">🏫 Institusi</td>
              <td style="color:#e9d5ff;">UIN Sultan Maulana Hasanuddin Banten</td>
            </tr>
            <tr>
              <td style="padding:8px 0; color:#6d28d9;">📚 Mata Kuliah</td>
              <td style="color:#e9d5ff;">Kecerdasan Buatan</td>
            </tr>
            <tr>
              <td style="padding:8px 0; color:#6d28d9;">📝 Jenis Tugas</td>
              <td style="color:#e9d5ff;">Ujian Akhir Semester (UAS)</td>
            </tr>
            <tr>
              <td style="padding:8px 0; color:#6d28d9;">📅 Tahun</td>
              <td style="color:#e9d5ff;">2026</td>
            </tr>
          </table>
        </div>
        """, unsafe_allow_html=True)

    with col_logo:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:30px 16px; height:100%;">
          <div style="font-size:4.5rem; filter:drop-shadow(0 0 20px rgba(216,180,254,0.7));
               animation: floatLogo 3s ease-in-out infinite;">🔮</div>
          <div style="font-family:'Orbitron',sans-serif; color:#a855f7; font-size:0.85rem;
               margin-top:12px; letter-spacing:2px;">AQUA ML</div>
          <div style="color:#6d28d9; font-size:0.7rem; margin-top:4px;">v1.0 — 2026</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # Novelty
    st.markdown('<div class="sec-head">💡 Novelty Penelitian</div>', unsafe_allow_html=True)
    n1, n2 = st.columns(2)
    with n1:
        st.markdown("""
        <div class="glass-card">
          <div style="font-size:2rem; margin-bottom:8px;">🧊</div>
          <div style="color:#e879f9; font-weight:700; font-size:1rem; margin-bottom:10px;">
            Novelty 1 — IterativeImputer (MICE)
          </div>
          <div class="info-box">
            38.6% data memiliki missing value. MICE mengestimasi nilai hilang
            menggunakan regresi iteratif terhadap seluruh fitur lain —
            jauh lebih akurat dari mean/median imputation.
          </div>
        </div>
        """, unsafe_allow_html=True)
    with n2:
        st.markdown("""
        <div class="glass-card">
          <div style="font-size:2rem; margin-bottom:8px;">⚡</div>
          <div style="color:#a855f7; font-weight:700; font-size:1rem; margin-bottom:10px;">
            Novelty 2 — Ensemble + Optuna HPO
          </div>
          <div class="info-box">
            RandomForest + XGBoost di-tune dengan Optuna (TPE Sampler, 50 trials/model),
            lalu digabung via Soft Voting. Mengatasi keterbatasan single-model baseline.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # Pipeline steps
    st.markdown('<div class="sec-head">🔄 Pipeline Penelitian</div>', unsafe_allow_html=True)
    steps = [
        ("🗃️", "Akuisisi Data",     "Download Water Potability dari Kaggle (3276 × 10)",         "#7c3aed"),
        ("🔭", "EDA",               "Analisis distribusi, missing values, korelasi antar fitur",  "#7c3aed"),
        ("🧊", "Preprocessing",     "MICE imputation → RobustScaler → Stratified Split 80/20",   "#a855f7"),
        ("📐", "Baseline Training", "LogisticRegression + DecisionTree (benchmark awal)",         "#c026d3"),
        ("⚡", "Tuning Usulan",     "RF + XGB + Optuna HPO 50 trial/model + Voting Ensemble",    "#e879f9"),
        ("📡", "Evaluasi",          "Accuracy, F1, ROC-AUC + Confusion Matrix + Feature Imp.",   "#e879f9"),
        ("🔮", "Deployment",        "Aplikasi Streamlit AquaML — prediksi real-time",            "#f0abfc"),
    ]
    for icon, title, desc, color in steps:
        st.markdown(f"""
        <div class="glass-card" style="display:flex; align-items:center; gap:18px; padding:16px 22px;">
          <div style="font-size:1.8rem; min-width:44px; text-align:center;">{icon}</div>
          <div style="flex:1;">
            <div style="color:{color}; font-weight:700; font-size:0.95rem;">{title}</div>
            <div style="color:#9061f9; font-size:0.85rem; margin-top:3px;">{desc}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # Tech stack
    st.markdown('<div class="sec-head">🛠️ Technology Stack</div>', unsafe_allow_html=True)
    techs = [
        ("🐍", "Python 3.14", "purple"),
        ("🔬", "Scikit-learn", "purple"),
        ("⚡", "XGBoost", "violet"),
        ("🧪", "Optuna", "fuchsia"),
        ("🌊", "Streamlit", "pink"),
        ("📊", "Plotly", "violet"),
        ("🐼", "Pandas", "purple"),
        ("🔢", "NumPy", "purple"),
        ("💾", "Joblib", "purple"),
        ("📈", "Seaborn", "fuchsia"),
        ("🎨", "Matplotlib", "pink"),
    ]
    badge_html = "".join(
        f'<span class="badge badge-{cls}">{ico} {name}</span>'
        for ico, name, cls in techs
    )
    st.markdown(f'<div style="margin-top:8px; display:flex; flex-wrap:wrap; gap:6px;">{badge_html}</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center; padding:20px 0 10px 0;">
      <div style="font-family:'Orbitron',sans-serif; font-size:0.65rem; color:#3b0764;
           letter-spacing:4px; text-transform:uppercase;">
        © 2026 · Athalla Rizqy Erlangga · 241730077 · UIN SMH Banten
      </div>
      <div style="color:#3b0764; font-size:0.7rem; margin-top:4px;">
        AquaML — Water Quality Intelligence System · UAS Kecerdasan Buatan
      </div>
    </div>
    """, unsafe_allow_html=True)
