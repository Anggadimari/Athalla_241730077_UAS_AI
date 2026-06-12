# -*- coding: utf-8 -*-
"""
Evaluasi & Visualisasi — Water Potability
Athalla Rizqy Erlangga (241730077) | UAS Kecerdasan Buatan

Output:
  08_Visualisasi/confusion_matrix_[model].png
  08_Visualisasi/roc_curve_all.png
  08_Visualisasi/feature_importance.png
  07_Hasil_Eksperimen/classification_report_[model].txt
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, ConfusionMatrixDisplay
)

# -- Path setup --------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC_DIR = os.path.join(BASE_DIR, "04_Dataset", "Processed_Dataset")
MODEL_DIR = os.path.join(BASE_DIR, "06_Model")
VIS_DIR  = os.path.join(BASE_DIR, "08_Visualisasi")
EXP_DIR  = os.path.join(BASE_DIR, "07_Hasil_Eksperimen")

os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(EXP_DIR, exist_ok=True)

# -- Style --------------------------------------------------------------------
PALETTE = {
    "bg": "#0f172a", "panel": "#1e293b", "accent": "#38bdf8",
    "green": "#4ade80", "red": "#f87171", "yellow": "#fbbf24",
    "text": "#f1f5f9", "muted": "#94a3b8"
}
plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["panel"],
    "axes.edgecolor": PALETTE["muted"],
    "axes.labelcolor": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "text.color": PALETTE["text"],
    "font.family": "DejaVu Sans",
    "grid.color": "#334155",
    "grid.alpha": 0.5,
})

CLASS_NAMES = ["Tidak Layak (0)", "Layak Minum (1)"]

print("=" * 65)
print("EVALUASI & VISUALISASI — Water Potability")
print("=" * 65)

# -- Load data --------------------------------------------------------------
for fname in ["X_test.npy", "y_test.npy"]:
    if not os.path.exists(os.path.join(PROC_DIR, fname)):
        print(f"[ERROR] {fname} tidak ditemukan. Jalankan preprocessing.py dulu.")
        sys.exit(1)

X_test = np.load(os.path.join(PROC_DIR, "X_test.npy"))
y_test = np.load(os.path.join(PROC_DIR, "y_test.npy"))
X_train = np.load(os.path.join(PROC_DIR, "X_train.npy"))
y_train = np.load(os.path.join(PROC_DIR, "y_train.npy"))

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

# -- Load metadata & models --------------------------------------------------
meta_path = os.path.join(MODEL_DIR, "model_metadata.json")
if not os.path.exists(meta_path):
    print("[ERROR] model_metadata.json tidak ditemukan. Jalankan train.py dulu.")
    sys.exit(1)

with open(meta_path) as f:
    metadata = json.load(f)

model_files = {
    "Logistic Regression":   "baseline_lr.pkl",
    "Decision Tree":         "baseline_dt.pkl",
    "Random Forest (Optuna)": "rf_optuna.pkl",
    "XGBoost (Optuna)":      "xgb_optuna.pkl",
    "Voting Ensemble":        "voting_ensemble.pkl",
}

models = {}
for name, fname in model_files.items():
    path = os.path.join(MODEL_DIR, fname)
    if os.path.exists(path):
        models[name] = joblib.load(path)

print(f"\nModel dimuat: {list(models.keys())}")

# ===============================================================================
# 1. Classification Reports
# ===============================================================================
print("\n[1] Membuat classification reports...")

for name, model in models.items():
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred,
                                   target_names=["Tidak Layak", "Layak Minum"])
    safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
    rep_path = os.path.join(EXP_DIR, f"report_{safe_name}.txt")
    with open(rep_path, "w") as f:
        f.write(f"Classification Report — {name}\n")
        f.write("=" * 50 + "\n")
        f.write(report)
    print(f"   Disimpan: report_{safe_name}.txt")

# ===============================================================================
# 2. Confusion Matrices
# ===============================================================================
print("\n[2] Membuat confusion matrices...")

fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5))
fig.patch.set_facecolor(PALETTE["bg"])
fig.suptitle("Confusion Matrix — Semua Model", fontsize=14, color=PALETTE["text"],
             fontweight="bold", y=1.02)

for ax, (name, model) in zip(axes, models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                cmap="Blues",
                xticklabels=["Tidak Layak", "Layak"],
                yticklabels=["Tidak Layak", "Layak"],
                linewidths=0.5, linecolor="#334155",
                cbar=False)
    ax.set_facecolor(PALETTE["panel"])
    ax.set_title(name, color=PALETTE["text"], fontsize=9, fontweight="bold")
    ax.set_xlabel("Prediksi", color=PALETTE["muted"])
    ax.set_ylabel("Aktual", color=PALETTE["muted"])
    ax.tick_params(colors=PALETTE["text"])

plt.tight_layout()
cm_all_path = os.path.join(VIS_DIR, "confusion_matrices_all.png")
plt.savefig(cm_all_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
plt.close()
print(f"   Disimpan: confusion_matrices_all.png")

# ===============================================================================
# 3. ROC Curve — Semua Model
# ===============================================================================
print("\n[3] Membuat ROC curve...")

colors_roc = [PALETTE["muted"], "#f59e0b", PALETTE["accent"],
              "#a78bfa", PALETTE["green"]]

fig, ax = plt.subplots(figsize=(9, 7))
fig.patch.set_facecolor(PALETTE["bg"])
ax.set_facecolor(PALETTE["panel"])

for (name, model), color in zip(models.items(), colors_roc):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    style = "-" if "Optuna" in name or "Ensemble" in name else "--"
    lw = 2.5 if "Optuna" in name or "Ensemble" in name else 1.5

    ax.plot(fpr, tpr, color=color, lw=lw, linestyle=style,
            label=f"{name} (AUC={roc_auc:.3f})")

ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Classifier")

ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curve — Perbandingan Semua Model", fontsize=14,
             fontweight="bold", color=PALETTE["text"])
ax.legend(loc="lower right", fontsize=9,
          facecolor=PALETTE["bg"], edgecolor=PALETTE["muted"],
          labelcolor=PALETTE["text"])
ax.grid(True, alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])

# Annotasi area "good classifier"
ax.fill_between([0, 1], [0, 1], [1, 1], alpha=0.05, color=PALETTE["green"])
ax.text(0.6, 0.95, "Area Model Ideal", color=PALETTE["green"],
        fontsize=8, alpha=0.7)

plt.tight_layout()
roc_path = os.path.join(VIS_DIR, "roc_curve_all.png")
plt.savefig(roc_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
plt.close()
print(f"   Disimpan: roc_curve_all.png")

# ===============================================================================
# 4. Feature Importance (Random Forest & XGBoost)
# ===============================================================================
print("\n[4] Membuat feature importance chart...")

fi_models = {k: v for k, v in models.items()
             if "Random Forest" in k or "XGBoost" in k}

if fi_models:
    n_fi = len(fi_models)
    fig, axes = plt.subplots(1, n_fi, figsize=(8 * n_fi, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    if n_fi == 1:
        axes = [axes]
    fig.suptitle("Feature Importance", fontsize=14, color=PALETTE["text"],
                 fontweight="bold")

    for ax, (name, model) in zip(axes, fi_models.items()):
        importances = model.feature_importances_
        idx = np.argsort(importances)
        colors_bar = [PALETTE["accent"] if i == idx[-1] else PALETTE["muted"]
                      for i in range(len(FEATURES))]

        bars = ax.barh([FEATURES[i] for i in idx], importances[idx],
                       color=[colors_bar[i] for i in range(len(FEATURES))],
                       edgecolor="none", height=0.7)

        ax.set_facecolor(PALETTE["panel"])
        ax.set_title(name, color=PALETTE["text"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance Score", color=PALETTE["muted"])
        ax.tick_params(colors=PALETTE["text"])

        # Nilai di ujung bar
        for bar, val in zip(bars, importances[idx]):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", color=PALETTE["text"], fontsize=8)

    plt.tight_layout()
    fi_path = os.path.join(VIS_DIR, "feature_importance.png")
    plt.savefig(fi_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"   Disimpan: feature_importance.png")

# ===============================================================================
# 5. Grafik Perbandingan Metrik
# ===============================================================================
print("\n[5] Membuat grafik perbandingan metrik...")

df_cmp = pd.read_csv(os.path.join(EXP_DIR, "model_comparison.csv"))

x = np.arange(len(df_cmp))
width = 0.25
metrics_cols = ["Accuracy", "F1-Score", "ROC-AUC"]
bar_colors = [PALETTE["accent"], PALETTE["green"], PALETTE["yellow"]]

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor(PALETTE["bg"])
ax.set_facecolor(PALETTE["panel"])

for i, (col, color) in enumerate(zip(metrics_cols, bar_colors)):
    bars = ax.bar(x + i * width, df_cmp[col], width, label=col,
                  color=color, alpha=0.85, edgecolor="none")
    for bar, val in zip(bars, df_cmp[col]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", va="bottom",
                color=PALETTE["text"], fontsize=7.5)

ax.set_xlabel("Model", fontsize=12)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Perbandingan Metrik — Baseline vs Metode Usulan",
             fontsize=14, fontweight="bold", color=PALETTE["text"])
ax.set_xticks(x + width)
ax.set_xticklabels(df_cmp["Model"], rotation=15, ha="right", fontsize=9)
ax.set_ylim(0, 1.05)
ax.legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["muted"],
          labelcolor=PALETTE["text"])
ax.grid(axis="y", alpha=0.3)
ax.axhline(0.7, ls="--", color=PALETTE["red"], alpha=0.5, lw=1)
ax.text(len(df_cmp) - 0.5, 0.71, "Target 0.70", color=PALETTE["red"], fontsize=8)

plt.tight_layout()
cmp_path = os.path.join(VIS_DIR, "metric_comparison.png")
plt.savefig(cmp_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
plt.close()
print(f"   Disimpan: metric_comparison.png")

# -- Print summary tabel -------------------------------------------------------
print("\n" + "=" * 65)
print("RINGKASAN AKHIR")
print("=" * 65)
print(df_cmp.to_string(index=False))

best = df_cmp.iloc[0]
print(f"\n[BEST] Model Terbaik: {best['Model']}")
print(f"   Accuracy : {best['Accuracy']:.4f}")
print(f"   F1-Score : {best['F1-Score']:.4f}")
print(f"   ROC-AUC  : {best['ROC-AUC']:.4f}")

print("\n" + "=" * 65)
print("[OK] Evaluasi & visualisasi selesai!")
print(f"   Gambar tersimpan di: {VIS_DIR}")
print(f"   Laporan tersimpan di: {EXP_DIR}")
print("=" * 65)
print("Langkah selanjutnya: streamlit run app/streamlit_app.py")
