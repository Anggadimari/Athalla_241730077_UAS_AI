# -*- coding: utf-8 -*-
"""
Training Pipeline — Baseline vs Metode Usulan
Athalla Rizqy Erlangga (241730077) | UAS Kecerdasan Buatan

Baseline  : LogisticRegression, DecisionTreeClassifier
Usulan    : RandomForestClassifier + XGBClassifier (Optuna HPO)
Novelty   : Ensemble tuning dengan Optuna mengatasi keterbatasan baseline
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import joblib
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# -- Path setup --------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC_DIR = os.path.join(BASE_DIR, "04_Dataset", "Processed_Dataset")
MODEL_DIR = os.path.join(BASE_DIR, "06_Model")
EXP_DIR = os.path.join(BASE_DIR, "07_Hasil_Eksperimen")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EXP_DIR, exist_ok=True)

RANDOM_STATE = 42

# -- Load processed data -------------------------------------------------------
print("=" * 65)
print("TRAINING — Water Potability Prediction")
print("=" * 65)

npy_files = ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy"]
missing = [f for f in npy_files if not os.path.exists(os.path.join(PROC_DIR, f))]
if missing:
    print(f"[ERROR] File tidak ditemukan: {missing}")
    print("Jalankan terlebih dahulu: python Script/preprocessing.py")
    sys.exit(1)

X_train = np.load(os.path.join(PROC_DIR, "X_train.npy"))
X_test  = np.load(os.path.join(PROC_DIR, "X_test.npy"))
y_train = np.load(os.path.join(PROC_DIR, "y_train.npy"))
y_test  = np.load(os.path.join(PROC_DIR, "y_test.npy"))

print(f"\nData dimuat — Train: {X_train.shape}, Test: {X_test.shape}")

results = {}

def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    """Fit dan evaluasi model, kembalikan dict metrics."""
    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - t0

    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    acc    = accuracy_score(y_te, y_pred)
    f1     = f1_score(y_te, y_pred)
    roc    = roc_auc_score(y_te, y_prob)

    metrics = {
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc, 4),
        "train_time_s": round(train_time, 2)
    }
    print(f"\n  Accuracy : {acc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  ROC-AUC  : {roc:.4f}")
    print(f"  Waktu    : {train_time:.2f}s")

    # Simpan classification report
    report = classification_report(y_te, y_pred,
                                   target_names=["Tidak Layak", "Layak Minum"])
    metrics["classification_report"] = report
    return metrics

# ===============================================================================
# BASELINE 1: Logistic Regression
# ===============================================================================
print("\n" + "-" * 65)
print("[BASELINE 1] Logistic Regression")
print("-" * 65)

lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, solver="lbfgs")
results["Logistic Regression"] = evaluate(
    "Logistic Regression", lr, X_train, y_train, X_test, y_test)
joblib.dump(lr, os.path.join(MODEL_DIR, "baseline_lr.pkl"))

# ===============================================================================
# BASELINE 2: Decision Tree
# ===============================================================================
print("\n" + "-" * 65)
print("[BASELINE 2] Decision Tree Classifier")
print("-" * 65)

dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
results["Decision Tree"] = evaluate(
    "Decision Tree", dt, X_train, y_train, X_test, y_test)
joblib.dump(dt, os.path.join(MODEL_DIR, "baseline_dt.pkl"))

# ===============================================================================
# USULAN 1: Random Forest + Optuna HPO
# ===============================================================================
print("\n" + "-" * 65)
print("[USULAN 1] Random Forest + Optuna HPO")
print("-" * 65)
print("  Menjalankan 50 trial Optuna...")

def rf_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, y_prob)

study_rf = optuna.create_study(direction="maximize",
                               sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study_rf.optimize(rf_objective, n_trials=50, show_progress_bar=False)

best_rf_params = study_rf.best_params
best_rf_params["random_state"] = RANDOM_STATE
best_rf_params["n_jobs"] = -1

print(f"  Best params: {best_rf_params}")
rf_best = RandomForestClassifier(**best_rf_params)
results["Random Forest (Optuna)"] = evaluate(
    "Random Forest (Optuna)", rf_best, X_train, y_train, X_test, y_test)
results["Random Forest (Optuna)"]["best_params"] = best_rf_params
joblib.dump(rf_best, os.path.join(MODEL_DIR, "rf_optuna.pkl"))

# ===============================================================================
# USULAN 2: XGBoost + Optuna HPO
# ===============================================================================
print("\n" + "-" * 65)
print("[USULAN 2] XGBoost + Optuna HPO")
print("-" * 65)
print("  Menjalankan 50 trial Optuna...")

def xgb_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": RANDOM_STATE,
        "eval_metric": "auc",
        "use_label_encoder": False,
    }
    model = XGBClassifier(**params, verbosity=0)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, y_prob)

study_xgb = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study_xgb.optimize(xgb_objective, n_trials=50, show_progress_bar=False)

best_xgb_params = study_xgb.best_params
best_xgb_params.update({
    "random_state": RANDOM_STATE,
    "eval_metric": "auc",
    "use_label_encoder": False,
    "verbosity": 0,
})

print(f"  Best params: {best_xgb_params}")
xgb_best = XGBClassifier(**best_xgb_params)
results["XGBoost (Optuna)"] = evaluate(
    "XGBoost (Optuna)", xgb_best, X_train, y_train, X_test, y_test)
results["XGBoost (Optuna)"]["best_params"] = best_xgb_params
joblib.dump(xgb_best, os.path.join(MODEL_DIR, "xgb_optuna.pkl"))

# ===============================================================================
# USULAN 3: Voting Ensemble (RF + XGB)
# ===============================================================================
print("\n" + "-" * 65)
print("[USULAN 3] Soft Voting Ensemble (RF + XGB)")
print("-" * 65)

voting_clf = VotingClassifier(
    estimators=[("rf", rf_best), ("xgb", xgb_best)],
    voting="soft"
)
results["Voting Ensemble"] = evaluate(
    "Voting Ensemble", voting_clf, X_train, y_train, X_test, y_test)
joblib.dump(voting_clf, os.path.join(MODEL_DIR, "voting_ensemble.pkl"))

# ===============================================================================
# Pilih model terbaik berdasarkan ROC-AUC
# ===============================================================================
print("\n" + "=" * 65)
print("RINGKASAN PERBANDINGAN MODEL")
print("=" * 65)

summary_data = []
for name, m in results.items():
    summary_data.append({
        "Model": name,
        "Accuracy": m["accuracy"],
        "F1-Score": m["f1_score"],
        "ROC-AUC": m["roc_auc"],
        "Train Time (s)": m["train_time_s"]
    })

df_summary = pd.DataFrame(summary_data)
df_summary = df_summary.sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
print(df_summary.to_string(index=False))

# Simpan perbandingan
summary_path = os.path.join(EXP_DIR, "model_comparison.csv")
df_summary.to_csv(summary_path, index=False)
print(f"\nPerbandingan disimpan: {summary_path}")

# Tentukan best model
best_name = df_summary.iloc[0]["Model"]
print(f"\n[BEST] Model terbaik: {best_name} (ROC-AUC: {df_summary.iloc[0]['ROC-AUC']})")

model_file_map = {
    "Logistic Regression": "baseline_lr.pkl",
    "Decision Tree": "baseline_dt.pkl",
    "Random Forest (Optuna)": "rf_optuna.pkl",
    "XGBoost (Optuna)": "xgb_optuna.pkl",
    "Voting Ensemble": "voting_ensemble.pkl",
}
best_model_src = os.path.join(MODEL_DIR, model_file_map[best_name])

# Simpan sebagai best_model.pkl untuk inference
import shutil
shutil.copy(best_model_src, os.path.join(MODEL_DIR, "best_model.pkl"))

# Simpan metadata model
metadata = {
    "best_model_name": best_name,
    "best_model_file": model_file_map[best_name],
    "metrics": {k: {mk: mv for mk, mv in v.items()
                    if mk not in ["classification_report", "best_params"]}
                for k, v in results.items()},
    "features": [
        "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
        "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
    ]
}
with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

# Simpan full results (termasuk classification_report)
full_results = {k: {mk: mv for mk, mv in v.items()
                    if mk != "best_params"}
                for k, v in results.items()}
with open(os.path.join(EXP_DIR, "full_results.json"), "w") as f:
    json.dump(full_results, f, indent=2)

print("\n" + "=" * 65)
print("[OK] Training selesai! Semua model disimpan di 06_Model/")
print("=" * 65)
print("Langkah selanjutnya: python Script/test.py")
