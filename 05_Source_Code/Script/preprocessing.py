# -*- coding: utf-8 -*-
"""
Preprocessing Water Potability — Pipeline Lengkap
Athalla Rizqy Erlangga (241730077) | UAS Kecerdasan Buatan

Novelty utama: IterativeImputer (MICE) vs imputasi sederhana (mean/median)
Strategi: Load → MICE imputation → RobustScaler → StratifiedSplit → Save
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
import joblib

# -- Path setup --------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_PATH = os.path.join(BASE_DIR, "04_Dataset", "Raw_Dataset", "water_potability.csv")
PROC_DIR = os.path.join(BASE_DIR, "04_Dataset", "Processed_Dataset")
MODEL_DIR = os.path.join(BASE_DIR, "06_Model")

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
TARGET = "Potability"
RANDOM_STATE = 42

# -- 1. Load Data -------------------------------------------------------------
print("=" * 60)
print("PREPROCESSING — Water Potability")
print("=" * 60)

if not os.path.exists(RAW_PATH):
    print(f"[ERROR] Dataset tidak ditemukan: {RAW_PATH}")
    print("Jalankan: python 04_Dataset/download_dataset.py")
    sys.exit(1)

df = pd.read_csv(RAW_PATH)
print(f"\n[1] Dataset dimuat: {df.shape[0]} baris × {df.shape[1]} kolom")

# Info missing values sebelum imputasi
missing_info = df[FEATURES].isnull().sum()
missing_pct = (missing_info / len(df) * 100).round(2)
print("\nMissing values sebelum imputasi:")
for feat in FEATURES:
    if missing_info[feat] > 0:
        print(f"   {feat:20s}: {missing_info[feat]:4d} ({missing_pct[feat]:.1f}%)")

# Distribusi kelas
print(f"\nDistribusi kelas:")
vc = df[TARGET].value_counts()
print(f"   Tidak layak (0): {vc[0]} ({vc[0]/len(df)*100:.1f}%)")
print(f"   Layak minum (1): {vc[1]} ({vc[1]/len(df)*100:.1f}%)")

# -- 2. MICE Imputation --------------------------------------------------------
print("\n[2] IterativeImputer (MICE) — mengestimasi missing values...")

X_raw = df[FEATURES].values
y = df[TARGET].values

mice = IterativeImputer(
    max_iter=10,
    random_state=RANDOM_STATE,
    verbose=0
)
X_imputed = mice.fit_transform(X_raw)

# Verifikasi tidak ada missing value tersisa
assert np.isnan(X_imputed).sum() == 0, "Masih ada NaN setelah imputasi!"
print(f"   Imputasi selesai. Total nilai diestimasi: {missing_info.sum()}")
print(f"   Missing values setelah imputasi: {np.isnan(X_imputed).sum()}")

# -- 3. Train-Test Split (sebelum scaling untuk mencegah data leakage) ----------
print("\n[3] Stratified Train-Test Split (80/20)...")

X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"   Train: {X_train.shape[0]} sampel | Test: {X_test.shape[0]} sampel")

# -- 4. RobustScaler -----------------------------------------------------------
print("\n[4] RobustScaler (tahan outlier)...")

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   Scaling selesai.")

# -- 5. Simpan preprocessor & processed dataset --------------------------------
print("\n[5] Menyimpan preprocessor dan dataset...")

# Simpan imputer & scaler sebagai satu pipeline object
preprocessor = {"imputer": mice, "scaler": scaler, "features": FEATURES}
preprocessor_path = os.path.join(MODEL_DIR, "preprocessor.pkl")
joblib.dump(preprocessor, preprocessor_path)
print(f"   Preprocessor disimpan: {preprocessor_path}")

# Simpan processed dataset sebagai CSV (untuk referensi & notebook)
df_train = pd.DataFrame(X_train_scaled, columns=FEATURES)
df_train[TARGET] = y_train
df_test = pd.DataFrame(X_test_scaled, columns=FEATURES)
df_test[TARGET] = y_test

train_path = os.path.join(PROC_DIR, "train.csv")
test_path = os.path.join(PROC_DIR, "test.csv")
df_train.to_csv(train_path, index=False)
df_test.to_csv(test_path, index=False)
print(f"   Train CSV: {train_path}")
print(f"   Test  CSV: {test_path}")

# Simpan juga versi numpy array untuk training langsung
np.save(os.path.join(PROC_DIR, "X_train.npy"), X_train_scaled)
np.save(os.path.join(PROC_DIR, "X_test.npy"), X_test_scaled)
np.save(os.path.join(PROC_DIR, "y_train.npy"), y_train)
np.save(os.path.join(PROC_DIR, "y_test.npy"), y_test)
print(f"   Array .npy disimpan di: {PROC_DIR}")

print("\n" + "=" * 60)
print("[OK] Preprocessing selesai!")
print("=" * 60)
print("Langkah selanjutnya: python Script/train.py")
