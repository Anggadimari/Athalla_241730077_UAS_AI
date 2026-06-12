# -*- coding: utf-8 -*-
"""
Prediksi 1 Sampel Air — CLI Tool
Athalla Rizqy Erlangga (241730077) | UAS Kecerdasan Buatan

Penggunaan:
  python Script/predict.py
  python Script/predict.py --ph 7.2 --Hardness 196.0 ...

Output:
  [LAYAK MINUM [OK]] atau [TIDAK LAYAK [X]] + probabilitas
"""

import os
import sys
import argparse
import numpy as np
import joblib
from sklearn.experimental import enable_iterative_imputer  # noqa: F401

# -- Path setup --------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(BASE_DIR, "06_Model")

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

# Nilai referensi WHO / tipikal (untuk default demo)
DEFAULTS = {
    "ph": 7.0,
    "Hardness": 196.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": 368.0,
    "Conductivity": 400.0,
    "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0,
    "Turbidity": 3.99,
}

FEATURE_UNITS = {
    "ph": "(0–14)",
    "Hardness": "mg/L",
    "Solids": "ppm",
    "Chloramines": "ppm",
    "Sulfate": "mg/L",
    "Conductivity": "μS/cm",
    "Organic_carbon": "ppm",
    "Trihalomethanes": "μg/L",
    "Turbidity": "NTU",
}


def load_assets():
    """Load preprocessor dan best model."""
    prep_path  = os.path.join(MODEL_DIR, "preprocessor.pkl")
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")

    if not os.path.exists(prep_path):
        print("[ERROR] preprocessor.pkl tidak ditemukan.")
        print("Jalankan: python Script/preprocessing.py")
        sys.exit(1)

    if not os.path.exists(model_path):
        print("[ERROR] best_model.pkl tidak ditemukan.")
        print("Jalankan: python Script/train.py")
        sys.exit(1)

    preprocessor = joblib.load(prep_path)
    model = joblib.load(model_path)
    return preprocessor, model


def interactive_input():
    """Input interaktif dari terminal."""
    print("\n" + "=" * 60)
    print("  PREDIKSI KUALITAS AIR MINUM")
    print("  Masukkan 9 parameter berikut (Enter = pakai default)")
    print("=" * 60)

    values = {}
    for feat in FEATURES:
        default = DEFAULTS[feat]
        unit = FEATURE_UNITS[feat]
        prompt = f"  {feat:20s} {unit:8s} [default={default}]: "
        raw = input(prompt).strip()
        if raw == "":
            values[feat] = default
        else:
            try:
                values[feat] = float(raw)
            except ValueError:
                print(f"    Input tidak valid, pakai default {default}")
                values[feat] = default
    return values


def predict(values: dict, preprocessor: dict, model):
    """Jalankan prediksi dan kembalikan label + probabilitas."""
    scaler = preprocessor["scaler"]

    X = np.array([[values[f] for f in FEATURES]])
    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0]

    return int(pred), prob


def print_result(values: dict, pred: int, prob):
    """Tampilkan hasil prediksi dengan format rapi."""
    print("\n" + "-" * 60)
    print("  INPUT PARAMETER:")
    print("-" * 60)
    for feat, val in values.items():
        unit = FEATURE_UNITS[feat]
        print(f"  {feat:22s}: {val:.4f} {unit}")

    print("\n" + "-" * 60)
    print("  HASIL PREDIKSI:")
    print("-" * 60)

    prob_layak = prob[1] * 100
    prob_tidak = prob[0] * 100

    if pred == 1:
        print(f"\n  [OK]  AIR LAYAK MINUM")
        print(f"      Probabilitas Layak    : {prob_layak:.2f}%")
        print(f"      Probabilitas Tidak    : {prob_tidak:.2f}%")
    else:
        print(f"\n  [X]  AIR TIDAK LAYAK MINUM")
        print(f"      Probabilitas Tidak    : {prob_tidak:.2f}%")
        print(f"      Probabilitas Layak    : {prob_layak:.2f}%")

    print("\n" + "-" * 60)
    conf_pct = max(prob) * 100
    print(f"  Tingkat keyakinan model : {conf_pct:.2f}%")
    print("-" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Prediksi kelayakan air minum menggunakan model ML terlatih."
    )
    for feat in FEATURES:
        parser.add_argument(
            f"--{feat}",
            type=float,
            default=None,
            help=f"{feat} {FEATURE_UNITS[feat]} (default: {DEFAULTS[feat]})"
        )
    parser.add_argument("--interactive", action="store_true",
                        help="Mode input interaktif (terminal)")

    args = parser.parse_args()

    print("=" * 60)
    print("  Water Potability Predictor")
    print("  Athalla Rizqy Erlangga — 241730077")
    print("=" * 60)

    # Cek apakah ada argumen CLI diberikan
    any_arg = any(getattr(args, f) is not None for f in FEATURES)

    preprocessor, model = load_assets()

    if args.interactive or not any_arg:
        # Mode interaktif
        values = interactive_input()
    else:
        # Mode CLI args
        values = {}
        for feat in FEATURES:
            val = getattr(args, feat)
            values[feat] = val if val is not None else DEFAULTS[feat]

    pred, prob = predict(values, preprocessor, model)
    print_result(values, pred, prob)


if __name__ == "__main__":
    main()
