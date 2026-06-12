# 🚀 Quick Start — Water Potability Prediction

**Athalla Rizqy Erlangga (241730077) | UAS Kecerdasan Buatan**

---

## Prasyarat
- Python 3.10+ (cek: `python --version`)
- pip (cek: `pip --version`)

---

## 1. Install Dependencies

```bash
cd c:\Users\User\Downloads\Athalla_241730077_UAS_AI
pip install -r requirements.txt
```

---

## 2. Jalankan Pipeline (Urut!)

```bash
# Step 1: Preprocessing (MICE imputation + scaling + split)
python 05_Source_Code/Script/preprocessing.py

# Step 2: Training (baseline vs ensemble + Optuna HPO) — ~5-10 menit
python 05_Source_Code/Script/train.py

# Step 3: Evaluasi + Visualisasi (confusion matrix, ROC, feature importance)
python 05_Source_Code/Script/test.py
```

---

## 3. Jalankan Aplikasi Streamlit

```bash
streamlit run app/streamlit_app.py
```

Buka browser: **http://localhost:8501**

---

## 4. Prediksi Single Sample (CLI)

```bash
# Mode interaktif (input satu per satu)
python 05_Source_Code/Script/predict.py

# Mode argumen langsung
python 05_Source_Code/Script/predict.py --ph 7.2 --Hardness 196 --Solids 20000 \
  --Chloramines 7.0 --Sulfate 368 --Conductivity 400 \
  --Organic_carbon 14 --Trihalomethanes 66 --Turbidity 3.99
```

---

## Struktur File yang Dihasilkan

```
06_Model/
  preprocessor.pkl     — IterativeImputer + RobustScaler
  best_model.pkl       — Model terbaik (symlink/copy)
  baseline_lr.pkl      — Logistic Regression
  baseline_dt.pkl      — Decision Tree
  rf_optuna.pkl        — Random Forest + Optuna
  xgb_optuna.pkl       — XGBoost + Optuna
  voting_ensemble.pkl  — Soft Voting Ensemble
  model_metadata.json  — Metadata & metrics

07_Hasil_Eksperimen/
  model_comparison.csv
  full_results.json
  report_*.txt         — Classification reports

08_Visualisasi/
  confusion_matrices_all.png
  roc_curve_all.png
  feature_importance.png
  metric_comparison.png
```

---

## Troubleshooting

| Error | Solusi |
|-------|--------|
| `ModuleNotFoundError` | Jalankan `pip install -r requirements.txt` |
| `FileNotFoundError: water_potability.csv` | Dataset sudah ada di `04_Dataset/Raw_Dataset/` |
| `best_model.pkl tidak ditemukan` | Jalankan `train.py` terlebih dahulu |
| Port 8501 sudah dipakai | `streamlit run app/streamlit_app.py --server.port 8502` |
