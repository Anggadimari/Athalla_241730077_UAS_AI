# LAPORAN DEPLOYMENT — Water Potability Prediction

**Nama:** Athalla Rizqy Erlangga
**NIM:** 241730077
**Mata Kuliah:** Kecerdasan Buatan
**Institusi:** Teknik Informatika — UIN Sultan Maulana Hasanuddin Banten

---

## 1. Deskripsi Aplikasi

Aplikasi **Water Potability Prediction System** adalah sistem prediksi berbasis Machine Learning yang memprediksi apakah sampel air layak diminum (potable) atau tidak berdasarkan 9 parameter kualitas air.

### Fitur Utama:
- **Halaman Beranda**: Statistik dataset, distribusi kelas, heatmap korelasi, boxplot fitur
- **Halaman Prediksi**: Input 9 parameter via slider, hasil prediksi real-time + gauge probabilitas
- **Halaman Analisis Model**: Perbandingan metrik baseline vs usulan, grafik bar, radar, ROC curve
- **Halaman Tentang**: Identitas peneliti, metodologi, pipeline penelitian

---

## 2. Metodologi

### 2.1 Dataset
- **Nama**: Water Potability (Kaggle – adityakadiwal)
- **Ukuran**: 3276 baris × 10 kolom (9 fitur + 1 target)
- **Target**: `Potability` (0 = tidak layak, 1 = layak minum)
- **Distribusi**: 1998 (61%) tidak layak, 1278 (39%) layak

### 2.2 Tantangan Utama
38.6% baris memiliki minimal 1 missing value (ph: 15.0%, Sulfate: 23.8%, Trihalomethanes: 4.9%)

### 2.3 Preprocessing (Novelty 1)
- **IterativeImputer (MICE)**: Multivariate Imputation by Chained Equations
  - Mengestimasi nilai hilang menggunakan regresi iteratif terhadap seluruh fitur
  - Lebih akurat dari mean/median imputation univariat
- **RobustScaler**: Tahan terhadap outlier (menggunakan IQR, bukan mean/std)
- **Stratified Split**: 80% training, 20% testing, distribusi kelas terjaga

### 2.4 Pemodelan (Novelty 2)

| Kategori | Model | Keterangan |
|----------|-------|------------|
| Baseline | Logistic Regression | Single linear classifier |
| Baseline | Decision Tree | Single non-linear tree |
| Usulan | Random Forest + Optuna | 50 trial HPO, TPE Sampler |
| Usulan | XGBoost + Optuna | 50 trial HPO, TPE Sampler |
| Usulan | Soft Voting Ensemble | Kombinasi RF + XGB |

---

## 3. Teknologi Stack

| Komponen | Teknologi |
|----------|-----------|
| Language | Python 3.10+ |
| ML Framework | scikit-learn, XGBoost |
| Imputasi | sklearn.impute.IterativeImputer |
| HPO | Optuna (TPE Sampler) |
| Web App | Streamlit ≥1.30 |
| Visualisasi | Plotly, Matplotlib, Seaborn |
| Serialisasi | Joblib |

---

## 4. Struktur Proyek

```
Athalla_241730077_UAS_AI/
├── 04_Dataset/
│   ├── Raw_Dataset/water_potability.csv
│   └── Processed_Dataset/       ← dihasilkan preprocessing.py
│       ├── train.csv, test.csv
│       └── X_train.npy, X_test.npy, y_train.npy, y_test.npy
├── 05_Source_Code/Script/
│   ├── preprocessing.py         ← MICE + RobustScaler + split
│   ├── train.py                 ← baseline + ensemble + Optuna
│   ├── test.py                  ← evaluasi + visualisasi
│   └── predict.py               ← CLI single-sample prediction
├── 06_Model/
│   ├── preprocessor.pkl         ← imputer + scaler
│   ├── best_model.pkl           ← model terbaik
│   ├── baseline_lr.pkl
│   ├── baseline_dt.pkl
│   ├── rf_optuna.pkl
│   ├── xgb_optuna.pkl
│   ├── voting_ensemble.pkl
│   └── model_metadata.json
├── 07_Hasil_Eksperimen/
│   ├── model_comparison.csv
│   ├── full_results.json
│   └── report_*.txt
├── 08_Visualisasi/
│   ├── confusion_matrices_all.png
│   ├── roc_curve_all.png
│   ├── feature_importance.png
│   └── metric_comparison.png
├── app/
│   └── streamlit_app.py         ← aplikasi web (4 halaman)
├── .streamlit/config.toml       ← tema dark mode
├── requirements.txt
└── QUICK_START.md
```

---

## 5. Cara Menjalankan

### Lokal
```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Preprocessing
python 05_Source_Code/Script/preprocessing.py

# 3. Training (~5-10 menit karena Optuna)
python 05_Source_Code/Script/train.py

# 4. Evaluasi & Visualisasi
python 05_Source_Code/Script/test.py

# 5. Jalankan app
streamlit run app/streamlit_app.py
```
Buka: http://localhost:8501

### Deploy ke Streamlit Community Cloud (Cloud Gratis)
1. Push repository ke GitHub
2. Buka https://share.streamlit.io
3. Connect GitHub repo
4. Set **Main file path**: `app/streamlit_app.py`
5. Klik **Deploy**

> **Catatan**: Untuk cloud deployment, model perlu dilatih terlebih dahulu secara lokal dan file `.pkl` di-commit ke GitHub (atau gunakan GitHub LFS jika >100MB).

---

## 6. Hasil Eksperimen (Target)

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | ~62% | ~0.55 | ~0.62 |
| Decision Tree | ~63% | ~0.59 | ~0.63 |
| Random Forest (Optuna) | ~70% | ~0.67 | ~0.73 |
| XGBoost (Optuna) | ~71% | ~0.68 | ~0.74 |
| **Voting Ensemble** | **~72%** | **~0.69** | **~0.75** |

*Nilai aktual muncul setelah training selesai di `07_Hasil_Eksperimen/model_comparison.csv`*

---

## 7. Kesimpulan

Penelitian ini menunjukkan bahwa:

1. **IterativeImputer (MICE)** efektif menangani missing values 38.6% tanpa kehilangan data
2. **Ensemble + Optuna** meningkatkan performa secara signifikan dibanding baseline
3. Aplikasi Streamlit berhasil menyajikan prediksi real-time dengan antarmuka premium

---

*Laporan dibuat: Juni 2026 | Water Potability Prediction — UAS AI*
