# 05_Source_Code

## Cara instalasi
```bash
pip install -r ../requirements.txt
```

## Cara menjalankan
1. Unduh dataset: `python ../04_Dataset/download_dataset.py`
2. Notebook (urut):
   - `Notebook/01_preprocessing.ipynb`  -> EDA + penanganan missing + simpan processed
   - `Notebook/02_training.ipynb`        -> baseline + metode usulan + tuning
   - `Notebook/03_evaluation.ipynb`      -> metrik + confusion matrix + ROC + comparison
3. Atau via script:
   ```bash
   python Script/preprocessing.py
   python Script/train.py
   python Script/test.py
   python Script/predict.py
   ```

## Library utama
pandas, scikit-learn, imbalanced-learn, xgboost, optuna, matplotlib, seaborn, joblib

> Catatan: isi inti modeling diisi di Fase 5 (kita kerjakan bareng, step by step).
