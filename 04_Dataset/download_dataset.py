"""Unduh Water Potability dari mirror GitHub (tanpa perlu API key Kaggle)."""
import pandas as pd, os

URL = "https://raw.githubusercontent.com/rene-gith/water-potability/main/water_potability.csv"
OUT = os.path.join(os.path.dirname(__file__), "Raw_Dataset", "water_potability.csv")

def main():
    df = pd.read_csv(URL)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Tersimpan: {OUT}  shape={df.shape}")
    print("Missing:\n", df.isna().sum())
    print("Class balance:\n", df['Potability'].value_counts(normalize=True))

if __name__ == "__main__":
    main()
