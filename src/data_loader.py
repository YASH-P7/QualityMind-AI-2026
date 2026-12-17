from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUT = DATA_DIR / "steel_faults.csv"

def load_uci_dataset() -> pd.DataFrame:
    dataset = fetch_ucirepo(id=198)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # UCI stores the seven fault labels as separate binary columns.
    if y.shape[1] == 1:
        labels = y.iloc[:, 0].astype(str)
    else:
        row_sums = y.fillna(0).astype(int).sum(axis=1)
        if not (row_sums == 1).all():
            raise ValueError("Expected exactly one active fault label per row.")
        labels = y.idxmax(axis=1).astype(str)

    df = X.copy()
    df["Fault_Type"] = labels.values
    df = df.dropna()
    df.to_csv(OUT, index=False)
    from src.database import save_dataset_to_sqlite
    save_dataset_to_sqlite(df)
    return df

if __name__ == "__main__":
    df = load_uci_dataset()
    print(f"Saved {len(df)} rows and {len(df.columns)-1} features to {OUT}")
    print(df["Fault_Type"].value_counts())
