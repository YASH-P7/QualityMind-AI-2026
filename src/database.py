from pathlib import Path
import sqlite3
import pandas as pd
from src.data_loader import ROOT, DATA_DIR

DB_PATH = DATA_DIR / "qualitymind.db"

def save_dataset_to_sqlite(df: pd.DataFrame) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("steel_faults", conn, if_exists="replace", index=False)

def get_fault_summary() -> pd.DataFrame:
    query = """
    SELECT Fault_Type, COUNT(*) AS defect_count
    FROM steel_faults
    GROUP BY Fault_Type
    ORDER BY defect_count DESC
    """
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)
