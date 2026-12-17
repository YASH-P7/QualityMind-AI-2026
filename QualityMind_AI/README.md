# QualityMind AI
AI-assisted manufacturing quality analytics using the UCI Steel Plates Faults dataset.

## Features
- Exploratory quality analytics
- Seven-class steel fault prediction (Random Forest)
- Unusual-record flagging (Isolation Forest)
- Evidence-grounded GenAI quality report (optional Gemini API)
- SQLite database with SQL aggregation query
- CSV export for Power BI

## Dataset
UCI Machine Learning Repository: Steel Plates Faults (Dataset ID 198).
1,941 records, 27 numeric input features and seven fault classes.
The UCI target data is supplied as seven binary columns; the loader converts these to one `Fault_Type` label after validating one active label per row.

## Windows setup (Python 3.11 recommended)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.data_loader
python -m src.train
streamlit run app.py
```

If PowerShell blocks activation, use:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## GenAI setup (optional)
1. Copy `.env.example` to `.env`.
2. Add your Gemini API key to `GEMINI_API_KEY`.
3. Keep `.env` private; never upload it to GitHub.
4. Restart Streamlit.

Without an API key, the app still works and shows a deterministic evidence summary.

## SQL practice
The project creates `data/qualitymind.db` with a `steel_faults` table. Example query:
```sql
SELECT Fault_Type, COUNT(*) AS defect_count
FROM steel_faults
GROUP BY Fault_Type
ORDER BY defect_count DESC;
```

## Power BI
1. Run the training script and app at least once.
2. In Power BI Desktop choose **Get data > Text/CSV**.
3. Import `data/powerbi_quality_data.csv`.
4. Import `data/quality_predictions.csv` for row-level model results if desired.
5. Build visuals: defect count by type, defect share, anomaly count, and model metrics.
6. Refresh after regenerating exports.

## Important limitations
- This is a portfolio/demo model trained on a historical public dataset, not a certified factory inspection system.
- Dataset features describe recorded defect geometry/plate properties; they do not establish machine settings or causal root causes.
- Model outputs are predictions, not confirmed defects. Validate on new production data before operational use.
- GenAI output is an explanation of supplied metrics only; it must not claim causal certainty.

## Suggested interview explanation
"I built an end-to-end manufacturing quality analytics prototype. I used Python to prepare the UCI steel fault data, SQL can be added for persistent storage, Random Forest for seven-class defect prediction, Isolation Forest for unusual records, Streamlit for interactive exploration, and Power BI for business reporting. I also added an optional GenAI assistant that explains the model's metrics without treating correlations as confirmed causes."
