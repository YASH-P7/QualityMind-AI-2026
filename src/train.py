from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.data_loader import ROOT, DATA_DIR, load_uci_dataset

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

def train():
    csv_path = DATA_DIR / "steel_faults.csv"
    df = pd.read_csv(csv_path) if csv_path.exists() else load_uci_dataset()
    from src.database import save_dataset_to_sqlite
    save_dataset_to_sqlite(df)

    target = "Fault_Type"
    X = df.drop(columns=[target])
    y = df[target].astype(str)
    X = X.apply(pd.to_numeric, errors="coerce")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    classifier = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=350,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1
        ))
    ])
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=classifier.classes_
        ).tolist(),
        "classes": classifier.classes_.tolist(),
        "feature_names": X.columns.tolist(),
        "test_rows": int(len(y_test)),
        "random_state": 42
    }

    # Isolation Forest is trained on training features only.
    anomaly_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            n_estimators=250, contamination=0.05, random_state=42
        ))
    ])
    anomaly_model.fit(X_train)

    joblib.dump(classifier, MODEL_DIR / "fault_classifier.joblib")
    joblib.dump(anomaly_model, MODEL_DIR / "anomaly_detector.joblib")
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    test_output = X_test.copy()
    test_output["Actual_Fault"] = y_test
    test_output["Predicted_Fault"] = predictions
    test_output["Correct_Prediction"] = (
        test_output["Actual_Fault"] == test_output["Predicted_Fault"]
    )
    test_output.to_csv(DATA_DIR / "quality_predictions.csv", index=True, index_label="Record_ID")

    full_output = df.copy()
    full_output["Predicted_Fault"] = classifier.predict(X)
    full_output["Anomaly_Flag"] = (
        anomaly_model.predict(X) == -1
    ).astype(int)
    full_output.to_csv(DATA_DIR / "powerbi_quality_data.csv", index=False)

    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.3f}")
    print("Models and Power BI exports saved.")

if __name__ == "__main__":
    train()
