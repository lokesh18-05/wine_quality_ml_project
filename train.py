from __future__ import annotations

from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from data_loader import load_dataset


RANDOM_STATE = 42
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")


def train_model() -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = load_dataset()

    X = df.drop(columns=["quality"])
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = RandomForestRegressor(
        n_estimators=350,
        random_state=RANDOM_STATE,
        min_samples_leaf=2,
        n_jobs=-1,
    )

    print("Training model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    metrics = {
        "rows": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2_score": round(float(r2), 4),
    }

    bundle = {
        "model": model,
        "features": list(X.columns),
        "feature_min": X.min().to_dict(),
        "feature_max": X.max().to_dict(),
        "feature_median": X.median().to_dict(),
        "metrics": metrics,
    }

    joblib.dump(bundle, MODEL_DIR / "wine_quality_model.joblib")

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    importance = pd.Series(
        model.feature_importances_,
        index=X.columns,
    ).sort_values(ascending=True)

    plt.figure(figsize=(9, 6))
    importance.plot(kind="barh")
    plt.title("Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, predictions, alpha=0.65)
    plt.xlabel("Actual Quality")
    plt.ylabel("Predicted Quality")
    plt.title("Actual vs Predicted Wine Quality")
    low = min(y_test.min(), predictions.min())
    high = max(y_test.max(), predictions.max())
    plt.plot([low, high], [low, high], linestyle="--")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()

    print("\nTraining complete.")
    print(f"Dataset rows : {metrics['rows']}")
    print(f"MAE          : {metrics['mae']}")
    print(f"RMSE         : {metrics['rmse']}")
    print(f"R² score     : {metrics['r2_score']}")
    print("\nSaved model to models/wine_quality_model.joblib")

    return metrics


if __name__ == "__main__":
    try:
        train_model()
    except Exception as exc:
        print(f"\nTraining failed: {exc}")
        raise SystemExit(1)
