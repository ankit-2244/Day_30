"""
train.py
--------
Train a Logistic Regression model on the SUV Purchase dataset.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.linear_model import LogisticRegression
from preprocessing import preprocess_pipeline


def train_model(X_train_scaled, y_train, random_state: int = 42):
    """
    Train a Logistic Regression model.

    Parameters
    ----------
    X_train_scaled : ndarray
        Scaled training features.
    y_train : array-like
        Training target labels.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    model : trained LogisticRegression instance
    """
    print("\n🚀 Training Logistic Regression model...")

    model = LogisticRegression(random_state=random_state)
    model.fit(X_train_scaled, y_train)

    print("✅ Model training complete!")
    print(f"   Intercept  : {model.intercept_[0]:.4f}")
    print(f"   Coefficients (Age, EstimatedSalary): {model.coef_[0]}")

    return model


if __name__ == "__main__":
    # ── Paths ────────────────────────────────────────────────────────────────
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "suv_data.csv")

    # ── Preprocess ───────────────────────────────────────────────────────────
    pipeline = preprocess_pipeline(DATA_PATH, test_size=0.2, random_state=42)

    X_train_scaled = pipeline["X_train_scaled"]
    y_train        = pipeline["y_train"]

    # ── Train ─────────────────────────────────────────────────────────────────
    model = train_model(X_train_scaled, y_train)

    print("\n✅ Training script finished successfully.")
