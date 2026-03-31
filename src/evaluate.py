"""
evaluate.py
-----------
Evaluate the trained Logistic Regression model and generate plots:
  - Confusion Matrix heatmap
  - Decision Boundary plot
  - Split comparison (80/20, 75/25, 70/30)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_pipeline


# ── Output directory ────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ════════════════════════════════════════════════════════════════════════════
# 1. Prediction & metrics
# ════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, X_test_scaled, y_test):
    """
    Predict on test data and print accuracy, confusion matrix,
    and classification report.

    Parameters
    ----------
    model          : trained LogisticRegression
    X_test_scaled  : ndarray – scaled test features
    y_test         : array-like – true labels

    Returns
    -------
    y_pred : ndarray of predictions
    acc    : float accuracy score
    cm     : 2-D confusion matrix array
    """
    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    y_pred = model.predict(X_test_scaled)
    acc    = accuracy_score(y_test, y_pred)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n✅ Accuracy Score : {acc * 100:.2f}%")

    print("\n📌 Confusion Matrix:")
    print(cm)

    print("\n📌 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Purchased (0)", "Purchased (1)"]))

    return y_pred, acc, cm


# ════════════════════════════════════════════════════════════════════════════
# 2. Confusion Matrix Heatmap
# ════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, save_path: str):
    """
    Plot and save a heatmap of the confusion matrix.

    Parameters
    ----------
    cm        : 2-D array from sklearn.metrics.confusion_matrix
    save_path : str – full path where the PNG is written
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Purchased", "Purchased"],
        yticklabels=["Not Purchased", "Purchased"],
    )
    plt.title("Confusion Matrix – Logistic Regression", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"✅ Confusion matrix saved → {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# 3. Decision Boundary Plot
# ════════════════════════════════════════════════════════════════════════════

def plot_decision_boundary(model, X_scaled, y, save_path: str, title: str = "Decision Boundary"):
    """
    Plot the 2-D decision boundary of the logistic regression model.

    Works in the scaled feature space (Age, EstimatedSalary after
    StandardScaler), so the axis labels are shown as "Scaled Age" and
    "Scaled Salary".

    Parameters
    ----------
    model     : trained LogisticRegression
    X_scaled  : ndarray, shape (n, 2) – the full scaled feature set
    y         : array-like – true labels
    save_path : str – full path where the PNG is written
    title     : str – plot title
    """
    # Build a fine mesh over the scaled feature space
    h = 0.02
    x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
    y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.4, cmap="RdBu")

    # Scatter the actual data points
    y_arr = np.array(y)
    plt.scatter(
        X_scaled[y_arr == 0, 0], X_scaled[y_arr == 0, 1],
        color="red", label="Not Purchased (0)", edgecolors="k", s=40
    )
    plt.scatter(
        X_scaled[y_arr == 1, 0], X_scaled[y_arr == 1, 1],
        color="blue", label="Purchased (1)", edgecolors="k", s=40
    )

    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Scaled Age")
    plt.ylabel("Scaled Estimated Salary")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"✅ Decision boundary plot saved → {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# 4. Split comparison
# ════════════════════════════════════════════════════════════════════════════

def compare_splits(filepath: str, splits: list[float] = [0.2, 0.25, 0.30]):
    """
    Train and evaluate a Logistic Regression model for each test-split
    ratio and print a comparison table.

    Parameters
    ----------
    filepath : str    – path to the raw CSV
    splits   : list  – list of test_size fractions to compare
    """
    print("\n" + "=" * 50)
    print("SPLIT COMPARISON")
    print("=" * 50)
    print(f"{'Split':<15} {'Train samples':<18} {'Test samples':<15} {'Accuracy'}")
    print("-" * 58)

    results = {}
    for test_size in splits:
        pipeline = preprocess_pipeline(filepath, test_size=test_size, random_state=42)

        model = LogisticRegression(random_state=42)
        model.fit(pipeline["X_train_scaled"], pipeline["y_train"])

        y_pred = model.predict(pipeline["X_test_scaled"])
        acc    = accuracy_score(pipeline["y_test"], y_pred)

        train_n = len(pipeline["y_train"])
        test_n  = len(pipeline["y_test"])
        label   = f"{100 - int(test_size*100)}/{int(test_size*100)}"

        print(f"{label:<15} {train_n:<18} {test_n:<15} {acc*100:.2f}%")
        results[label] = acc

    print("=" * 50)
    best = max(results, key=results.get)
    print(f"\n🏆 Best split: {best}  →  Accuracy: {results[best]*100:.2f}%")
    return results


# ════════════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "suv_data.csv")

    # ── 80/20 pipeline ───────────────────────────────────────────────────────
    pipeline = preprocess_pipeline(DATA_PATH, test_size=0.2, random_state=42)

    from train import train_model
    model = train_model(pipeline["X_train_scaled"], pipeline["y_train"])

    # ── Evaluate ─────────────────────────────────────────────────────────────
    y_pred, acc, cm = evaluate_model(
        model, pipeline["X_test_scaled"], pipeline["y_test"]
    )

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_confusion_matrix(
        cm,
        save_path=os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    )

    # Combine train + test scaled data for boundary plot
    import numpy as np
    X_all_scaled = np.vstack([pipeline["X_train_scaled"], pipeline["X_test_scaled"]])
    import pandas as pd
    y_all = pd.concat([pipeline["y_train"], pipeline["y_test"]]).reset_index(drop=True)

    plot_decision_boundary(
        model, X_all_scaled, y_all,
        save_path=os.path.join(OUTPUT_DIR, "decision_boundary.png"),
        title="Logistic Regression – Decision Boundary (Age vs EstimatedSalary)"
    )

    # ── Split comparison ──────────────────────────────────────────────────────
    compare_splits(DATA_PATH, splits=[0.2, 0.25, 0.30])

    print("\n✅ Evaluation script finished successfully.")
