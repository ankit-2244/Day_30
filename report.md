# 📊 Project Report – Logistic Regression on SUV Purchase Dataset

---

## 1. Logistic Regression — Explained

### What is it?
Logistic Regression is a **supervised machine learning algorithm** used for **binary classification**. It learns a linear decision boundary and passes it through the **sigmoid (logistic) function** to output a probability:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Where `z = w₁·x₁ + w₂·x₂ + b` (a linear combination of features).

- If **σ(z) ≥ 0.5** → predict class **1** (Purchased)
- If **σ(z) < 0.5** → predict class **0** (Not Purchased)

### Why "Regression" in the name?
Despite the name, it is a **classification** algorithm. The word "regression" refers to the fact that it uses a linear regression internally — but the final output is a class label, not a continuous number.

---

## 2. Dataset Overview

| Property | Value |
|----------|-------|
| Total Rows | 400 |
| Features Used | Age, EstimatedSalary |
| Target Variable | Purchased (0 = No, 1 = Yes) |
| Class Distribution | 0: 257 (64.25%), 1: 143 (35.75%) |
| Missing Values | None |

### Why only Age and EstimatedSalary?
- **User ID** is an identifier, not a predictor — using it would cause data leakage.
- **Gender** is excluded per assignment requirements.
- Age and EstimatedSalary are the strongest predictors of purchasing behaviour.

---

## 3. Data Preprocessing Steps

1. **Loaded** dataset with `pandas.read_csv()`
2. **Checked** for missing values → none found
3. **Encoded** Gender: Male=1, Female=0 (Label Encoding)
4. **Selected** features: `X = df[["Age", "EstimatedSalary"]]`
5. **Defined** target: `y = df["Purchased"]`
6. **Split** data: 80% train / 20% test
7. **Scaled** features with `StandardScaler` (fit on train only)

> ⚠️ **Critical:** StandardScaler must be fit on training data only. Fitting on all data would leak test information into training — inflating accuracy scores.

---

## 4. Model Performance (80/20 Split)

| Metric | Value |
|--------|-------|
| **Accuracy** | **86.25%** |
| Precision (Not Purchased) | 0.85 |
| Recall (Not Purchased) | 0.96 |
| F1-Score (Not Purchased) | 0.90 |
| Precision (Purchased) | 0.90 |
| Recall (Purchased) | 0.68 |
| F1-Score (Purchased) | 0.78 |

### Confusion Matrix

```
[[50  2]
 [ 9 19]]
```

| | Predicted: 0 | Predicted: 1 |
|---|---|---|
| **Actual: 0** | 50 (TN) | 2 (FP) |
| **Actual: 1** | 9 (FN) | 19 (TP) |

**Interpretation:**
- The model correctly identifies 50 out of 52 "Not Purchased" cases (96% recall)
- It correctly identifies 19 out of 28 "Purchased" cases (68% recall)
- The model is slightly conservative — it under-predicts purchases (9 false negatives)

---

## 5. Split Comparison Results

| Split | Train Samples | Test Samples | Accuracy |
|-------|--------------|-------------|----------|
| **80/20** | 320 | 80 | **86.25%** |
| 75/25 | 300 | 100 | 86.00% |
| 70/30 | 280 | 120 | 85.00% |

### Conclusion
The **80/20 split** delivers the best accuracy (86.25%). This is expected because it provides the most training data while still maintaining a meaningful test set. As we reduce training data (70/30), performance drops slightly.

---

## 6. Interview Questions & Answers

### Q1: What is Logistic Regression?
Logistic Regression is a supervised machine learning algorithm used for **binary classification** problems. It models the probability that a data point belongs to a particular class using the sigmoid function, which maps any real number to a value between 0 and 1.

### Q2: Is it Classification or Regression? Why?
It is **Classification**, even though the name contains the word "Regression."
- The output is a **class label** (0 or 1), not a continuous value.
- The term "logistic regression" comes from the logistic (sigmoid) function used internally.
- It solves the question: "Does this customer buy the SUV? Yes or No?"

### Q3: What is a Confusion Matrix?
A confusion matrix is a **2×2 evaluation table** that shows how well a classification model performs:

|            | Predicted: 0 | Predicted: 1 |
|------------|-------------|-------------|
| **True: 0** | True Negative (TN) | False Positive (FP) |
| **True: 1** | False Negative (FN) | True Positive (TP) |

Key derived metrics:
- **Accuracy** = (TP + TN) / Total
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)

### Q4: Python Code

```python
# ── Train-Test Split ────────────────────────────────────────
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,     # 20% for testing
    random_state=42    # reproducibility
)

# ── Feature Scaling ─────────────────────────────────────────
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit + transform on train
X_test_scaled  = scaler.transform(X_test)        # only transform on test
```

---

## 7. AI Task Evaluation (Part D)

**Prompt:** *"Explain Logistic Regression with Python example using sklearn on SUV dataset"*

| Criterion | Result |
|-----------|--------|
| Code correctness | ✅ Correct |
| Steps completeness | ⚠️ Partial |
| Missing elements | Confusion matrix, classification report, plots, split comparison |
| Code quality | ⚠️ No comments, no explanation of data leakage prevention |

**Verdict:** AI-generated code is a valid minimal example, but this complete project delivers far more depth, modularity, and documentation.

---

*Generated for academic submission — SUV Purchase Logistic Regression Project*
