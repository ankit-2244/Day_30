# 🚗 SUV Purchase Prediction — Logistic Regression

A complete, end-to-end Machine Learning pipeline using **Logistic Regression** to predict whether a customer will purchase an SUV, based on their age and estimated salary.

---

## 📁 Project Structure

```
suv_project/
├── notebooks/
│   └── analysis.ipynb          # Full step-by-step Jupyter notebook
├── src/
│   ├── preprocessing.py        # Data loading, encoding, scaling functions
│   ├── train.py                # Model training
│   └── evaluate.py             # Evaluation metrics + plots
├── outputs/
│   ├── confusion_matrix.png    # Confusion matrix heatmap
│   └── decision_boundary.png   # 2D decision boundary plot
├── suv_data.csv                # Dataset
├── report.md                   # Full project report with Q&A
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 📊 Dataset

| Column | Description |
|--------|-------------|
| User ID | Unique identifier (NOT used as feature) |
| Gender | Male / Female (encoded: Male=1, Female=0) |
| Age | Customer age in years |
| EstimatedSalary | Annual salary estimate |
| **Purchased** | **Target: 0 = Not Purchased, 1 = Purchased** |

- **Total records:** 400
- **Missing values:** None
- **Features used:** Age, EstimatedSalary (only)

---

## ⚙️ Steps Performed

1. **Data Loading & Exploration** — shape, dtypes, missing values, distribution
2. **Data Preprocessing** — encode Gender, select features, define X and y
3. **Train-Test Split** — 80/20 (default), also tested 75/25 and 70/30
4. **Feature Scaling** — StandardScaler (fit on train only, applied to both)
5. **Model Training** — Logistic Regression (sklearn)
6. **Evaluation** — Accuracy, Confusion Matrix, Classification Report
7. **Visualization** — Confusion Matrix heatmap, Decision Boundary plot
8. **Split Comparison** — 80/20 vs 75/25 vs 70/30

---

## 📈 Results

| Split | Accuracy |
|-------|----------|
| **80/20** | **86.25%** |
| 75/25 | 86.00% |
| 70/30 | 85.00% |

**Best split:** 80/20 with 86.25% accuracy

### Confusion Matrix (80/20 split)
```
[[50  2]
 [ 9 19]]
```
- True Negatives: 50 | False Positives: 2
- False Negatives: 9 | True Positives: 19

---

## 🚀 How to Run Locally

### 1. Clone or download the project
```bash
git clone https://github.com/your-username/suv-logistic-regression.git
cd suv-logistic-regression
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Option A — Run the Jupyter Notebook (Recommended)
```bash
jupyter notebook notebooks/analysis.ipynb
```
Open the notebook and run all cells from top to bottom.

### 4. Option B — Run Python scripts directly
```bash
# Train the model
python src/train.py

# Evaluate + generate plots
python src/evaluate.py
```
Plots are saved to `outputs/`.

### 5. Option C — Use preprocessing module in your own code
```python
from src.preprocessing import preprocess_pipeline

pipeline = preprocess_pipeline("suv_data.csv", test_size=0.2)
X_train = pipeline["X_train_scaled"]
y_train = pipeline["y_train"]
```

---

## 📦 Requirements

See `requirements.txt`. Key libraries:
- `pandas` — data manipulation
- `numpy` — numerical operations
- `scikit-learn` — ML pipeline
- `matplotlib` — plotting
- `seaborn` — statistical visualization
- `jupyter` — notebook interface

---

## 📝 Key Concepts

| Concept | Explanation |
|---------|------------|
| Logistic Regression | Binary classification using sigmoid function |
| StandardScaler | Normalizes features to zero mean, unit variance |
| Data Leakage | Prevented by fitting scaler only on training data |
| Confusion Matrix | Table of TP, TN, FP, FN predictions |
| 80/20 Split | 80% training, 20% testing — the standard default |

---

## 👨‍💻 Author Notes

- All results are **reproducible** (`random_state=42` used everywhere)
- `User ID` is intentionally excluded from features
- Gender encoding: `Male → 1`, `Female → 0`
- Scaler is fit on training data **only** to prevent data leakage

---

*Academic assignment submission — Logistic Regression ML Pipeline*
