"""
CodeAlpha ML Internship - Task 4: Disease Prediction from Medical Data
Dataset: Breast Cancer Wisconsin (Diagnostic), from the UCI ML Repository
         (bundled with scikit-learn, so no download is needed).
Models:  Logistic Regression, SVM, Random Forest, XGBoost (if installed)
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
RANDOM_STATE = 42

# ---------------------------------------------------------------- 1. Load data
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target  # target: 0 = malignant, 1 = benign
print(f"Dataset shape: {X.shape}")
print("Class balance:\n", y.value_counts().rename({0: "malignant", 1: "benign"}), "\n")

# ------------------------------------------------------------------ 2. EDA plot
plt.figure(figsize=(10, 8))
sns.heatmap(X.iloc[:, :10].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation of the first 10 features")
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_heatmap.png", dpi=120)
plt.close()

# ------------------------------------------------------------ 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# ---------------------------------------------------------------- 4. Models
models = {
    "Logistic Regression": Pipeline(
        [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
    ),
    "SVM": Pipeline(
        [("scale", StandardScaler()),
         ("clf", SVC(probability=True, random_state=RANDOM_STATE))]
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE
    ),
}

try:  # XGBoost is optional
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3,
        eval_metric="logloss", random_state=RANDOM_STATE,
    )
except ImportError:
    print("XGBoost not installed - skipping it (pip install xgboost to include it).\n")

# --------------------------------------------------------- 5. Train + evaluate
rows, fitted = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    fitted[name] = model
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })

results = pd.DataFrame(rows).set_index("Model").round(4)
print("=== Test-set results ===")
print(results, "\n")
results.to_csv(f"{OUT}/model_comparison.csv")

# --------------------------------------------- 6. Tune the best model (by F1)
best_name = results["F1"].idxmax()
print(f"Best baseline model: {best_name}")

if best_name == "SVM":
    grid = {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]}
    search = GridSearchCV(models[best_name], grid, cv=5, scoring="f1")
elif best_name == "Logistic Regression":
    grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
    search = GridSearchCV(models[best_name], grid, cv=5, scoring="f1")
elif best_name == "Random Forest":
    grid = {"max_depth": [None, 5, 10], "min_samples_split": [2, 5]}
    search = GridSearchCV(models[best_name], grid, cv=5, scoring="f1")
else:
    grid = {"max_depth": [2, 3, 4], "n_estimators": [200, 300]}
    search = GridSearchCV(models[best_name], grid, cv=5, scoring="f1")

search.fit(X_train, y_train)
tuned = search.best_estimator_
print("Best params:", search.best_params_)

pred = tuned.predict(X_test)
print("\n=== Tuned model: classification report ===")
print(classification_report(y_test, pred, target_names=["malignant", "benign"]))

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["malignant", "benign"], cmap="Blues"
)
plt.title(f"Confusion matrix - tuned {best_name}")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrix.png", dpi=120)
plt.close()

# ---------------------------------------------------- 7. Feature importance
rf = fitted["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)
plt.figure(figsize=(8, 5))
imp[::-1].plot(kind="barh")
plt.title("Top 10 features (Random Forest)")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=120)
plt.close()
print("Saved plots and results to ./outputs")
