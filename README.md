# CodeAlpha_DiseasePrediction

Machine Learning Internship, Task 4: **Disease Prediction from Medical Data**.

## Objective
Predict whether a tumour is malignant or benign from patient measurements.

## Dataset
Breast Cancer Wisconsin (Diagnostic) from the UCI ML Repository. It has 569 samples and 30 numeric features, and is bundled with scikit-learn, so nothing needs downloading.

## Models
- Logistic Regression
- Support Vector Machine (RBF kernel)
- Random Forest
- XGBoost (used automatically if installed)

Scaling is done inside a pipeline, so no information leaks from the test set. The best model by F1 is then tuned with 5-fold GridSearchCV.

## Results (20% stratified test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 |
| SVM | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9950 |
| Random Forest | 0.9474 | 0.9583 | 0.9583 | 0.9583 | 0.9937 |

Plots and the comparison table are saved to `outputs/`.

## Run it
```bash
pip install scikit-learn pandas matplotlib seaborn xgboost
python disease_prediction.py
```

## Notes
In medical screening, recall on the malignant class matters most, because a missed positive is costlier than a false alarm. A real system would also need larger, more varied data and clinical validation.
