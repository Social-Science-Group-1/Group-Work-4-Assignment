# Group-Work-4-Assignment
[README.md](https://github.com/user-attachments/files/30272182/README.md)
# Comparative Analysis of Probabilistic and Non-Probabilistic ML Algorithms for Stroke Prediction

A group project comparing two families of classification algorithms — **probabilistic** (Logistic Regression, Mixed Naive Bayes) and **non-probabilistic** (SVM, KNN) — on a healthcare dataset used to predict patient stroke risk.

## Overview

Stroke prediction is a binary classification problem: given a patient's demographic, lifestyle, and health data, predict whether they will have a stroke. This project trains, tunes, and evaluates four classifiers on the same dataset to compare how well each family handles a highly imbalanced medical outcome (~5% positive cases).

## Dataset

`health_stroke_dataset.csv` — patient records including age, gender, hypertension, heart disease, marital status, work type, residence type, average glucose level, BMI, and smoking status, with `stroke` as the target label.

## Methodology

- **Preprocessing**: median imputation for missing BMI values, label encoding for categorical features, an 80/20 stratified train-test split, and standard scaling of numeric features (fit on training data only, to avoid data leakage).
- **Models trained**:
  - Logistic Regression
  - Mixed Naive Bayes (via a custom scikit-learn-compatible wrapper, since it handles categorical and continuous features with different, appropriate distributions rather than forcing a single assumption across all columns)
  - Support Vector Machine (RBF/linear kernel)
  - K-Nearest Neighbours
- **Tuning**: `GridSearchCV` with 5-fold cross-validation, optimizing for F1-score rather than accuracy, since accuracy alone is a misleading metric on an imbalanced dataset like this one.
- **Evaluation**: Accuracy, Precision, Recall, F1-score, confusion matrices, and ROC/AUC curves (for the two probabilistic models).

## Results

| Model               | Accuracy | Precision | Recall | F1-score |
|---------------------|---------:|----------:|-------:|---------:|
| Logistic Regression | 0.7476   | 0.1389    | 0.80   | 0.2367   |
| Naive Bayes         | 0.9002   | 0.1977    | 0.34   | 0.2500   |
| SVM                 | 0.7358   | 0.1333    | 0.80   | 0.2286   |
| KNN                 | 0.9354   | 0.1000    | 0.04   | 0.0571   |

ROC-AUC: Logistic Regression 0.839, Naive Bayes 0.813.

## Key Findings

- KNN and SVM's high raw accuracy is misleading: with strokes being rare, a model can score well just by predicting "no stroke" almost every time — reflected in KNN's very low recall (0.04).
- Logistic Regression and SVM used class-balancing, which trades some accuracy/precision for much better recall (0.80) — catching more true stroke cases at the cost of more false alarms.
- Naive Bayes had the best F1-score overall, offering the best balance between precision and recall without accuracy collapsing.
- For a real-world screening tool, **recall** is usually the priority metric, since missing an actual stroke risk is far costlier than a false alarm — making Logistic Regression the strongest practical candidate here, with Naive Bayes as a solid alternative.

## Tech Stack

Python, pandas, NumPy, scikit-learn, `mixed-naive-bayes`, Matplotlib, Jupyter Notebook.

## Repository Contents

- `Group_Work_4__Social_Science_1_.ipynb` — full notebook: data preprocessing, model training, hyperparameter tuning, and evaluation.

## Running the Notebook

1. Install dependencies: `pip install pandas numpy scikit-learn matplotlib mixed-naive-bayes`
2. Update the dataset file path in the notebook to point to your local copy of `health_stroke_dataset.csv`.
3. Run all cells in order.
