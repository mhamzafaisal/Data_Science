# 🌸 Iris Flower Classification

Classifying Iris flowers (*setosa*, *versicolor*, *virginica*) from four measurements: sepal length, sepal width, petal length and petal width.

## Overview
- **Data:** the classic Iris dataset (150 samples, 3 balanced classes, no missing values), loaded from scikit-learn
- **Goal:** predict the species and evaluate on held-out test data
- **Tools:** Python, pandas, scikit-learn, matplotlib, seaborn

## Approach
1. Exploratory data analysis (pairplot, boxplots, correlations)
2. Stratified 80/20 train/test split
3. Compared 5 models with 5-fold stratified cross-validation, with scaling inside a `Pipeline` to avoid data leakage
4. Tuned SVM and KNN with `GridSearchCV`
5. Evaluated the selected model once on the untouched test set
6. Checked feature importance with a Random Forest

## Results

| Model | CV accuracy (mean ± std) |
|---|---|
| SVM (RBF) | 0.967 ± 0.017 |
| Logistic Regression | 0.958 ± 0.026 |
| KNN | 0.958 ± 0.026 |
| Decision Tree | 0.950 ± 0.017 |
| Random Forest | 0.950 ± 0.031 |

After tuning, a **linear-kernel SVM** (C=0.1) had the best CV accuracy (0.975) and scored **93.3% accuracy on the test set** (28 of 30 correct). Both mistakes were between versicolor and virginica; setosa was classified perfectly.

![Model comparison](images/model_comparison.png)
![Confusion matrix](images/confusion_matrix.png)
![Feature importance](images/feature_importance.png)

**Key insight:** petal length and petal width account for about 86% of the Random Forest's feature importance, matching what the pairplot shows.

![Pairplot](images/pairplot.png)

## Limitations
The test set has only 30 rows, so a single mistake moves accuracy by about 3%. The cross-validation scores are a more reliable estimate than the single test score.

## Run it yourself
```bash
git clone https://github.com/mhamzafaisal/datascience.git
cd datascience/01_Iris_Flower_Classification
pip install -r requirements.txt
jupyter notebook iris_classification.ipynb
```

## Project structure
```
Iris_Flower_Classification/
├── iris_classification.ipynb
├── requirements.txt
├── README.md
└── images/
```
