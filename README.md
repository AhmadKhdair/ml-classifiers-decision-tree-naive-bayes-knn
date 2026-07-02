# Machine Learning Classifiers — Decision Trees, Naive Bayes & KNN

Three classification experiments built for the AI course (ENCS3340) at Birzeit University, covering decision trees, model comparison, and hyperparameter-tuned KNN on a real medical dataset.

Author: Ahmad Khdair (1230500)

## What it does

**Part A — Decision Tree (`part_a_decision_tree.py`)**
Trains a decision tree classifier on the classic PlayTennis dataset (14 rows), evaluated with Leave-One-Out Cross-Validation. Outputs the trained tree visualization and evaluation metrics.

**Part B — Model Comparison (`part_b_comparison.py`)**
Compares a Decision Tree classifier against a Categorical Naive Bayes classifier on the same PlayTennis dataset, evaluating both with Leave-One-Out Cross-Validation and comparing predictions.

**Part C — KNN on UCI Breast Cancer Data (`part_c_uci_knn.py`)**
Trains a K-Nearest-Neighbors classifier on the UCI Wisconsin Diagnostic Breast Cancer (WDBC) dataset (569 samples, 30 features), with hyperparameter tuning via grid search and stratified cross-validation. Reports accuracy, precision, recall, F1, and a confusion matrix.

## Usage

```bash
python part_a_decision_tree.py
python part_b_comparison.py
python part_c_uci_knn.py
```

Each script reads its dataset from `data/` and writes results to `outputs/`.

## Requirements

```
pandas
scikit-learn
matplotlib
```

## Project structure

```
part_a_decision_tree.py    # Decision tree on PlayTennis (LOOCV)
part_b_comparison.py       # Decision Tree vs Naive Bayes comparison
part_c_uci_knn.py          # KNN with grid search on UCI WDBC dataset
data/
├── play_tennis.csv        # PlayTennis dataset (Parts A & B)
└── wdbc.data               # UCI Wisconsin breast cancer dataset (Part C)
outputs/
├── part_a_decision_tree.png        # Trained decision tree visualization
├── part_a_best_decision_tree.png   # Best tree after tuning
├── part_a_grid_search_results.csv
├── part_b_classifier_results.csv   # Decision Tree vs Naive Bayes metrics
├── part_b_prediction_comparison.csv
└── part_c_confusion_matrix.png     # KNN confusion matrix on WDBC data
```

## Results

See `ENCS3340_Project2_Report_1230500.pdf` for the full write-up, methodology, and analysis of all three parts.
