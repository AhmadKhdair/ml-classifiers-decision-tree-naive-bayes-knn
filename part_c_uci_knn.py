#Ahmad Khdair - 1230500
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


base_dir = Path(__file__).resolve().parent
data_path = base_dir / "data" / "wdbc.data"
output_dir = base_dir / "outputs"

data = pd.read_csv(data_path, header=None)

if data.shape != (569, 32):
    raise ValueError("Expected 569 rows and 32 columns.")

if data.isna().any().any():
    raise ValueError("The dataset contains missing values.")

diagnosis = data.iloc[:, 1].astype(str).str.strip()

if set(diagnosis.unique()) != {"B", "M"}:
    raise ValueError("Diagnosis must contain only B and M.")

X = data.iloc[:, 2:].apply(pd.to_numeric, errors="raise")
y = diagnosis.map({"B": 0, "M": 1}).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        weights="uniform",
        metric="euclidean",
    )),
])

grid = GridSearchCV(
    estimator=pipeline,
    param_grid={
        "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15]
    },
    scoring="f1",
    cv=StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    ),
)

grid.fit(X_train, y_train)

model = grid.best_estimator_

training_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

training_accuracy = accuracy_score(
    y_train,
    training_predictions,
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions,
)

precision = precision_score(
    y_test,
    test_predictions,
    pos_label=1,
    zero_division=0,
)

recall = recall_score(
    y_test,
    test_predictions,
    pos_label=1,
    zero_division=0,
)

f1 = f1_score(
    y_test,
    test_predictions,
    pos_label=1,
    zero_division=0,
)

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
)

print("Dataset: Breast Cancer Wisconsin (Diagnostic)")
print(f"Instances: {len(data)}")
print(f"Features: {X.shape[1]}")

print(
    f"Class Counts: "
    f"Benign={int((y == 0).sum())}, "
    f"Malignant={int((y == 1).sum())}"
)

print(f"Training Instances: {len(X_train)}")
print(f"Testing Instances: {len(X_test)}")

print(
    f"Selected k: "
    f"{grid.best_params_['knn__n_neighbors']}"
)

print(
    f"Mean CV F1 (Malignant): "
    f"{grid.best_score_:.4f}"
)

print(f"Training Accuracy: {training_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Precision (Malignant): {precision:.4f}")
print(f"Recall (Malignant): {recall:.4f}")
print(f"F1-score (Malignant): {f1:.4f}")

print("Confusion Matrix [Benign, Malignant]:")
print(matrix)

output_dir.mkdir(exist_ok=True)

row_totals = matrix.sum(axis=1, keepdims=True)
percentages = matrix / row_totals * 100

figure, axis = plt.subplots(figsize=(7, 6))

image = axis.imshow(
    percentages,
    cmap="Blues",
    vmin=0,
    vmax=100,
)

axis.set_xticks([0, 1])
axis.set_yticks([0, 1])

axis.set_xticklabels(["Benign", "Malignant"])
axis.set_yticklabels(["Benign", "Malignant"])

axis.set_xlabel("Predicted label")
axis.set_ylabel("True label")
axis.set_title("KNN Confusion Matrix on the Test Set")

for row in range(2):
    for column in range(2):
        text_color = (
            "white"
            if percentages[row, column] >= 50
            else "black"
        )

        axis.text(
            column,
            row,
            f"{matrix[row, column]}\n{percentages[row, column]:.1f}%",
            ha="center",
            va="center",
            color=text_color,
            fontsize=12,
        )

colorbar = figure.colorbar(
    image,
    ax=axis,
)

colorbar.set_label("Percentage within true class")

figure.tight_layout()

figure.savefig(
    output_dir / "part_c_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(figure)

print(
    "Confusion matrix saved to "
    "outputs/part_c_confusion_matrix.png"
)
