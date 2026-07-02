#Ahmad Khdair - 1230500
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree


def main():
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "play_tennis.csv"
    output_dir = base_dir / "outputs"

    data = pd.read_csv(data_path)

    features = ["Outlook", "Temperature", "Humidity", "Wind"]
    target = "PlayTennis"

    X = data[features]
    y = data[target]

    model = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ("tree", DecisionTreeClassifier(
            criterion="entropy",
            max_depth=2,
            min_samples_leaf=3,
            random_state=42
        ))
    ])

    loocv_predictions = cross_val_predict(
        model,
        X,
        y,
        cv=LeaveOneOut()
    )

    loocv_accuracy = accuracy_score(y, loocv_predictions)
    matrix = confusion_matrix(
        y,
        loocv_predictions,
        labels=["No", "Yes"]
    )

    model.fit(X, y)

    training_predictions = model.predict(X)
    training_accuracy = accuracy_score(y, training_predictions)

    print(f"Training Accuracy: {training_accuracy:.4f}")
    print(f"LOOCV Accuracy: {loocv_accuracy:.4f}")
    print("Confusion Matrix [No, Yes]:")
    print(matrix)

    encoder = model.named_steps["encoder"]
    tree = model.named_steps["tree"]

    feature_names = encoder.get_feature_names_out(features)

    output_dir.mkdir(exist_ok=True)

    figure, axis = plt.subplots(figsize=(22, 10))

    plot_tree(
        tree,
        feature_names=feature_names,
        class_names=tree.classes_.tolist(),
        filled=True,
        rounded=True,
        fontsize=9,
        ax=axis
    )

    axis.set_title("PlayTennis Decision Tree")
    figure.tight_layout()

    figure.savefig(
        output_dir / "part_a_decision_tree.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Decision Tree saved to outputs/part_a_decision_tree.png")


if __name__ == "__main__":
    main()
