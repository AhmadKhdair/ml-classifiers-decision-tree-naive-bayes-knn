
# Ahmad Khdair - 1230500

from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier


def main():
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "play_tennis.csv"
    output_dir = base_dir / "outputs"

    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(data_path)

    features = [
        "Outlook",
        "Temperature",
        "Humidity",
        "Wind"
    ]

    target = "PlayTennis"

    X = data[features]
    y = data[target]

    categories = [
        ["Overcast", "Rain", "Sunny"],
        ["Cool", "Hot", "Mild"],
        ["High", "Normal"],
        ["Strong", "Weak"]
    ]

    loo = LeaveOneOut()

    decision_tree = Pipeline([
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        ),
        (
            "classifier",
            DecisionTreeClassifier(
                criterion="entropy",
                max_depth=2,
                min_samples_leaf=3,
                random_state=42
            )
        )
    ])


    naive_bayes = Pipeline([
        (
            "encoder",
            OrdinalEncoder(
                categories=categories,
                dtype=int
            )
        ),
        (
            "classifier",
            CategoricalNB(
                alpha=0.25,
                fit_prior=False,
                min_categories=[3, 3, 2, 2]
            )
        )
    ])


    tree_predictions = cross_val_predict(
        decision_tree,
        X,
        y,
        cv=loo
    )

    nb_predictions = cross_val_predict(
        naive_bayes,
        X,
        y,
        cv=loo
    )

    decision_tree.fit(X, y)
    naive_bayes.fit(X, y)

    tree_training_accuracy = accuracy_score(
        y,
        decision_tree.predict(X)
    )

    nb_training_accuracy = accuracy_score(
        y,
        naive_bayes.predict(X)
    )

    tree_loocv_accuracy = accuracy_score(
        y,
        tree_predictions
    )

    nb_loocv_accuracy = accuracy_score(
        y,
        nb_predictions
    )

    tree_matrix = confusion_matrix(
        y,
        tree_predictions,
        labels=["No", "Yes"]
    )

    nb_matrix = confusion_matrix(
        y,
        nb_predictions,
        labels=["No", "Yes"]
    )

    tree_correct = int(
        (tree_predictions == y.to_numpy()).sum()
    )

    nb_correct = int(
        (nb_predictions == y.to_numpy()).sum()
    )

    results = pd.DataFrame({
        "Classifier": [
            "Decision Tree",
            "Categorical Naive Bayes"
        ],
        "Training Accuracy": [
            tree_training_accuracy,
            nb_training_accuracy
        ],
        "LOOCV Accuracy": [
            tree_loocv_accuracy,
            nb_loocv_accuracy
        ],
        "Correct Predictions": [
            tree_correct,
            nb_correct
        ]
    })

    comparison = pd.DataFrame({
        "Day": data["Day"],
        "Actual": y,
        "Decision Tree": tree_predictions,
        "Naive Bayes": nb_predictions
    })

    different_predictions = comparison[
        comparison["Decision Tree"]
        != comparison["Naive Bayes"]
    ]

    incorrect_predictions = comparison[
        (comparison["Decision Tree"] != comparison["Actual"])
        |
        (comparison["Naive Bayes"] != comparison["Actual"])
    ]

    print("Classifier Comparison:")
    print(results.round(4).to_string(index=False))

    print("\nDecision Tree Confusion Matrix [No, Yes]:")
    print(tree_matrix)

    print("\nCategorical Naive Bayes Confusion Matrix [No, Yes]:")
    print(nb_matrix)

    print("\nDifferent Predictions:")

    if different_predictions.empty:
        print("Both classifiers produced identical predictions.")
    else:
        print(different_predictions.to_string(index=False))

    print("\nIncorrect Predictions:")

    if incorrect_predictions.empty:
        print("No incorrect predictions.")
    else:
        print(incorrect_predictions.to_string(index=False))

    results.to_csv(
        output_dir / "part_b_classifier_results.csv",
        index=False
    )

    comparison.to_csv(
        output_dir / "part_b_prediction_comparison.csv",
        index=False
    )

    print(
        "\nResults saved to: "
        "outputs/part_b_classifier_results.csv"
    )

    print(
        "Predictions saved to: "
        "outputs/part_b_prediction_comparison.csv"
    )
    encoder = decision_tree.named_steps["encoder"]
    clf = decision_tree.named_steps["classifier"]
    feature_names = encoder.get_feature_names_out().tolist()

    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=["No", "Yes"],
        filled=True,
        rounded=False,
        ax=ax,
        fontsize=9,
    )
    ax.set_title("PlayTennis Decision Tree", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_dir / "part_b_decision_tree.png", dpi=120, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()