"""
train.py
========
Trains the three models, tests each one, and saves everything the web app needs.

Run it once from PowerShell, and again if you change a model:
    python train.py

What it does:
1. Loads the 1,797 digits from scikit-learn (load_digits).
2. Splits them into 80% training and 20% testing (stratified, fixed seed).
3. Trains KNN, Logistic Regression and Decision Tree on the SAME training digits.
4. Tests each model on the SAME test digits, which it never saw during training.
5. Saves the models to models/ and the results (metrics, reports, charts) to results/.
"""

import json
import platform
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # draw charts straight into files; no pop-up windows
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from config import MODEL_INFO, METRICS_FILE, MODELS_DIR, RANDOM_STATE, RESULTS_DIR, TEST_SIZE

DIGITS = list(range(10))   # the ten classes, 0 to 9
EXAMPLES_PER_ROW = 12      # how many correct and mistaken digits to show per model
TOP_CONFUSIONS = 5         # how many common mistakes to list


def make_models():
    """Create a fresh, untrained copy of each model.

    The values below are hyperparameters: settings we choose before training.
      - KNN: n_neighbors=5 means "look at the 5 closest training digits".
      - Logistic Regression: max_iter=1000 gives the solver enough steps to finish.
      - Decision Tree: random_state fixes how ties are broken, so results repeat.
    """
    return {
        "knn": KNeighborsClassifier(n_neighbors=5),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "decision_tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }


def load_split():
    """Load the digits and split them into training and testing sets.

    stratify=digits.target keeps each digit's share the same in both sets.
    Returns the full dataset plus the training and test parts. idx_test holds
    each test digit's position in the full dataset, so we can show its image later.
    """
    digits = load_digits()
    all_positions = np.arange(len(digits.target))
    X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
        digits.data,
        digits.target,
        all_positions,
        test_size=TEST_SIZE,
        stratify=digits.target,
        random_state=RANDOM_STATE,
    )
    return digits, X_train, X_test, y_train, y_test, idx_test


def top_confusions(cm, how_many=TOP_CONFUSIONS):
    """Find the most common mistakes: (true digit, predicted digit) pairs with the highest counts.

    Correct answers sit on the diagonal of the confusion matrix, so we set that
    diagonal to zero and look only at the mistakes.
    """
    mistakes_only = cm.copy()
    np.fill_diagonal(mistakes_only, 0)
    pairs = []
    for true_digit in DIGITS:
        for predicted_digit in DIGITS:
            count = int(mistakes_only[true_digit, predicted_digit])
            if count > 0:
                pairs.append({"true": true_digit, "predicted": predicted_digit, "count": count})
    pairs.sort(key=lambda pair: pair["count"], reverse=True)
    return pairs[:how_many]


def evaluate(y_true, y_pred, idx_test):
    """Compute every number we report for one model. Returns a dictionary."""
    cm = confusion_matrix(y_true, y_pred, labels=DIGITS)
    report = classification_report(y_true, y_pred, labels=DIGITS, output_dict=True, zero_division=0)

    # Record every test digit the model got wrong, so the results page can show them.
    mistakes = [
        {"dataset_index": int(idx_test[i]), "true": int(t), "predicted": int(p)}
        for i, (t, p) in enumerate(zip(y_true, y_pred))
        if t != p
    ]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # Macro F1 = the F1-score of each digit, averaged, so every digit counts equally.
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {
            str(d): {key: float(report[str(d)][key]) for key in ("precision", "recall", "f1-score", "support")}
            for d in DIGITS
        },
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions(cm),
        "mistakes": mistakes,
        "mistake_count": len(mistakes),
    }


def save_confusion_matrix_chart(cm, title, path):
    """Draw the 10 x 10 confusion matrix with the count written in every cell."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(DIGITS)
    ax.set_yticks(DIGITS)
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title(title)

    # Write each count. Use white text on dark cells so it stays readable.
    dark_cell_level = cm.max() / 2
    for true_digit in DIGITS:
        for predicted_digit in DIGITS:
            value = cm[true_digit, predicted_digit]
            ax.text(predicted_digit, true_digit, str(value), ha="center", va="center", fontsize=8,
                    color="white" if value > dark_cell_level else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_examples_figure(digits, y_true, y_pred, idx_test, title, path):
    """Show correct predictions (top row) and mistakes (bottom row) as digit images.

    The digits are drawn white-on-black, the same way the canvas looks, so you
    can compare the training images with what you draw.
    """
    correct_positions = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]][:EXAMPLES_PER_ROW]
    mistake_positions = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]][:EXAMPLES_PER_ROW]

    fig, axes = plt.subplots(2, EXAMPLES_PER_ROW, figsize=(EXAMPLES_PER_ROW * 1.1, 2 * 1.6))
    for ax in axes.ravel():
        ax.axis("off")

    rows = [("correct", correct_positions, "green"), ("mistake", mistake_positions, "firebrick")]
    for row_number, (label, positions, colour) in enumerate(rows):
        for column, position in enumerate(positions):
            ax = axes[row_number, column]
            ax.imshow(digits.images[idx_test[position]], cmap="gray", vmin=0, vmax=16)
            ax.set_title(f"true {y_true[position]}\npred {y_pred[position]}", fontsize=8, color=colour)
        if positions:
            # Put the row name at the left edge of the first image in that row.
            axes[row_number, 0].text(-0.6, 0.5, label, transform=axes[row_number, 0].transAxes,
                                     rotation=90, va="center", ha="right", fontsize=9, color=colour)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_accuracy_chart(results, test_size, path):
    """Bar chart of test accuracy. The vertical axis starts at 0 so the bars are not exaggerated."""
    names = [results[key]["name"] for key in results]
    percentages = [results[key]["accuracy"] * 100 for key in results]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, percentages, color=["#4f46e5", "#0ea5e9", "#10b981"][:len(names)])
    ax.set_ylim(0, 110)                      # headroom so the labels fit above the bars
    ax.set_yticks(range(0, 101, 20))         # but the scale itself stops at 100%
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(f"Test accuracy on the same {test_size} digits")
    for bar, value in zip(bars, percentages):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    digits, X_train, X_test, y_train, y_test, idx_test = load_split()
    print(f"Digits in total: {len(digits.target)}")
    print(f"Training digits: {len(y_train)}   Testing digits: {len(y_test)}")
    print("Every model below is trained on the same training digits and tested on the same test digits.\n")

    results = {}
    for key, model in make_models().items():
        name = MODEL_INFO[key]["name"]
        print(f"Training {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = evaluate(y_test, y_pred, idx_test)
        metrics["name"] = name
        metrics["probability_note"] = MODEL_INFO[key]["probability_note"]
        results[key] = metrics

        # Save the trained model so the web app can load it without retraining.
        joblib.dump(model, MODELS_DIR / f"{key}.joblib")

        # Save the text report and the charts for this model.
        report_text = classification_report(y_test, y_pred, labels=DIGITS, zero_division=0)
        (RESULTS_DIR / f"classification_report_{key}.txt").write_text(report_text, encoding="utf-8")
        save_confusion_matrix_chart(np.array(metrics["confusion_matrix"]), f"{name}: confusion matrix",
                                    RESULTS_DIR / f"confusion_matrix_{key}.png")
        save_examples_figure(digits, y_test, y_pred, idx_test, f"{name}: correct predictions and mistakes",
                             RESULTS_DIR / f"examples_{key}.png")

        print(f"  accuracy {metrics['accuracy'] * 100:.2f}%   macro F1 {metrics['macro_f1']:.3f}   "
              f"mistakes {metrics['mistake_count']} of {len(y_test)}\n")

    save_accuracy_chart(results, len(y_test), RESULTS_DIR / "accuracy_comparison.png")

    summary = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "split": {
            "total_digits": len(digits.target),
            "train_size": len(y_train),
            "test_size": len(y_test),
            "stratified": True,
            "random_state": RANDOM_STATE,
        },
        "model_order": list(results),
        "models": results,
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("Summary (test set)")
    print(f"{'Model':<24}{'Accuracy':>10}{'Macro F1':>11}{'Mistakes':>10}")
    for key in results:
        m = results[key]
        print(f"{m['name']:<24}{m['accuracy'] * 100:>9.2f}%{m['macro_f1']:>11.3f}{m['mistake_count']:>10}")
    print(f"\nSaved models to {MODELS_DIR}")
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
