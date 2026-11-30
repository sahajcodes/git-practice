"""
config.py
=========
Settings shared by train.py, predict.py and app.py.

Keeping them in one place means training and the web app always agree
on file locations, model names and the train/test split.
"""

from pathlib import Path

# Folders are built from this file's location, so the project works
# no matter which folder you start PowerShell in.
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
METRICS_FILE = RESULTS_DIR / "metrics.json"

# A fixed "random seed" makes the train/test split repeatable.
# Without it, every run would shuffle the digits differently.
RANDOM_STATE = 42

# 20% of the digits are held back for testing (360 of 1,797).
TEST_SIZE = 0.20

# The three models. The key is used in file names; the name is shown in the app.
# "probability_note" explains how each model's predicted probability is produced.
MODEL_INFO = {
    "knn": {
        "name": "K-Nearest Neighbors",
        "probability_note": (
            "Share of the 5 closest training digits that show each digit. "
            "Because there are 5 neighbours, the values move in steps of 20%."
        ),
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "probability_note": (
            "Each digit gets a weighted score from the 64 pixels. Softmax turns the "
            "10 scores into numbers that add up to 100%. These are not calibrated."
        ),
    },
    "decision_tree": {
        "name": "Decision Tree",
        "probability_note": (
            "Share of training digits in the final group (leaf) the drawing reaches. "
            "The tree grows until each group holds one digit, so this is 100% for every "
            "test digit. It does not measure how sure the tree is."
        ),
    },
}
