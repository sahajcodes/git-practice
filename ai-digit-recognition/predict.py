"""
predict.py
==========
Loads the saved models and asks each one what digit a processed drawing shows.

The input must be the (1, 64) feature row made by preprocess.py. That row has
the same shape and value range as load_digits.data, which is what the models
were trained on.
"""

from functools import lru_cache

import joblib

from config import MODEL_INFO, MODELS_DIR


class ModelsNotTrainedError(RuntimeError):
    """Raised when a model file is missing because train.py has not been run yet."""


@lru_cache(maxsize=1)
def load_models():
    """Load the three saved models from models/.

    @lru_cache means this runs once; later calls reuse the models already in memory.
    Loading from disk on every request would be slow and unnecessary.
    """
    loaded = {}
    for key in MODEL_INFO:
        path = MODELS_DIR / f"{key}.joblib"
        if not path.exists():
            raise ModelsNotTrainedError("The models have not been trained yet. Run 'python train.py' first.")
        loaded[key] = joblib.load(path)
    return loaded


def predict_all(features, top_n=3):
    """Run every model on one drawn digit.

    Returns a list with one dictionary per model:
      predicted_digit       the digit the model chooses (model.predict)
      top_probabilities     the digits the model ranks highest, with their predicted probabilities
      probability_note      how this model produces its probabilities (see config.py)

    Predicted probabilities are not directly comparable between models. Each model
    builds them in a different way, as explained in probability_note.
    """
    results = []
    for key, model in load_models().items():
        predicted_digit = int(model.predict(features)[0])

        # predict_proba returns one number per digit. model.classes_ gives the digit
        # for each position, so we pair them up correctly.
        probabilities = model.predict_proba(features)[0]
        classes = [int(c) for c in model.classes_]
        ranked = sorted(zip(classes, probabilities), key=lambda pair: pair[1], reverse=True)

        results.append({
            "key": key,
            "name": MODEL_INFO[key]["name"],
            "predicted_digit": predicted_digit,
            "top_probabilities": [
                {"digit": digit, "probability": round(float(probability), 4)}
                for digit, probability in ranked[:top_n]
            ],
            "probability_note": MODEL_INFO[key]["probability_note"],
        })
    return results
