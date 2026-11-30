"""
app.py
======
The Flask web server. It serves the two pages and the /predict endpoint
that the drawing page calls when you press Predict.

Run it from PowerShell:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import json

from flask import Flask, jsonify, render_template, request, send_from_directory

from config import METRICS_FILE, RESULTS_DIR
from predict import ModelsNotTrainedError, predict_all
from preprocess import DrawingError, preprocess_data_url

# A canvas PNG is only a few kilobytes. Anything bigger than 2 MB is rejected.
MAX_UPLOAD_BYTES = 2 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def load_metrics():
    """Read results/metrics.json written by train.py. Returns None if train.py has not been run."""
    if not METRICS_FILE.exists():
        return None
    with open(METRICS_FILE, encoding="utf-8") as file:
        return json.load(file)


@app.route("/")
def index():
    """The Draw & Predict page."""
    return render_template("index.html", metrics=load_metrics())


@app.route("/results")
def results():
    """The Results page: accuracy charts, confusion matrices, and the mistakes gallery."""
    return render_template("results.html", metrics=load_metrics())


@app.route("/results-files/<path:filename>")
def results_file(filename):
    """Serve a chart or report from the results/ folder.

    send_from_directory only serves files inside RESULTS_DIR, so a request
    such as '../app.py' is refused.
    """
    return send_from_directory(RESULTS_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    """Receive a drawing, prepare it, and return each model's answer as JSON."""
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image", "")
    if not data_url:
        return jsonify(error="No drawing was received."), 400

    # Step 1: turn the drawing into the 8 x 8 format the models understand.
    try:
        features, grid = preprocess_data_url(data_url)
    except DrawingError as error:
        return jsonify(error=str(error)), 400

    # Step 2: ask every model. This fails clearly if train.py has not been run yet.
    try:
        predictions = predict_all(features)
    except ModelsNotTrainedError as error:
        return jsonify(error=str(error)), 503

    # Attach each model's test accuracy so the page can show it next to the prediction.
    metrics = load_metrics() or {"models": {}}
    for prediction in predictions:
        stored = metrics["models"].get(prediction["key"], {})
        prediction["test_accuracy"] = stored.get("accuracy")

    return jsonify(
        predictions=predictions,
        grid=[[int(value) for value in row] for row in grid],
    )


@app.errorhandler(413)
def too_large(_error):
    """Answer oversized uploads with JSON, so the page can show a readable message."""
    return jsonify(error="The drawing is too large. Please try again."), 413


if __name__ == "__main__":
    # debug=True reloads the server when you save a file. Keep the host as 127.0.0.1
    # so the app is only reachable from your own computer.
    app.run(host="127.0.0.1", port=5000, debug=True)
