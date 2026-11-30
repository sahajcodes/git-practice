"""
test_project.py
===============
Automatic checks for the project. Run them from PowerShell with:
    python -m unittest test_project -v

- The preprocessing tests always run.
- The model and web-app tests need the trained models, so they are skipped
  with a clear message until you have run:  python train.py
"""

import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw
from sklearn.datasets import load_digits

from config import METRICS_FILE, MODEL_INFO, MODELS_DIR, RESULTS_DIR
from preprocess import DrawingError, GRID_SIZE, MAX_VALUE, grid_to_features, preprocess_data_url, preprocess_drawing

CANVAS = 280


# ---------- Helpers that build test drawings ----------

def blank_canvas():
    """A black 280 x 280 image, like the empty drawing box."""
    return Image.new("RGB", (CANVAS, CANVAS), (0, 0, 0))


def draw_seven(image, left, top, width, height, stroke=24):
    """Draw a simple '7' in white: one horizontal bar and one diagonal stroke."""
    draw = ImageDraw.Draw(image)
    draw.line([(left, top), (left + width, top)], fill=(255, 255, 255), width=stroke)
    draw.line([(left + width, top), (left + width * 0.35, top + height)], fill=(255, 255, 255), width=stroke)
    return image


def to_data_url(image):
    """Encode a PIL image as a 'data:image/png;base64,...' string, exactly as the browser does."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def dataset_digit_on_canvas(digit_8x8, left, top, block=24):
    """Draw a load_digits 8 x 8 digit onto a black canvas, as blocks of brightness.

    Each cell value (0..16) becomes a brightness (0..255) and each cell becomes a
    block of 'block' x 'block' pixels, so the drawing is the same size and shape
    as the original digit, only bigger.
    """
    brightness = np.round(digit_8x8 / MAX_VALUE * 255).astype(np.uint8)
    big = Image.fromarray(brightness, mode="L").resize((GRID_SIZE * block, GRID_SIZE * block), Image.Resampling.NEAREST)
    canvas = Image.new("L", (CANVAS, CANVAS), 0)
    canvas.paste(big, (left, top))
    return canvas.convert("RGB")


def non_empty_part(grid):
    """Return only the rows and columns that contain ink (removes the empty border)."""
    rows = np.where(grid.sum(axis=1) > 0)[0]
    cols = np.where(grid.sum(axis=0) > 0)[0]
    return grid[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def models_are_trained():
    """True when train.py has created every model file and the metrics file."""
    model_files = [MODELS_DIR / f"{key}.joblib" for key in MODEL_INFO]
    return all(path.exists() for path in model_files) and METRICS_FILE.exists()


SKIP_REASON = "Models not trained yet. Run 'python train.py' first, then run the tests again."


# ---------- Preprocessing tests (always run) ----------

class TestPreprocessing(unittest.TestCase):

    def test_blank_canvas_is_rejected(self):
        with self.assertRaises(DrawingError):
            preprocess_drawing(blank_canvas())

    def test_output_has_dataset_format(self):
        image = draw_seven(blank_canvas(), 80, 50, 110, 170)
        features, grid = preprocess_drawing(image)
        self.assertEqual(features.shape, (1, 64))
        self.assertEqual(grid.shape, (GRID_SIZE, GRID_SIZE))
        self.assertTrue(np.all(features >= 0) and np.all(features <= MAX_VALUE))
        self.assertTrue(np.all(features == np.round(features)), "values must be whole numbers")

    def test_digit_fills_all_eight_rows(self):
        # Like load_digits, the digit must touch the top row and the bottom row of the grid.
        image = draw_seven(blank_canvas(), 80, 50, 110, 170)
        _, grid = preprocess_drawing(image)
        self.assertGreater(grid[0].sum(), 0, "top row should contain ink")
        self.assertGreater(grid[-1].sum(), 0, "bottom row should contain ink")

    def test_position_on_canvas_does_not_change_features(self):
        first, _ = preprocess_drawing(draw_seven(blank_canvas(), 40, 30, 110, 170))
        second, _ = preprocess_drawing(draw_seven(blank_canvas(), 120, 80, 110, 170))
        self.assertTrue(np.array_equal(first, second))

    def test_similar_drawing_sizes_give_similar_features(self):
        # The same digit drawn 200 px and 180 px tall should look almost identical to the models.
        # Very large size differences change the look more, because the stroke width is fixed on screen.
        base, _ = preprocess_drawing(draw_seven(blank_canvas(), 80, 40, 110, 200))
        similar, _ = preprocess_drawing(draw_seven(blank_canvas(), 80, 50, 100, 180))
        self.assertLess(np.mean(np.abs(base - similar)), 0.5)

    def test_features_are_flattened_top_row_first(self):
        _, grid = preprocess_drawing(draw_seven(blank_canvas(), 80, 50, 110, 170))
        features = grid_to_features(grid)
        self.assertTrue(np.array_equal(features[0, :GRID_SIZE], grid[0]))
        self.assertTrue(np.array_equal(features[0, -GRID_SIZE:], grid[-1]))

    def test_dataset_digits_are_recovered_exactly(self):
        # The strongest check: draw real dataset digits as canvas images at random
        # positions, run them through the pipeline, and expect the original digit back.
        digits = load_digits()
        rng = np.random.default_rng(0)
        for index in rng.choice(len(digits.target), size=40, replace=False):
            original = digits.images[index]
            left, top = rng.integers(0, CANVAS - GRID_SIZE * 24 + 1, size=2)
            image = dataset_digit_on_canvas(original, int(left), int(top))
            _, recovered = preprocess_drawing(image)
            self.assertTrue(
                np.array_equal(non_empty_part(original), non_empty_part(recovered)),
                f"digit at dataset index {index} was not recovered exactly",
            )

    def test_browser_data_url_gives_same_result_as_direct_image(self):
        image = draw_seven(blank_canvas(), 80, 50, 110, 170)
        direct, _ = preprocess_drawing(image)
        from_browser, _ = preprocess_data_url(to_data_url(image))
        self.assertTrue(np.array_equal(direct, from_browser))

    def test_bad_data_url_is_rejected(self):
        with self.assertRaises(DrawingError):
            preprocess_data_url("not a data url")
        with self.assertRaises(DrawingError):
            preprocess_data_url("data:image/png;base64,@@@not-base64@@@")


# ---------- Friendly messages before train.py has been run (always run) ----------

class TestBeforeTraining(unittest.TestCase):

    def test_predict_reports_missing_models_clearly(self):
        import predict
        predict.load_models.cache_clear()
        with tempfile.TemporaryDirectory() as empty_dir, \
                mock.patch.object(predict, "MODELS_DIR", Path(empty_dir)):
            with self.assertRaises(predict.ModelsNotTrainedError):
                predict.load_models()
        predict.load_models.cache_clear()

    def test_web_app_explains_what_to_do_before_training(self):
        import app as web
        with tempfile.TemporaryDirectory() as empty_dir, \
                mock.patch.object(web, "METRICS_FILE", Path(empty_dir) / "metrics.json"), \
                mock.patch("predict.MODELS_DIR", Path(empty_dir)):
            import predict
            predict.load_models.cache_clear()
            client = web.app.test_client()

            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"python train.py", page.data)

            image = draw_seven(blank_canvas(), 80, 50, 110, 170)
            response = client.post("/predict", json={"image": to_data_url(image)})
            self.assertEqual(response.status_code, 503)
            self.assertIn("train.py", response.get_json()["error"])
            response.close()
            predict.load_models.cache_clear()


# ---------- Model tests (need train.py to have been run) ----------

@unittest.skipUnless(models_are_trained(), SKIP_REASON)
class TestModels(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from predict import load_models
        from train import load_split
        cls.models = load_models()
        # load_split returns: digits, X_train, X_test, y_train, y_test, idx_test
        _, _, cls.X_test, _, cls.y_test, _ = load_split()

    def test_every_model_gives_probabilities_that_add_to_one(self):
        for key, model in self.models.items():
            sums = model.predict_proba(self.X_test[:20]).sum(axis=1)
            self.assertTrue(np.allclose(sums, 1.0), f"{key} probabilities do not sum to 1")

    def test_drawn_digits_give_nearly_the_same_accuracy_as_dataset_digits(self):
        # Render every test digit as a canvas drawing, pass it through the pipeline,
        # and compare each model's accuracy with its accuracy on the raw dataset rows.
        rng = np.random.default_rng(1)
        drawn_features = []
        for row in self.X_test:
            left, top = rng.integers(0, CANVAS - GRID_SIZE * 24 + 1, size=2)
            image = dataset_digit_on_canvas(row.reshape(GRID_SIZE, GRID_SIZE), int(left), int(top))
            features, _ = preprocess_drawing(image)
            drawn_features.append(features[0])
        drawn_features = np.array(drawn_features)

        for key, model in self.models.items():
            direct_accuracy = np.mean(model.predict(self.X_test) == self.y_test)
            drawn_accuracy = np.mean(model.predict(drawn_features) == self.y_test)
            self.assertLessEqual(
                abs(direct_accuracy - drawn_accuracy), 0.05,
                f"{key}: drawn-digit accuracy {drawn_accuracy:.3f} differs too much from {direct_accuracy:.3f}",
            )

    def test_predict_all_returns_one_entry_per_model(self):
        from predict import predict_all
        features, _ = preprocess_drawing(draw_seven(blank_canvas(), 80, 50, 110, 170))
        predictions = predict_all(features)
        self.assertEqual(len(predictions), len(MODEL_INFO))
        for item in predictions:
            self.assertIn(item["predicted_digit"], range(10))
            self.assertEqual(len(item["top_probabilities"]), 3)
            self.assertTrue(item["probability_note"])


@unittest.skipUnless(models_are_trained(), SKIP_REASON)
class TestWebApp(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from app import app
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_draw_page_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Draw a digit", response.data)

    def test_results_page_loads(self):
        response = self.client.get("/results")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Model results", response.data)

    def test_predict_returns_three_models_and_the_grid(self):
        image = draw_seven(blank_canvas(), 80, 50, 110, 170)
        response = self.client.post("/predict", json={"image": to_data_url(image)})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(len(data["predictions"]), 3)
        self.assertEqual(len(data["grid"]), GRID_SIZE)
        self.assertEqual(len(data["grid"][0]), GRID_SIZE)

    def test_blank_drawing_gets_a_friendly_error(self):
        response = self.client.post("/predict", json={"image": to_data_url(blank_canvas())})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Draw a digit", response.get_json()["error"])

    def test_missing_or_broken_drawing_gets_400(self):
        self.assertEqual(self.client.post("/predict", json={}).status_code, 400)
        self.assertEqual(self.client.post("/predict", json={"image": "data:image/png;base64,@@@"}).status_code, 400)

    def test_result_images_are_served(self):
        response = self.client.get("/results-files/accuracy_comparison.png")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "image/png")
        response.close()

    def test_result_route_cannot_read_other_files(self):
        response = self.client.get("/results-files/..%2Fapp.py")
        self.assertIn(response.status_code, (403, 404))


if __name__ == "__main__":
    unittest.main()
