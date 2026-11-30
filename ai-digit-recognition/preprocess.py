"""
preprocess.py
=============
Turns a drawing from the web canvas into the exact format the models were
trained on: an 8 x 8 grid of whole numbers from 0 to 16 (64 numbers in total).

WHY THIS FILE MATTERS
---------------------
The models only know what the training digits look like. If a drawing is
prepared differently (wrong size, wrong background, wrong number range, or
pixels in a different order), the models see something unfamiliar and predict
badly. Each step below copies a property of the training data:

  property of load_digits                          step in this file
  -----------------------------------------------  -------------------------------
  ink is high, background is 0                     white strokes on black (JS)
  every digit fills the full 8-cell height         crop, then resize to 8 cells tall
  digits are centred, widths between 2 and 8 cells  centre horizontally, clamp width
  each cell is a count of ink, from 0 to 16         average the pixels, scale to 0..16
  values are whole numbers                          round to integers
  64 numbers, read row by row                       flatten top row first

THE PIPELINE
------------
1. decode_data_url      base64 text from the browser -> image
2. to_grayscale         any colour or transparency -> one brightness per pixel (0 = black, 255 = white)
3. crop_to_ink          cut away the empty black border around the digit
4. resize_to_8_tall     shrink the digit to exactly 8 cells tall, keeping its shape
5. center_in_8x8        place it in the middle of an 8 x 8 grid
6. to_dataset_scale     map brightness 0..255 onto whole numbers 0..16
7. grid_to_features     flatten the 8 x 8 grid into one row of 64 numbers
"""

import base64
import binascii
import io

import numpy as np
from PIL import Image

GRID_SIZE = 8                      # load_digits images are 8 x 8
MAX_VALUE = 16                     # each cell holds a whole number from 0 to 16
INK_THRESHOLD = 10                 # brightness above this counts as ink (0 = pure black)
MIN_DIGIT_HEIGHT_FRACTION = 0.10   # the digit must be at least 10% of the canvas height
MIN_WIDTH_CELLS = 2                # narrowest digit in load_digits is 2 cells wide
MAX_WIDTH_CELLS = 8                # widest digit in load_digits is 8 cells wide


class DrawingError(ValueError):
    """Raised when a drawing cannot be turned into a digit (blank, too small, unreadable)."""


def decode_data_url(data_url):
    """Step 1: turn the 'data:image/png;base64,...' text from the browser into an image."""
    if "," not in data_url:
        raise DrawingError("The drawing data is not in the expected format.")

    # The part before the comma is a label such as 'data:image/png;base64'.
    # The part after the comma is the picture itself, encoded as text.
    _, encoded = data_url.split(",", 1)
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
        image = Image.open(io.BytesIO(image_bytes))
        image.load()  # read the pixels now, so any problem shows up here
    except (binascii.Error, ValueError, OSError) as error:
        raise DrawingError("Could not read the drawing image.") from error
    return image


def to_grayscale(image):
    """Step 2: give every pixel one brightness value from 0 (black) to 255 (white).

    If a pixel is transparent, it is treated as black, which matches the
    black canvas background. We do this by placing the image on a black layer.
    """
    rgba = image.convert("RGBA")
    black_background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
    black_background.alpha_composite(rgba)   # transparent pixels show the black
    return black_background.convert("L")     # "L" = one brightness number per pixel


def crop_to_ink(gray):
    """Step 3: cut the image down to the smallest rectangle that contains the digit.

    Cropping makes the digit's size and position on the canvas irrelevant.
    Raises DrawingError if the canvas is empty or the mark is too small.
    """
    # Pixels brighter than INK_THRESHOLD become white (255) and everything else black (0).
    ink_only = gray.point(lambda pixel: 255 if pixel > INK_THRESHOLD else 0)

    # getbbox() returns (left, top, right, bottom) around the white pixels, or None if there are none.
    box = ink_only.getbbox()
    if box is None:
        raise DrawingError("The canvas is empty. Draw a digit first.")

    digit_height = box[3] - box[1]
    if digit_height < MIN_DIGIT_HEIGHT_FRACTION * gray.height:
        raise DrawingError("That mark is too small. Draw a bigger digit.")

    return gray.crop(box)


def resize_to_8_tall(cropped):
    """Step 4: shrink the digit so it is exactly 8 cells tall, keeping its proportions.

    Image.Resampling.BOX is an 'area average' filter. Each new cell becomes the
    average brightness of the block of original pixels it covers. The dataset
    works the same way: each cell counts the ink in one block.
    """
    # PIL sizes are (width, height). The new width keeps the digit's shape.
    new_width = round(cropped.width * GRID_SIZE / cropped.height)

    # Keep the width in the range seen in the training data (2 to 8 cells).
    new_width = max(MIN_WIDTH_CELLS, min(MAX_WIDTH_CELLS, new_width))
    return cropped.resize((new_width, GRID_SIZE), Image.Resampling.BOX)


def center_in_8x8(small):
    """Step 5: place the resized digit in the middle of an 8 x 8 grid of black cells.

    Placement matters a lot: the models are sensitive to a shift of even one cell.
    We measured where load_digits puts each digit (using only the image geometry,
    never the labels). A digit with an EVEN width is centred exactly. A digit with an
    ODD width sits one cell further right than a plain centre would put it, so the
    empty space on the left is rounded UP:  left = ceil((8 - width) / 2).

    Returns a NumPy array of shape (8, 8) with brightness values from 0 to 255.
    """
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)
    width = small.width
    left = (GRID_SIZE - width + 1) // 2   # same as math.ceil((8 - width) / 2)
    grid[:, left:left + width] = np.asarray(small, dtype=float)
    return grid


def to_dataset_scale(brightness_grid):
    """Step 6: convert brightness (0..255) into whole numbers from 0 to 16.

    255 (fully white) becomes 16, and 0 (black) becomes 0. The dataset stores
    whole numbers, so we round too.
    """
    scaled = brightness_grid / 255 * MAX_VALUE
    return np.clip(np.round(scaled), 0, MAX_VALUE)


def grid_to_features(grid):
    """Step 7: flatten the 8 x 8 grid into one row of 64 numbers, top row first.

    This is the same order as load_digits.data (row by row, top to bottom).
    reshape(1, -1) makes shape (1, 64), which is what scikit-learn models expect
    for a single digit.
    """
    return grid.reshape(1, -1)


def preprocess_drawing(image):
    """Run steps 2 to 7 on an image that has already been decoded.

    Returns (features, grid):
      features  shape (1, 64): the input for model.predict() and model.predict_proba()
      grid      shape (8, 8):  the same numbers, used for the 'What the model sees' preview
    """
    gray = to_grayscale(image)
    cropped = crop_to_ink(gray)
    small = resize_to_8_tall(cropped)
    grid = to_dataset_scale(center_in_8x8(small))
    return grid_to_features(grid), grid


def preprocess_data_url(data_url):
    """Run the whole pipeline, starting from the browser's base64 text (steps 1 to 7)."""
    image = decode_data_url(data_url)
    return preprocess_drawing(image)
