/* ==========================================================
   app.js
   Runs in the browser. It handles three things:
   1. Drawing on the canvas with a mouse or a finger.
   2. Sending the drawing to the Flask server when you press Predict.
   3. Showing the 8 x 8 "what the model sees" grid and the predictions.
   ========================================================== */

// The canvas is 280 x 280 pixels. Strokes are white on black, which matches
// the training data (ink is high, background is 0).
const STROKE_WIDTH = 24;

const canvas = document.getElementById("drawCanvas");
const context = canvas.getContext("2d");
const clearButton = document.getElementById("clearButton");
const predictButton = document.getElementById("predictButton");
const previewGrid = document.getElementById("previewGrid");
const predictionCards = document.getElementById("predictionCards");
const statusMessage = document.getElementById("statusMessage");

let isDrawing = false;
let lastPoint = null;

/* ---------- Canvas setup ---------- */

// Fill the canvas with black. A canvas starts out transparent, and the server
// needs a solid black background to match the training data.
function clearCanvas() {
  context.fillStyle = "#000000";
  context.fillRect(0, 0, canvas.width, canvas.height);
}

function setupBrush() {
  context.strokeStyle = "#ffffff";
  context.lineWidth = STROKE_WIDTH;
  context.lineCap = "round";
  context.lineJoin = "round";
}

// Convert a mouse or touch position on the screen into a position on the canvas.
// The canvas can be shown smaller than 280 px (on phones), so we scale the position.
function getCanvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

/* ---------- Drawing with the pointer (mouse, pen or finger) ---------- */

canvas.addEventListener("pointerdown", (event) => {
  isDrawing = true;
  lastPoint = getCanvasPoint(event);
  // Draw a single dot in case the user just taps.
  context.beginPath();
  context.arc(lastPoint.x, lastPoint.y, STROKE_WIDTH / 2, 0, Math.PI * 2);
  context.fillStyle = "#ffffff";
  context.fill();
  canvas.setPointerCapture(event.pointerId);
});

canvas.addEventListener("pointermove", (event) => {
  if (!isDrawing) return;
  const point = getCanvasPoint(event);
  context.beginPath();
  context.moveTo(lastPoint.x, lastPoint.y);
  context.lineTo(point.x, point.y);
  context.stroke();
  lastPoint = point;
});

function stopDrawing() {
  isDrawing = false;
  lastPoint = null;
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

/* ---------- Small helpers ---------- */

function showStatus(text, kind = "") {
  statusMessage.textContent = text;
  statusMessage.className = `status ${kind}`;
}

// Create an element with a class and text. Using textContent (not innerHTML)
// means the text is never read as HTML, which keeps the page safe.
function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

/* ---------- The 8 x 8 preview ---------- */

// Each cell is shaded from black (0) to white (16) and shows its number.
function renderPreview(grid) {
  previewGrid.replaceChildren();
  grid.forEach((row) => {
    row.forEach((value) => {
      const shade = Math.round((value / 16) * 255);
      const cell = makeElement("div", "cell", String(value));
      cell.style.backgroundColor = `rgb(${shade}, ${shade}, ${shade})`;
      cell.style.color = shade > 128 ? "#111827" : "#e5e7eb";
      cell.title = `value ${value} (0 = blank, 16 = fully inked)`;
      previewGrid.appendChild(cell);
    });
  });
}

/* ---------- Prediction cards ---------- */

function renderPredictions(predictions) {
  predictionCards.replaceChildren();

  predictions.forEach((prediction) => {
    const card = makeElement("div", "prediction-card");

    // Big predicted digit on the left.
    const digitBox = makeElement("div", "predicted-digit", String(prediction.predicted_digit));
    digitBox.appendChild(makeElement("small", "", "predicted digit"));
    card.appendChild(digitBox);

    // Details on the right.
    const details = makeElement("div");
    details.appendChild(makeElement("h4", "", prediction.name));

    if (prediction.test_accuracy !== null && prediction.test_accuracy !== undefined) {
      details.appendChild(makeElement("p", "prob-note", `Test accuracy: ${percent(prediction.test_accuracy)}`));
    }

    details.appendChild(makeElement("p", "prob-note", "Top predicted probabilities (model scores):"));

    const list = makeElement("ul", "prob-list");
    prediction.top_probabilities.forEach((item) => {
      const row = makeElement("li", "", `${item.digit}: ${percent(item.probability)}`);
      // A small bar that is as long as the probability, so the numbers are easy to scan.
      const bar = makeElement("span", "prob-bar");
      bar.style.width = `${Math.round(item.probability * 120)}px`;
      row.appendChild(bar);
      list.appendChild(row);
    });
    details.appendChild(list);

    // The honest label: explain how this model produced its numbers.
    details.appendChild(makeElement("p", "prob-note", prediction.probability_note));

    card.appendChild(details);
    predictionCards.appendChild(card);
  });
}

/* ---------- Predict button ---------- */

async function predictDrawing() {
  predictButton.disabled = true;
  showStatus("Predicting...");

  // toDataURL turns the canvas into text: "data:image/png;base64,....."
  const imageData = canvas.toDataURL("image/png");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: imageData }),
    });

    // Read the answer safely. If the server returned something that is not JSON
    // (for example an HTML error page), show a friendly message instead of crashing.
    let data;
    try {
      data = await response.json();
    } catch (parseError) {
      data = { error: "The server sent an unexpected answer." };
    }

    if (!response.ok) {
      showStatus(data.error || "Something went wrong. Please try again.", "error");
      return;
    }

    renderPreview(data.grid);
    renderPredictions(data.predictions);
    showStatus("Done. Compare the models below.", "ok");
  } catch (networkError) {
    showStatus("Could not reach the server. Is 'python app.py' still running?", "error");
  } finally {
    predictButton.disabled = false;
  }
}

/* ---------- Clear button ---------- */

function clearEverything() {
  clearCanvas();
  setupBrush();
  previewGrid.replaceChildren();
  predictionCards.replaceChildren();
  predictionCards.appendChild(makeElement("p", "muted", "Draw a digit, then press Predict."));
  showStatus("");
}

clearButton.addEventListener("click", clearEverything);
predictButton.addEventListener("click", predictDrawing);

// Start with a black canvas and a white brush.
clearEverything();
