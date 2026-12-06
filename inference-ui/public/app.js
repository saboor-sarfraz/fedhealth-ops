"use strict";

const EXPECTED_SAMPLES = 200;
const PREVIEW_WIDTH = 600;
const PREVIEW_HEIGHT = 160;
const PREVIEW_PADDING = 14;

const form = document.querySelector("#prediction-form");
const sampleInput = document.querySelector("#samples");
const sampleCount = document.querySelector("#sample-count");
const sampleMeterFill = document.querySelector("#sample-meter-fill");
const previewPlot = document.querySelector("#preview-plot");
const previewLine = document.querySelector("#preview-line");
const previewRange = document.querySelector("#preview-range");
const formError = document.querySelector("#form-error");
const predictButton = document.querySelector("#predict-button");
const predictLabel = document.querySelector("#predict-label");
const smokeTestButton = document.querySelector("#smoke-test-button");
const apiStatus = document.querySelector("#api-status");
const apiStatusText = document.querySelector("#api-status-text");
const resultPanel = document.querySelector("#result-panel");
const resultBadge = document.querySelector("#result-badge");
const resultEmpty = document.querySelector("#result-empty");
const resultContent = document.querySelector("#result-content");
const resultSummary = document.querySelector("#result-summary");
const predictionValue = document.querySelector("#prediction-value");
const reconstructionError = document.querySelector("#reconstruction-error");
const thresholdValue = document.querySelector("#threshold");
const errorRatio = document.querySelector("#error-ratio");
const gauge = document.querySelector("#gauge");
const gaugeMarker = document.querySelector("#gauge-marker");
const steps = {
  input: document.querySelector("#step-input"),
  run: document.querySelector("#step-run"),
  read: document.querySelector("#step-read"),
};

let hasResult = false;

if (/Mac|iPhone|iPad/.test(navigator.platform)) {
  document.querySelector(".shortcut").textContent = "⌘ ↵";
}

function parseSamples(text) {
  const tokens = text.trim().split(/[\s,]+/).filter(Boolean);
  return tokens.map((token) => Number(token));
}

function setSteps(input, run, read) {
  steps.input.dataset.state = input;
  steps.run.dataset.state = run;
  steps.read.dataset.state = read;
}

function renderPreview(samples) {
  const finite = samples.filter(Number.isFinite);
  if (finite.length < 2) {
    previewLine.setAttribute("points", "");
    previewPlot.dataset.empty = "true";
    previewRange.textContent = "—";
    return;
  }

  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const span = max - min;
  const usableHeight = PREVIEW_HEIGHT - PREVIEW_PADDING * 2;
  const step = PREVIEW_WIDTH / (Math.max(finite.length, EXPECTED_SAMPLES) - 1);
  const points = finite.map((value, index) => {
    const x = index * step;
    const y = span === 0
      ? PREVIEW_HEIGHT / 2
      : PREVIEW_PADDING + (1 - (value - min) / span) * usableHeight;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  previewLine.setAttribute("points", points.join(" "));
  previewPlot.dataset.empty = "false";
  previewRange.textContent = `min ${min.toFixed(3)} · max ${max.toFixed(3)}`;
}

function updateInputState() {
  const samples = sampleInput.value.trim() ? parseSamples(sampleInput.value) : [];
  const count = samples.length;
  const valid = count === EXPECTED_SAMPLES && samples.every(Number.isFinite);

  sampleCount.textContent = `${count} / ${EXPECTED_SAMPLES}`;
  sampleCount.dataset.valid = valid ? "true" : count > EXPECTED_SAMPLES ? "over" : "false";
  sampleMeterFill.style.setProperty(
    "--fill",
    String(Math.min(count / EXPECTED_SAMPLES, 1)),
  );
  sampleMeterFill.dataset.state = sampleCount.dataset.valid;
  renderPreview(samples);

  if (hasResult) {
    resultPanel.dataset.stale = "true";
  }
  if (!valid) {
    setSteps("current", "upcoming", hasResult ? "stale" : "upcoming");
  } else {
    setSteps("done", "current", hasResult ? "stale" : "upcoming");
  }
}

function setApiStatus(state, text) {
  apiStatus.dataset.state = state;
  apiStatusText.textContent = text;
}

function showError(message) {
  formError.textContent = message;
  formError.hidden = false;
}

async function checkApiHealth() {
  try {
    const response = await fetch("/api/health");
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "API health check failed");
    }
    if (payload.status !== "ok") {
      setApiStatus("unavailable", "Model is not ready");
      return;
    }
    setApiStatus("ready", "Inference API ready");
  } catch (error) {
    setApiStatus("unavailable", "API unavailable");
    showError(error.message);
  }
}

function renderResult(payload) {
  const anomalous = payload.prediction === "anomalous";
  const error = Number(payload.reconstruction_error);
  const threshold = Number(payload.threshold);
  const ratio = error / threshold;
  const scaleMax = Math.max(threshold * 2, error * 1.15);
  const thresholdPosition = threshold / scaleMax;
  const markerPosition = Math.min(error / scaleMax, 1);

  predictionValue.textContent = anomalous ? "Anomalous" : "Normal";
  resultPanel.dataset.result = anomalous ? "anomalous" : "normal";
  resultBadge.textContent = anomalous ? "Above threshold" : "Within threshold";
  resultBadge.dataset.result = anomalous ? "anomalous" : "normal";
  resultBadge.hidden = false;
  resultSummary.textContent = anomalous
    ? `Reconstruction error is ${ratio.toFixed(2)}× the threshold. The model could not reproduce this beat as well as typical normal beats.`
    : `Reconstruction error is ${ratio.toFixed(2)}× the threshold. The model reproduced this beat as well as typical normal beats.`;
  reconstructionError.textContent = error.toFixed(8);
  thresholdValue.textContent = threshold.toFixed(8);
  errorRatio.textContent = `${ratio.toFixed(2)}×`;

  gauge.style.setProperty("--threshold", String(thresholdPosition));
  gaugeMarker.style.setProperty("--position", String(markerPosition));

  resultEmpty.hidden = true;
  resultContent.hidden = false;
  resultPanel.dataset.stale = "false";
  hasResult = true;
  setSteps("done", "done", "current");
}

smokeTestButton.addEventListener("click", () => {
  sampleInput.value = Array(EXPECTED_SAMPLES).fill("0").join("\n");
  formError.hidden = true;
  updateInputState();
  sampleInput.focus();
});

sampleInput.addEventListener("input", () => {
  formError.hidden = true;
  updateInputState();
});

sampleInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  formError.hidden = true;

  const samples = parseSamples(sampleInput.value);
  if (samples.length !== EXPECTED_SAMPLES) {
    showError(`Enter exactly ${EXPECTED_SAMPLES} values; found ${samples.length}.`);
    sampleInput.focus();
    return;
  }
  if (samples.some((sample) => !Number.isFinite(sample))) {
    showError("Every sample must be a finite number.");
    sampleInput.focus();
    return;
  }

  predictButton.disabled = true;
  predictButton.dataset.busy = "true";
  predictLabel.textContent = "Running…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ samples }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || payload.detail || "Inference failed");
    }
    if (
      !["normal", "anomalous"].includes(payload.prediction) ||
      !Number.isFinite(payload.reconstruction_error) ||
      !Number.isFinite(payload.threshold)
    ) {
      throw new Error("The inference API returned an invalid prediction response.");
    }
    renderResult(payload);
  } catch (error) {
    showError(error.message);
  } finally {
    predictButton.disabled = false;
    predictButton.dataset.busy = "false";
    predictLabel.textContent = "Run inference";
  }
});

updateInputState();
checkApiHealth();
