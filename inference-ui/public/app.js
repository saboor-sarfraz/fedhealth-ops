"use strict";

const EXPECTED_SAMPLES = 200;
const form = document.querySelector("#prediction-form");
const sampleInput = document.querySelector("#samples");
const sampleCount = document.querySelector("#sample-count");
const formError = document.querySelector("#form-error");
const predictButton = document.querySelector("#predict-button");
const predictLabel = document.querySelector("#predict-label");
const smokeTestButton = document.querySelector("#smoke-test-button");
const apiStatus = document.querySelector("#api-status");
const apiStatusText = document.querySelector("#api-status-text");
const resultBadge = document.querySelector("#result-badge");
const resultEmpty = document.querySelector("#result-empty");
const resultContent = document.querySelector("#result-content");
const predictionValue = document.querySelector("#prediction-value");
const reconstructionError = document.querySelector("#reconstruction-error");
const thresholdValue = document.querySelector("#threshold");

function parseSamples(text) {
  const tokens = text.trim().split(/[\s,]+/).filter(Boolean);
  return tokens.map((token) => Number(token));
}

function updateSampleCount() {
  const count = sampleInput.value.trim()
    ? parseSamples(sampleInput.value).length
    : 0;
  sampleCount.textContent = `${count} / ${EXPECTED_SAMPLES}`;
  sampleCount.dataset.valid = count === EXPECTED_SAMPLES ? "true" : "false";
}

function setApiStatus(state, text) {
  apiStatus.dataset.state = state;
  apiStatusText.textContent = text;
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
    formError.hidden = false;
    formError.textContent = error.message;
  }
}

smokeTestButton.addEventListener("click", () => {
  sampleInput.value = Array(EXPECTED_SAMPLES).fill("0").join("\n");
  formError.hidden = true;
  updateSampleCount();
});

sampleInput.addEventListener("input", updateSampleCount);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  formError.hidden = true;
  resultBadge.hidden = true;

  const samples = parseSamples(sampleInput.value);
  if (samples.length !== EXPECTED_SAMPLES) {
    formError.textContent = `Enter exactly ${EXPECTED_SAMPLES} values; found ${samples.length}.`;
    formError.hidden = false;
    return;
  }
  if (samples.some((sample) => !Number.isFinite(sample))) {
    formError.textContent = "Every sample must be a finite number.";
    formError.hidden = false;
    return;
  }

  predictButton.disabled = true;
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

    const anomalous = payload.prediction === "anomalous";
    predictionValue.textContent = anomalous ? "Anomalous" : "Normal";
    predictionValue.dataset.result = anomalous ? "anomalous" : "normal";
    resultBadge.textContent = anomalous ? "Above threshold" : "Within threshold";
    resultBadge.dataset.result = anomalous ? "anomalous" : "normal";
    resultBadge.hidden = false;
    reconstructionError.textContent = Number(payload.reconstruction_error).toFixed(8);
    thresholdValue.textContent = Number(payload.threshold).toFixed(8);
    resultEmpty.hidden = true;
    resultContent.hidden = false;
  } catch (error) {
    formError.textContent = error.message;
    formError.hidden = false;
  } finally {
    predictButton.disabled = false;
    predictLabel.textContent = "Run inference";
  }
});

updateSampleCount();
checkApiHealth();
