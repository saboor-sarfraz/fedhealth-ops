"use strict";

const elements = {
  startButton: document.querySelector("#start-button"),
  strategy: document.querySelector("#strategy"),
  strategyNote: document.querySelector("#strategy-note"),
  error: document.querySelector("#error-message"),
  runStatus: document.querySelector("#run-status"),
  runDetail: document.querySelector("#run-detail"),
  roundProgress: document.querySelector("#round-progress"),
  activeStrategy: document.querySelector("#active-strategy"),
  modelStatus: document.querySelector("#model-status"),
  modelDetail: document.querySelector("#model-detail"),
  eventLog: document.querySelector("#event-log"),
  logCount: document.querySelector("#log-count"),
};

const statusLabels = {
  idle: "Ready",
  connecting: "Connecting",
  running: "Training",
  update_sent: "Update sent",
  aggregated: "Aggregated",
  completed: "Complete",
  failed: "Failed",
  waiting: "Waiting",
};

function formatNumber(value, digits = 4) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}

function renderHospital(id, hospital) {
  const card = document.querySelector(`[data-hospital="${id}"]`);
  const status = card.querySelector("[data-status]");
  const outlier = hospital.suspectedOutlier;
  const label = outlier === true ? "Review" : outlier === false ? "Clear" : "—";

  status.textContent = statusLabels[hospital.status] || "Ready";
  status.dataset.state = outlier === true ? "outlier" : hospital.status;
  card.querySelector("[data-samples]").textContent =
    typeof hospital.trainSamples === "number"
      ? hospital.trainSamples.toLocaleString()
      : "—";
  card.querySelector("[data-loss]").textContent = formatNumber(
    hospital.validationLoss,
    6,
  );
  card.querySelector("[data-norm]").textContent = formatNumber(
    hospital.updateL2Norm,
    3,
  );
  card.querySelector("[data-outlier]").textContent = label;
}

function renderLog(logs) {
  elements.eventLog.replaceChildren();
  if (!logs.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "Start a simulation to stream client and coordinator events.";
    elements.eventLog.append(empty);
    elements.logCount.textContent = "No events yet";
    return;
  }

  for (const entry of logs) {
    const row = document.createElement("div");
    row.className = "log-line";
    const time = document.createElement("span");
    time.className = "log-time";
    time.textContent = new Date(entry.at).toLocaleTimeString();
    const text = document.createElement("span");
    text.textContent = entry.text;
    row.append(time, text);
    elements.eventLog.append(row);
  }
  elements.eventLog.scrollTop = elements.eventLog.scrollHeight;
  elements.logCount.textContent = `${logs.length} event${logs.length === 1 ? "" : "s"}`;
}

function render(state) {
  const labels = {
    idle: "Ready",
    running: "In progress",
    completed: "Completed",
    failed: "Failed",
  };
  elements.runStatus.textContent = labels[state.status] || state.status;
  elements.runDetail.textContent =
    state.status === "running"
      ? "Local clients are training"
      : state.status === "completed"
        ? `Finished at ${new Date(state.completedAt).toLocaleTimeString()}`
        : state.status === "failed"
          ? state.error || "Training failed"
          : "Waiting to start";
  elements.roundProgress.innerHTML = `${state.round} <small>/ ${state.totalRounds}</small>`;
  elements.activeStrategy.textContent = state.strategy;
  elements.modelStatus.textContent =
    state.status === "completed" ? "Generated locally" : "Not generated";
  elements.modelDetail.textContent = state.checkpoint || "No model promoted or deployed";
  elements.strategy.value = state.strategy;
  elements.startButton.disabled = state.status === "running";
  elements.strategy.disabled = state.status === "running";
  elements.error.hidden = !state.error;
  elements.error.textContent = state.error || "";

  for (const id of ["A", "B", "C"]) {
    renderHospital(id, state.hospitals[id]);
  }
  renderLog(state.logs);
}

function updateStrategyNote() {
  elements.activeStrategy.textContent = elements.strategy.value;
  elements.strategyNote.textContent =
    elements.strategy.value === "Krum"
      ? "With three simulated clients, Krum is configured with zero tolerated malicious clients."
      : "Each simulated client trains on its own local partition; only model updates are aggregated.";
}

elements.strategy.addEventListener("change", updateStrategyNote);
elements.startButton.addEventListener("click", async () => {
  elements.error.hidden = true;
  elements.startButton.disabled = true;

  try {
    const response = await fetch("/api/simulation/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy: elements.strategy.value }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Could not start the simulation");
    }
    render(result);
  } catch (error) {
    elements.error.hidden = false;
    elements.error.textContent = error.message;
    elements.startButton.disabled = false;
  }
});

fetch("/api/status")
  .then((response) => {
    if (!response.ok) {
      throw new Error("Could not load simulation status");
    }
    return response.json();
  })
  .then(render)
  .catch((error) => {
    elements.error.hidden = false;
    elements.error.textContent = error.message;
  });

const events = new EventSource("/api/events");
events.onmessage = (event) => {
  render(JSON.parse(event.data));
};
events.onerror = () => {
  elements.runDetail.textContent = "Reconnecting to the local dashboard…";
};

updateStrategyNote();
