"use strict";

const HOSPITAL_IDS = ["A", "B", "C"];

const elements = {
  startButton: document.querySelector("#start-button"),
  startLabel: document.querySelector("#start-label"),
  strategy: document.querySelector("#strategy"),
  strategyNote: document.querySelector("#strategy-note"),
  error: document.querySelector("#error-message"),
  runStatus: document.querySelector("#run-status"),
  runDetail: document.querySelector("#run-detail"),
  statusDot: document.querySelector("#status-dot"),
  roundProgress: document.querySelector("#round-progress"),
  roundTrack: document.querySelector("#round-track"),
  elapsed: document.querySelector("#elapsed"),
  activeStrategy: document.querySelector("#active-strategy"),
  modelStatus: document.querySelector("#model-status"),
  modelDetail: document.querySelector("#model-detail"),
  topology: document.querySelector(".topology"),
  topologyPhase: document.querySelector("#topology-phase"),
  coordinatorCaption: document.querySelector("#coordinator-caption"),
  eventLog: document.querySelector("#event-log"),
  logCount: document.querySelector("#log-count"),
};

const strategyLabels = {
  FedAvg: "FedAvg",
  FedProx: "FedProx",
  FedAdam: "FedAdam",
  TrimmedMean: "Coordinate-wise median",
  Krum: "Krum",
};

const strategyNotes = {
  FedAvg: "Averages client updates weighted by sample count. The standard baseline.",
  FedProx: "Adds a proximal term that keeps each local model close to the global one, which helps when hospital data differ.",
  FedAdam: "Applies an Adam optimizer on the server to the averaged update for faster, adaptive convergence.",
  TrimmedMean: "Takes the per-weight median across clients, so a single extreme update cannot drag the global model.",
  Krum: "Keeps only the update closest to its peers. With three simulated clients, Krum tolerates zero malicious clients.",
};

const hospitalStatusLabels = {
  idle: "Ready",
  connecting: "Connecting",
  running: "Training",
  update_sent: "Update sent",
  aggregated: "Aggregated",
  completed: "Complete",
  failed: "Failed",
  waiting: "Waiting",
};

const runLabels = {
  idle: "Ready",
  running: "Training",
  completed: "Completed",
  failed: "Failed",
};

let currentState = null;
let elapsedTimer = null;
let hasRendered = false;

function formatNumber(value, digits = 4) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}

function formatDuration(milliseconds) {
  const seconds = Math.max(0, Math.round(milliseconds / 1000));
  const minutes = Math.floor(seconds / 60);
  return `${String(minutes).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

function selectedStrategy() {
  return elements.strategy.querySelector("input[name='strategy']:checked").value;
}

function setSelectedStrategy(value) {
  const input = elements.strategy.querySelector(`input[value="${value}"]`);
  if (input) {
    input.checked = true;
  }
}

function hospitalHistory(state, id) {
  if (!Array.isArray(state.contributions)) {
    return [];
  }
  return state.contributions
    .map((round) => round.clients?.find((client) => client.hospital_id === id))
    .filter((client) => client && Number.isFinite(client.validation_loss))
    .map((client) => client.validation_loss);
}

function renderTrend(card, history) {
  const trend = card.querySelector("[data-trend]");
  if (history.length < 2) {
    trend.hidden = true;
    return;
  }

  const min = Math.min(...history);
  const max = Math.max(...history);
  const span = max - min || 1;
  const points = history.map((value, index) => {
    const x = (index / (history.length - 1)) * 120;
    const y = 4 + (1 - (value - min) / span) * 24;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const first = history[0];
  const last = history[history.length - 1];
  const change = ((last - first) / first) * 100;

  trend.querySelector("[data-trend-line]").setAttribute("points", points.join(" "));
  trend.querySelector("[data-trend-label]").textContent =
    `${change <= 0 ? "↓" : "↑"} ${Math.abs(change).toFixed(0)}% loss over ${history.length} rounds`;
  trend.dataset.direction = change <= 0 ? "down" : "up";
  trend.hidden = false;
}

function renderHospital(state, id, maxNorm, selectedId) {
  const hospital = state.hospitals[id];
  const card = document.querySelector(`[data-hospital="${id}"]`);
  const status = card.querySelector("[data-status]");
  const outlier = hospital.suspectedOutlier;
  const chipState = outlier === true ? "outlier" : hospital.status;

  status.textContent = outlier === true ? "Review" : hospitalStatusLabels[hospital.status] || "Ready";
  status.dataset.state = chipState;
  card.dataset.state = chipState;
  card.dataset.selected = selectedId === id ? "true" : "false";

  card.querySelector("[data-samples]").textContent =
    typeof hospital.trainSamples === "number"
      ? hospital.trainSamples.toLocaleString()
      : "—";
  card.querySelector("[data-loss]").textContent = formatNumber(hospital.validationLoss, 6);
  card.querySelector("[data-norm]").textContent = formatNumber(hospital.updateL2Norm, 3);
  card
    .querySelector("[data-norm-bar]")
    .style.setProperty(
      "--fill",
      Number.isFinite(hospital.updateL2Norm) && maxNorm > 0
        ? String(hospital.updateL2Norm / maxNorm)
        : "0",
    );

  const review = card.querySelector("[data-outlier]");
  review.textContent = outlier === true ? "Flagged for review" : outlier === false ? "Clear" : "—";
  review.dataset.state = outlier === true ? "flagged" : outlier === false ? "clear" : "none";
  renderTrend(card, hospitalHistory(state, id));

  const node = elements.topology.querySelector(`[data-node="${id}"]`);
  node.dataset.state = chipState;
  node.querySelector("[data-node-caption]").textContent =
    selectedId === id ? "Selected by Krum" : status.textContent;
  elements.topology.querySelector(`[data-link="${id}"]`).dataset.state = chipState;
}

function renderRoundTrack(round, totalRounds, running) {
  if (elements.roundTrack.childElementCount !== totalRounds) {
    elements.roundTrack.replaceChildren(
      ...Array.from({ length: totalRounds }, () => document.createElement("span")),
    );
  }
  Array.from(elements.roundTrack.children).forEach((segment, index) => {
    segment.dataset.state =
      index < round ? "done" : index === round && running ? "active" : "pending";
  });
}

function classifyLogLine(text) {
  const source = /^\[(Coordinator|Hospital [ABC])\]\s*/.exec(text);
  let tone = "default";
  if (/error|traceback|failed|exception/i.test(text)) {
    tone = "error";
  } else if (/^(INFO|DEBUG)\s*:/.test(text)) {
    tone = "muted";
  } else if (/^WARNING\s*:|deprecat/i.test(text)) {
    tone = "warning";
  }
  return {
    source: source ? source[1] : null,
    message: source ? text.slice(source[0].length) : text,
    tone,
  };
}

function renderLog(logs) {
  const log = elements.eventLog;
  const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 48;
  log.replaceChildren();

  if (!logs.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "Start a simulation to stream client and coordinator events.";
    log.append(empty);
    elements.logCount.textContent = "No events yet";
    return;
  }

  for (const entry of logs) {
    const line = classifyLogLine(entry.text);
    const row = document.createElement("div");
    row.className = "log-line";
    row.dataset.tone = line.tone;
    const time = document.createElement("span");
    time.className = "log-time";
    time.textContent = new Date(entry.at).toLocaleTimeString([], { hour12: false });
    row.append(time);
    const text = document.createElement("span");
    text.className = "log-text";
    if (line.source) {
      const tag = document.createElement("span");
      tag.className = "log-tag";
      tag.dataset.source = line.source.startsWith("Hospital") ? "hospital" : "coordinator";
      tag.textContent = line.source;
      text.append(tag, " ");
    }
    text.append(line.message);
    row.append(text);
    log.append(row);
  }

  if (nearBottom) {
    log.scrollTop = log.scrollHeight;
  }
  elements.logCount.textContent = `${logs.length} event${logs.length === 1 ? "" : "s"}`;
}

function updateElapsed() {
  const state = currentState;
  if (!state || !state.startedAt) {
    elements.elapsed.textContent = "—";
    return;
  }
  const end = state.completedAt ? Date.parse(state.completedAt) : Date.now();
  elements.elapsed.textContent = formatDuration(end - Date.parse(state.startedAt));
}

function render(state) {
  currentState = state;
  const running = state.status === "running";

  elements.runStatus.textContent = runLabels[state.status] || state.status;
  elements.statusDot.dataset.state = state.status;
  elements.runDetail.textContent = running
    ? "Local clients are training"
    : state.status === "completed"
      ? `Finished at ${new Date(state.completedAt).toLocaleTimeString()}`
      : state.status === "failed"
        ? state.error || "Training failed"
        : "Waiting to start";
  elements.roundProgress.innerHTML = `${state.round} <small>/ ${state.totalRounds}</small>`;
  renderRoundTrack(state.round, state.totalRounds, running);

  elements.activeStrategy.textContent = strategyLabels[state.strategy] || state.strategy;
  elements.modelStatus.textContent =
    state.status === "completed" ? "Generated locally" : "Not generated";
  elements.modelDetail.textContent = state.checkpoint || "No model promoted or deployed";
  elements.modelDetail.title = state.checkpoint || "";
  elements.modelDetail.classList.toggle("mono", Boolean(state.checkpoint));

  // Follow the server only while a run owns the strategy (or on first load),
  // so a status event never overrides a choice the user just made.
  if (running || !hasRendered) {
    setSelectedStrategy(state.strategy);
  }
  hasRendered = true;
  updateStrategyNote();
  elements.startButton.disabled = running;
  elements.startButton.dataset.busy = running ? "true" : "false";
  elements.startLabel.textContent = running
    ? "Training…"
    : state.status === "idle"
      ? "Start simulation"
      : "Run again";
  elements.strategy.disabled = running;
  elements.error.hidden = !state.error;
  elements.error.textContent = state.error || "";

  elements.topology.dataset.run = state.status;
  elements.topologyPhase.dataset.state = state.status;
  elements.topologyPhase.textContent = running
    ? `Round ${Math.min(state.round + 1, state.totalRounds)} of ${state.totalRounds}`
    : runLabels[state.status] || state.status;
  elements.coordinatorCaption.textContent =
    state.status === "completed"
      ? "Global model saved"
      : `Global model · round ${state.round}`;

  const norms = HOSPITAL_IDS.map((id) => state.hospitals[id].updateL2Norm).filter(Number.isFinite);
  const maxNorm = norms.length ? Math.max(...norms) : 0;
  const finalRound = Array.isArray(state.contributions)
    ? state.contributions[state.contributions.length - 1]
    : null;
  const selectedId = finalRound?.selected_hospital_id || null;
  for (const id of HOSPITAL_IDS) {
    renderHospital(state, id, maxNorm, selectedId);
  }
  renderLog(state.logs);

  updateElapsed();
  if (running && !elapsedTimer) {
    elapsedTimer = setInterval(updateElapsed, 1000);
  } else if (!running && elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function updateStrategyNote() {
  const strategy = selectedStrategy();
  // Before any run, the summary previews the choice; afterwards it reports the run's strategy.
  if (!currentState || currentState.status === "idle") {
    elements.activeStrategy.textContent = strategyLabels[strategy];
  }
  elements.strategyNote.textContent = strategyNotes[strategy];
}

elements.strategy.addEventListener("change", updateStrategyNote);
elements.startButton.addEventListener("click", async () => {
  elements.error.hidden = true;
  elements.startButton.disabled = true;

  try {
    const response = await fetch("/api/simulation/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy: selectedStrategy() }),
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
