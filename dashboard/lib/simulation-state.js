"use strict";

const HOSPITAL_IDS = ["A", "B", "C"];

function createInitialState(strategy = "FedAvg", totalRounds = 5) {
  const hospitals = {};
  for (const id of HOSPITAL_IDS) {
    hospitals[id] = {
      status: "idle",
      trainSamples: null,
      validationLoss: null,
      updateL2Norm: null,
      deviationScore: null,
      suspectedOutlier: null,
    };
  }

  return {
    status: "idle",
    strategy,
    runId: null,
    round: 0,
    totalRounds,
    startedAt: null,
    completedAt: null,
    outputDirectory: null,
    checkpoint: null,
    error: null,
    hospitals,
    contributions: null,
    logs: [],
  };
}

function appendLog(state, rawLine) {
  const text = rawLine
    .replace(/\u001b\[[0-?]*[ -/]*[@-~]/g, "")
    .trimEnd();
  if (!text.trim()) {
    return false;
  }

  state.logs.push({ at: new Date().toISOString(), text: text.slice(0, 2000) });
  if (state.logs.length > 100) {
    state.logs.splice(0, state.logs.length - 100);
  }

  const clientStart = /Starting Hospital ([ABC]) client\./.exec(text);
  if (clientStart) {
    state.hospitals[clientStart[1]].status = "connecting";
  }

  const clientUpdate =
    /^\[Hospital ([ABC])\] Trained on ([\d,]+) samples; local validation loss ([\d.eE+-]+)/.exec(
      text,
    );
  if (clientUpdate) {
    const hospital = state.hospitals[clientUpdate[1]];
    hospital.status = "update_sent";
    hospital.trainSamples = Number(clientUpdate[2].replace(/,/g, ""));
    hospital.validationLoss = Number(clientUpdate[3]);
  }

  const roundUpdate =
    /\[Round (\d+)\/(\d+)\] Received updates from (\d+)\/\d+ hospitals: ?(.*)$/.exec(
      text,
    );
  if (roundUpdate) {
    state.round = Number(roundUpdate[1]);
    state.totalRounds = Number(roundUpdate[2]);
    const received = new Set(
      roundUpdate[4]
        .split(",")
        .map((id) => id.trim())
        .filter((id) => HOSPITAL_IDS.includes(id)),
    );
    for (const id of HOSPITAL_IDS) {
      state.hospitals[id].status = received.has(id) ? "aggregated" : "waiting";
    }
  }

  const diagnostic =
    /Hospital ([ABC]): train_samples=(\d+), local_val_loss=([\d.eE+-]+), update_l2_norm=([\d.eE+-]+), deviation_score=([\d.eE+-]+), suspected_outlier=(true|false)/i.exec(
      text,
    );
  if (diagnostic) {
    const hospital = state.hospitals[diagnostic[1]];
    hospital.trainSamples = Number(diagnostic[2]);
    hospital.validationLoss = Number(diagnostic[3]);
    hospital.updateL2Norm = Number(diagnostic[4]);
    hospital.deviationScore = Number(diagnostic[5]);
    hospital.suspectedOutlier = diagnostic[6].toLowerCase() === "true";
    hospital.status = "aggregated";
  }

  return true;
}

module.exports = { HOSPITAL_IDS, appendLog, createInitialState };
