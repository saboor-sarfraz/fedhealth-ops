"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");

const { appendLog, createInitialState } = require("../lib/simulation-state");

test("records a hospital's completed local training update", () => {
  const state = createInitialState();

  appendLog(
    state,
    "[Hospital A] Trained on 11,421 samples; local validation loss 0.000123",
  );

  assert.equal(state.hospitals.A.status, "update_sent");
  assert.equal(state.hospitals.A.trainSamples, 11421);
  assert.equal(state.hospitals.A.validationLoss, 0.000123);
});

test("supports a reduced round count for the fast dashboard demo", () => {
  const state = createInitialState("FedAvg", 2);

  assert.equal(state.totalRounds, 2);
});

test("tracks aggregated round and client diagnostics", () => {
  const state = createInitialState();

  appendLog(
    state,
    "[Round 2/5] Received updates from 3/3 hospitals: A, B, C",
  );
  appendLog(
    state,
    "  Hospital B: train_samples=10, local_val_loss=0.100000, update_l2_norm=1.100000, deviation_score=-0.674, suspected_outlier=False",
  );

  assert.equal(state.round, 2);
  assert.equal(state.totalRounds, 5);
  assert.equal(state.hospitals.A.status, "aggregated");
  assert.equal(state.hospitals.B.updateL2Norm, 1.1);
  assert.equal(state.hospitals.B.deviationScore, -0.674);
  assert.equal(state.hospitals.B.suspectedOutlier, false);
});

test("ignores log entries for unknown hospital IDs", () => {
  const state = createInitialState();

  appendLog(
    state,
    "[Round 1/5] Received updates from 1/3 hospitals: Z",
  );

  assert.equal(state.round, 1);
  assert.equal(state.hospitals.A.status, "waiting");
  assert.equal(state.hospitals.B.status, "waiting");
  assert.equal(state.hospitals.C.status, "waiting");
});
