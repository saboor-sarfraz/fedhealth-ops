"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");

const { validateApiBaseUrl, validateSamples } = require("../server");

test("accepts exactly 200 finite numeric samples", () => {
  const samples = Array(200).fill(0.25);

  assert.equal(validateSamples(samples), samples);
});

test("rejects sample arrays with the wrong length", () => {
  assert.throws(() => validateSamples(Array(199).fill(0)), /exactly 200/);
});

test("rejects nonnumeric and nonfinite samples", () => {
  const samples = Array(200).fill(0);
  samples[50] = "0.5";
  assert.throws(() => validateSamples(samples), /finite number/);

  samples[50] = Number.POSITIVE_INFINITY;
  assert.throws(() => validateSamples(samples), /finite number/);
});

test("accepts local proxy and Cloud Run API base URLs only", () => {
  assert.equal(
    validateApiBaseUrl("http://127.0.0.1:8081").hostname,
    "127.0.0.1",
  );
  assert.equal(
    validateApiBaseUrl("https://fedhealth-ops-api-abc-uc.a.run.app").protocol,
    "https:",
  );
  assert.throws(
    () => validateApiBaseUrl("https://example.com"),
    /localhost or a Cloud Run service/,
  );
});
