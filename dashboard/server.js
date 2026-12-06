"use strict";

const { spawn } = require("node:child_process");
const { randomUUID } = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const readline = require("node:readline");

const {
  HOSPITAL_IDS,
  appendLog,
  createInitialState,
} = require("./lib/simulation-state");

const ROOT_DIR = path.resolve(__dirname, "..");
const PUBLIC_DIR = path.join(__dirname, "public");
const MLFLOW_LOGGER_PATH = path.join(
  ROOT_DIR,
  "scripts",
  "log_dashboard_run.py",
);
const SUPPORTED_STRATEGIES = new Set([
  "FedAvg",
  "FedProx",
  "FedAdam",
  "TrimmedMean",
  "Krum",
]);
const PORT = Number(process.env.DASHBOARD_PORT || 3000);
const SIMULATION_ROUNDS = 2;
const SIMULATION_LOCAL_EPOCHS = 1;
const VENV_PYTHON = path.join(ROOT_DIR, "venv", "python.exe");
const PYTHON =
  process.env.FEDHEALTH_PYTHON ||
  process.env.PYTHON ||
  (fs.existsSync(VENV_PYTHON) ? VENV_PYTHON : "python");
const STATIC_FILES = {
  "/": ["index.html", "text/html; charset=utf-8"],
  "/app.js": ["app.js", "text/javascript; charset=utf-8"],
  "/styles.css": ["styles.css", "text/css; charset=utf-8"],
};
const SECURITY_HEADERS = {
  "Cache-Control": "no-store",
  "Content-Security-Policy":
    "default-src 'self'; connect-src 'self'; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
};

if (!Number.isInteger(PORT) || PORT < 1024 || PORT > 65535) {
  throw new Error("DASHBOARD_PORT must be an integer between 1024 and 65535");
}

let state = createInitialState("FedAvg", SIMULATION_ROUNDS);
let activeProcess = null;
let activeMlflowProcess = null;
const eventStreams = new Set();

function sendJson(response, statusCode, body) {
  response.writeHead(statusCode, {
    ...SECURITY_HEADERS,
    "Content-Type": "application/json; charset=utf-8",
  });
  response.end(JSON.stringify(body));
}

function publishState() {
  const event = `data: ${JSON.stringify(state)}\n\n`;
  for (const response of eventStreams) {
    if (response.destroyed) {
      eventStreams.delete(response);
    } else {
      response.write(event);
    }
  }
}

function recordLog(line) {
  if (appendLog(state, line)) {
    publishState();
  }
}

function appendCoordinatorLog(line) {
  appendLog(state, `[Coordinator] ${line}`);
  publishState();
}

function logDashboardRun(run) {
  const child = spawn(
    PYTHON,
    [
      MLFLOW_LOGGER_PATH,
      "--output-directory",
      run.outputDirectory,
      "--strategy",
      run.strategy,
      "--dashboard-run-id",
      run.dashboardRunId,
      "--started-at",
      run.startedAt,
      "--completed-at",
      run.completedAt,
      "--num-rounds",
      String(SIMULATION_ROUNDS),
      "--local-epochs",
      String(SIMULATION_LOCAL_EPOCHS),
    ],
    {
      cwd: ROOT_DIR,
      env: buildChildEnvironment(run.strategy, run.outputDirectory),
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    },
  );
  activeMlflowProcess = child;

  for (const stream of [child.stdout, child.stderr]) {
    readline.createInterface({ input: stream }).on("line", (line) => {
      if (state.runId === run.dashboardRunId) {
        appendCoordinatorLog(`[MLflow] ${line}`);
      } else {
        console.log(`[Dashboard run ${run.dashboardRunId}] [MLflow] ${line}`);
      }
    });
  }

  let spawnError = null;
  child.once("error", (error) => {
    spawnError = error;
  });
  child.once("close", (code, signal) => {
    activeMlflowProcess = null;
    const message =
      code === 0
        ? `MLflow logging completed for dashboard run ${run.dashboardRunId}.`
        : spawnError
          ? `MLflow logging could not start: ${spawnError.message}`
          : `MLflow logging failed for dashboard run ${run.dashboardRunId}` +
            (signal ? ` (signal ${signal})` : ` (exit code ${code})`);
    if (state.runId === run.dashboardRunId) {
      appendCoordinatorLog(message);
    } else {
      console.error(message);
    }
  });
}

function loadContributionReport(outputDirectory) {
  const reportPath = path.join(
    outputDirectory,
    "federated_client_contributions.json",
  );
  const checkpointPath = path.join(
    outputDirectory,
    "federated_global_autoencoder.pth",
  );
  const report = JSON.parse(fs.readFileSync(reportPath, "utf8"));

  if (
    report.strategy !== state.strategy ||
    !Array.isArray(report.rounds) ||
    report.rounds.length !== state.totalRounds
  ) {
    throw new Error("The generated contribution report is incomplete or invalid");
  }
  if (!fs.existsSync(checkpointPath)) {
    throw new Error("The simulation finished without saving its global model");
  }

  state.contributions = report.rounds;
  state.round = report.rounds.length;
  state.checkpoint = path
    .relative(ROOT_DIR, checkpointPath)
    .split(path.sep)
    .join("/");

  const finalRound = report.rounds[report.rounds.length - 1];
  if (!finalRound || !Array.isArray(finalRound.clients)) {
    throw new Error("The final contribution round has no client results");
  }
  for (const client of finalRound.clients) {
    if (!HOSPITAL_IDS.includes(client.hospital_id)) {
      throw new Error("The contribution report contains an unknown hospital");
    }
    const hospital = state.hospitals[client.hospital_id];
    hospital.status = "completed";
    hospital.trainSamples = client.train_samples;
    hospital.validationLoss = client.validation_loss;
    hospital.updateL2Norm = client.update_l2_norm;
    hospital.deviationScore = client.deviation_score;
    hospital.suspectedOutlier = client.suspected_outlier;
  }
}

function buildChildEnvironment(strategy, outputDirectory) {
  const environment = { ...process.env };
  for (const key of Object.keys(environment)) {
    if (
      key.startsWith("AWS_") ||
      key.startsWith("DAGSHUB_") ||
      key === "GOOGLE_APPLICATION_CREDENTIALS"
    ) {
      delete environment[key];
    }
  }
  environment.FEDERATED_NUM_ROUNDS = String(SIMULATION_ROUNDS);
  environment.FEDERATED_LOCAL_EPOCHS = String(SIMULATION_LOCAL_EPOCHS);
  environment.AGGREGATION_STRATEGY = strategy;
  environment.FEDERATED_OUTPUT_DIR = outputDirectory;
  environment.POISONED_HOSPITAL_ID = "";
  environment.PYTHONUNBUFFERED = "1";
  return environment;
}

function startSimulation(strategy) {
  if (activeProcess || activeMlflowProcess || state.status === "running") {
    throw new Error("A federated simulation or its MLflow logging is still running");
  }

  const missingDatasets = HOSPITAL_IDS.filter(
    (id) => !fs.existsSync(path.join(ROOT_DIR, "data", `hospital_${id}.npz`)),
  );
  if (missingDatasets.length > 0) {
    throw new Error(
      `Missing local training data for hospital(s): ${missingDatasets.join(", ")}`,
    );
  }

  const runId = randomUUID();
  const outputDirectory = path.join(
    ROOT_DIR,
    "outputs",
    "dashboard-runs",
    runId,
  );
  fs.mkdirSync(outputDirectory, { recursive: true });

  state = createInitialState(strategy, SIMULATION_ROUNDS);
  state.status = "running";
  state.runId = runId;
  state.startedAt = new Date().toISOString();
  state.outputDirectory = path
    .relative(ROOT_DIR, outputDirectory)
    .split(path.sep)
    .join("/");
  appendCoordinatorLog(
    `Starting the three-hospital ${strategy} simulation: ` +
      `${SIMULATION_ROUNDS} rounds, ${SIMULATION_LOCAL_EPOCHS} local epoch per hospital per round.`,
  );

  const child = spawn(PYTHON, ["run_federated.py"], {
    cwd: ROOT_DIR,
    env: buildChildEnvironment(strategy, outputDirectory),
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
  });
  activeProcess = child;

  readline.createInterface({ input: child.stdout }).on("line", recordLog);
  readline.createInterface({ input: child.stderr }).on("line", recordLog);

  let finalized = false;
  const finalize = (error, code, signal) => {
    if (finalized) {
      return;
    }
    finalized = true;
    activeProcess = null;
    state.completedAt = new Date().toISOString();

    if (error) {
      state.status = "failed";
      state.error = error.message;
      appendCoordinatorLog(`Simulation could not start: ${error.message}`);
    } else if (code !== 0) {
      state.status = "failed";
      state.error =
        signal === null
          ? `Training exited with code ${code}`
          : `Training stopped with signal ${signal}`;
      appendCoordinatorLog(state.error);
    } else {
      try {
        loadContributionReport(outputDirectory);
        state.status = "completed";
        appendCoordinatorLog(
          `Completed ${state.round} rounds. Global model: ${state.checkpoint}`,
        );
        logDashboardRun({
          dashboardRunId: state.runId,
          strategy: state.strategy,
          outputDirectory,
          startedAt: state.startedAt,
          completedAt: state.completedAt,
        });
      } catch (reportError) {
        state.status = "failed";
        state.error = reportError.message;
        appendCoordinatorLog(`Run artifact validation failed: ${state.error}`);
      }
    }

    publishState();
  };

  child.once("error", (error) => finalize(error, null, null));
  child.once("close", (code, signal) => finalize(null, code, signal));
  publishState();
  return state;
}

function readJsonBody(request) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let tooLarge = false;

    request.on("data", (chunk) => {
      size += chunk.length;
      if (size > 4096) {
        tooLarge = true;
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => {
      if (tooLarge) {
        reject(new Error("Request body exceeds 4 KB"));
        return;
      }
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch (error) {
        reject(new Error(`Invalid JSON request body: ${error.message}`));
      }
    });
    request.on("error", reject);
  });
}

function allowedOrigin(request) {
  const origin = request.headers.origin;
  if (!origin) {
    return true;
  }
  return (
    origin === `http://127.0.0.1:${PORT}` ||
    origin === `http://localhost:${PORT}`
  );
}

function serveEvents(request, response) {
  response.writeHead(200, {
    ...SECURITY_HEADERS,
    "Content-Type": "text/event-stream; charset=utf-8",
    Connection: "keep-alive",
  });
  response.write(`data: ${JSON.stringify(state)}\n\n`);
  eventStreams.add(response);

  const heartbeat = setInterval(() => {
    if (!response.destroyed) {
      response.write(": heartbeat\n\n");
    }
  }, 15000);
  response.on("close", () => {
    clearInterval(heartbeat);
    eventStreams.delete(response);
  });
}

async function handleRequest(request, response) {
  const allowedHosts = new Set([
    `127.0.0.1:${PORT}`,
    `localhost:${PORT}`,
  ]);
  if (!allowedHosts.has(request.headers.host)) {
    sendJson(response, 403, { error: "Host is not allowed" });
    return;
  }

  const requestUrl = new URL(request.url, `http://127.0.0.1:${PORT}`);
  if (request.method === "GET" && requestUrl.pathname === "/api/status") {
    sendJson(response, 200, state);
    return;
  }
  if (request.method === "GET" && requestUrl.pathname === "/api/events") {
    serveEvents(request, response);
    return;
  }
  if (
    request.method === "POST" &&
    requestUrl.pathname === "/api/simulation/start"
  ) {
    if (!allowedOrigin(request)) {
      sendJson(response, 403, { error: "Request origin is not allowed" });
      return;
    }
    if (request.headers["content-type"]?.startsWith("application/json") !== true) {
      sendJson(response, 415, { error: "Send a JSON request body" });
      return;
    }
    let body;
    try {
      body = await readJsonBody(request);
    } catch (error) {
      sendJson(response, 400, { error: error.message });
      return;
    }
    if (
      typeof body !== "object" ||
      body === null ||
      !SUPPORTED_STRATEGIES.has(body.strategy)
    ) {
      sendJson(response, 400, { error: "Choose a supported aggregation strategy" });
      return;
    }
    try {
      sendJson(response, 202, startSimulation(body.strategy));
    } catch (error) {
      const statusCode = state.status === "running" ? 409 : 400;
      sendJson(response, statusCode, { error: error.message });
    }
    return;
  }

  const staticFile = STATIC_FILES[requestUrl.pathname];
  if (request.method === "GET" && staticFile) {
    const filePath = path.join(PUBLIC_DIR, staticFile[0]);
    fs.readFile(filePath, (error, content) => {
      if (error) {
        sendJson(response, 500, { error: "Could not read the dashboard file" });
        return;
      }
      response.writeHead(200, {
        ...SECURITY_HEADERS,
        "Content-Type": staticFile[1],
      });
      response.end(content);
    });
    return;
  }

  sendJson(response, 404, { error: "Not found" });
}

function createServer() {
  const server = http.createServer((request, response) => {
    handleRequest(request, response).catch((error) => {
      console.error("Dashboard request failed:", error);
      if (!response.headersSent) {
        sendJson(response, 500, { error: "Dashboard request failed" });
      } else {
        response.destroy(error);
      }
    });
  });
  return server;
}

function main() {
  const server = createServer();
  server.listen(PORT, "127.0.0.1", () => {
    console.log(`FedHealth local simulation dashboard: http://127.0.0.1:${PORT}`);
    console.log("The dashboard is bound to this computer only.");
  });
}

if (require.main === module) {
  main();
}

module.exports = { createServer, startSimulation };
