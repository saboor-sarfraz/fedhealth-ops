"use strict";

const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const HOST = process.env.INFERENCE_UI_HOST || "127.0.0.1";
const PORT = Number(process.env.INFERENCE_UI_PORT || process.env.PORT || 3100);
const MAX_BODY_BYTES = 16 * 1024;
const PUBLIC_DIR = path.join(__dirname, "public");
const INPUT_SAMPLES = 200;
const UPSTREAM_URL = validateApiBaseUrl(
  process.env.INFERENCE_API_BASE_URL ||
    process.env.INFERENCE_API_PROXY_URL ||
    "http://127.0.0.1:8081",
);
const ALLOW_CLOUD_RUN_HOSTS =
  process.env.INFERENCE_UI_ALLOW_CLOUD_RUN_HOSTS === "true";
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
  throw new Error("INFERENCE_UI_PORT must be an integer between 1024 and 65535");
}

function validateApiBaseUrl(value) {
  let url;
  try {
    url = new URL(value);
  } catch {
    throw new Error("INFERENCE_API_BASE_URL must be a valid URL");
  }

  const isLocalProxy =
    url.protocol === "http:" &&
    ["127.0.0.1", "localhost"].includes(url.hostname);
  const isCloudRunApi =
    url.protocol === "https:" && url.hostname.endsWith(".run.app");
  if (
    (!isLocalProxy && !isCloudRunApi) ||
    url.username ||
    url.password ||
    url.pathname !== "/" ||
    url.search ||
    url.hash
  ) {
    throw new Error(
      "INFERENCE_API_BASE_URL must point to localhost or a Cloud Run service",
    );
  }
  return url;
}

function isAllowedHost(host) {
  if (
    host === `${HOST}:${PORT}` ||
    host === `127.0.0.1:${PORT}` ||
    host === `localhost:${PORT}`
  ) {
    return true;
  }
  if (!ALLOW_CLOUD_RUN_HOSTS) {
    return false;
  }
  try {
    return new URL(`http://${host}`).hostname.endsWith(".run.app");
  } catch {
    return false;
  }
}

function validateSamples(samples) {
  if (!Array.isArray(samples) || samples.length !== INPUT_SAMPLES) {
    throw new Error(`Provide exactly ${INPUT_SAMPLES} numeric samples.`);
  }
  if (
    samples.some(
      (sample) => typeof sample !== "number" || !Number.isFinite(sample),
    )
  ) {
    throw new Error("Every sample must be a finite number.");
  }
  return samples;
}

function sendJson(response, statusCode, body) {
  response.writeHead(statusCode, {
    ...SECURITY_HEADERS,
    "Content-Type": "application/json; charset=utf-8",
  });
  response.end(JSON.stringify(body));
}

function readJsonBody(request) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let tooLarge = false;

    request.on("data", (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        tooLarge = true;
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => {
      if (tooLarge) {
        const error = new Error("Request body exceeds 16 KB");
        error.statusCode = 413;
        reject(error);
        return;
      }
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch {
        reject(new Error("Send a valid JSON request body."));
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
  try {
    const parsedOrigin = new URL(origin);
    if (parsedOrigin.host !== request.headers.host) {
      return false;
    }
    return (
      parsedOrigin.protocol === "http:" &&
        ["127.0.0.1", "localhost"].includes(parsedOrigin.hostname) ||
      (ALLOW_CLOUD_RUN_HOSTS &&
        parsedOrigin.protocol === "https:" &&
        parsedOrigin.hostname.endsWith(".run.app"))
    );
  } catch {
    return false;
  }
}

async function forwardToApi(response, endpoint, options = {}) {
  let upstream;
  try {
    upstream = await fetch(new URL(endpoint, UPSTREAM_URL), {
      ...options,
      signal: AbortSignal.timeout(30000),
    });
  } catch (error) {
    const timedOut = error.name === "TimeoutError";
    sendJson(response, timedOut ? 504 : 502, {
      error: timedOut
        ? "The inference API request timed out."
        : "Could not reach the configured inference API.",
    });
    return;
  }

  const body = await upstream.text();
  response.writeHead(upstream.status, {
    ...SECURITY_HEADERS,
    "Content-Type":
      upstream.headers.get("content-type") || "application/json; charset=utf-8",
  });
  response.end(body);
}

async function handleRequest(request, response) {
  if (!isAllowedHost(request.headers.host || "")) {
    sendJson(response, 403, { error: "Host is not allowed." });
    return;
  }

  const requestUrl = new URL(request.url, `http://${HOST}:${PORT}`);
  if (request.method === "GET" && requestUrl.pathname === "/api/health") {
    await forwardToApi(response, "/health");
    return;
  }

  if (request.method === "POST" && requestUrl.pathname === "/api/predict") {
    if (!allowedOrigin(request)) {
      sendJson(response, 403, { error: "Request origin is not allowed." });
      return;
    }
    if (request.headers["content-type"]?.startsWith("application/json") !== true) {
      sendJson(response, 415, { error: "Send a JSON request body." });
      return;
    }

    let payload;
    try {
      payload = await readJsonBody(request);
      validateSamples(payload?.samples);
    } catch (error) {
      sendJson(response, error.statusCode || 400, { error: error.message });
      return;
    }

    await forwardToApi(response, "/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ samples: payload.samples }),
    });
    return;
  }

  const staticFile = STATIC_FILES[requestUrl.pathname];
  if (request.method === "GET" && staticFile) {
    fs.readFile(path.join(PUBLIC_DIR, staticFile[0]), (error, content) => {
      if (error) {
        sendJson(response, 500, { error: "Could not read the inference UI file." });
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

  sendJson(response, 404, { error: "Not found." });
}

function createServer() {
  return http.createServer((request, response) => {
    handleRequest(request, response).catch((error) => {
      console.error("Inference UI request failed:", error);
      if (!response.headersSent) {
        sendJson(response, 500, { error: "Inference UI request failed." });
      } else {
        response.destroy(error);
      }
    });
  });
}

if (require.main === module) {
  createServer().listen(PORT, HOST, () => {
    console.log(`FedHealth inference UI: http://${HOST}:${PORT}`);
    if (HOST === "127.0.0.1") {
      console.log("The UI is bound to this computer only.");
    }
  });
}

module.exports = { createServer, validateApiBaseUrl, validateSamples };
