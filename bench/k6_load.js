// Sentinel Open-Loop Load Test (k6) — avoids coordinated omission via constant-arrival-rate (Section 13.2)
// Usage:
//   k6 run -e TARGET_URL=http://localhost:8080 -e API_KEY=sk-snt-demo-local-dev-key-00000001 -e RATE=100 bench/k6_load.js

import http from "k6/http";
import { check } from "k6";
import { Trend, Rate } from "k6/metrics";

const TARGET = __ENV.TARGET_URL || "http://localhost:8080";
const API_KEY = __ENV.API_KEY || "sk-snt-demo-local-dev-key-00000001";
const RATE = parseInt(__ENV.RATE || "80", 10);
const MODEL = __ENV.MODEL || "fast";
const CACHE_MODE = __ENV.CACHE_MODE || "miss"; // miss | hit30 | hit60

const overheadTrend = new Trend("sentinel_overhead_ms", true);
const errorRate = new Rate("sentinel_errors");

export const options = {
  scenarios: {
    warmup: {
      executor: "constant-arrival-rate",
      rate: Math.max(10, Math.floor(RATE / 2)),
      timeUnit: "1s",
      duration: "10s",
      preAllocatedVUs: 20,
      maxVUs: 100,
      tags: { phase: "warmup" },
    },
    measure: {
      executor: "constant-arrival-rate",
      startTime: "12s",
      rate: RATE,
      timeUnit: "1s",
      duration: "30s",
      preAllocatedVUs: 40,
      maxVUs: 250,
      tags: { phase: "measure" },
    },
  },
  thresholds: {
    "http_req_duration{phase:measure}": ["p(95)<250"],
    "http_req_failed{phase:measure}": ["rate<0.01"],
  },
};

const HOT_PROMPTS = [
  "How do I request a refund of 500 rupees for a failed order?",
  "How do I reset my forgotten account password?",
  "Explain the difference between CGST and IGST taxes in India.",
  "What documents are required for GST merchant KYC verification?",
  "How do I track my parcel delivery status?",
];

export default function () {
  let prompt;
  const r = Math.random();
  if (CACHE_MODE === "hit60" && r < 0.60) {
    prompt = HOT_PROMPTS[Math.floor(Math.random() * HOT_PROMPTS.length)];
  } else if (CACHE_MODE === "hit30" && r < 0.30) {
    prompt = HOT_PROMPTS[Math.floor(Math.random() * HOT_PROMPTS.length)];
  } else {
    prompt = `Explain GST compliance rule #${__VU}-${__ITER}-${Math.floor(Math.random() * 1e6)} for Indian SMB invoices.`;
  }

  const payload = JSON.stringify({
    model: MODEL,
    temperature: 0.0,
    max_tokens: 64,
    stream: false,
    messages: [{ role: "user", content: prompt }],
  });

  const headers = {
    "Content-Type": "application/json",
    Authorization: `Bearer ${API_KEY}`,
  };
  if (CACHE_MODE === "miss") {
    headers["Cache-Control"] = "no-cache";
  }

  const res = http.post(`${TARGET}/v1/chat/completions`, payload, { headers });
  const ok = check(res, { "status is 200": (r) => r.status === 200 });
  errorRate.add(!ok);

  const ov = res.headers["X-Sentinel-Overhead-Ms"] || res.headers["x-sentinel-overhead-ms"];
  if (ov !== undefined) {
    overheadTrend.add(parseFloat(ov));
  }
}
