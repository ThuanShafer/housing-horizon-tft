/** Time one browser forward pass (same path as the dashboard). */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { classify, loadModel } from "../web/tft.js";

const modelPath = process.argv[2] || "web/model/model.json";
const bundleDir = dirname(modelPath);
const doc = JSON.parse(readFileSync(modelPath, "utf8"));
const model = loadModel(doc);
const examples = JSON.parse(readFileSync(join(bundleDir, "examples.json"), "utf8"));
const sample = examples[0];
const payload = { history: sample.history };

const warmup = 8;
const repeats = 60;
for (let i = 0; i < warmup; i += 1) {
  classify(model, payload);
}
const t0 = performance.now();
for (let i = 0; i < repeats; i += 1) {
  classify(model, payload);
}
const ms = (performance.now() - t0) / repeats;
const modelBytes = readFileSync(modelPath).length;

console.log(
  JSON.stringify({
    runtime: "node (parity with web/tft.js)",
    ms_per_classify: Number(ms.toFixed(3)),
    repeats,
    model_json_bytes: modelBytes,
    model_json_mib: Number((modelBytes / (1024 * 1024)).toFixed(2)),
    note: "Browser latency is similar after model.json is cached; no GPU in the portal.",
  }),
);