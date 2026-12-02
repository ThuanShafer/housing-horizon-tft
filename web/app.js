import { classify, counterfactuals, loadModel, randomFamilyHistory } from "./tft.js";

const TIER_COLOR = {
  1: "var(--severe)",
  2: "var(--unstable)",
  3: "var(--risk)",
  4: "var(--subsidised)",
  5: "var(--stable)",
};

const DOMAIN_CLASS = {
  "Housing": "d-housing",
  "Temporal": "d-temporal",
  "Demographic": "d-demographic",
  "Area": "d-area",
  "Household": "d-household",
  "Socio-economic": "d-socio",
  "Service / Policy": "d-service",
  "Health": "d-health",
  "Justice": "d-justice",
  "Behavioural": "d-behaviour",
  "Macro & Events": "d-macro",
};

const scoreLead = document.querySelector("#score-lead");
const scoreStats = document.querySelector("#score-stats");
const scoreViz = document.querySelector("#score-viz");
const scoreRecall = document.querySelector("#score-recall");
const scoreFoot = document.querySelector("#score-foot");
const matrixBody = document.querySelector("#matrix-body");
const driversBody = document.querySelector("#drivers-body");
const scoreExplainBody = document.querySelector("#score-explain-body");
let lastClassifyPayload = null;
let attentionHorizon = 6;
const cohortBody = document.querySelector("#cohort-body");
const dictBody = document.querySelector("#dict-body");
const dictNote = document.querySelector("#dict-note");
const result = document.querySelector("#result");
const jsonBox = document.querySelector("#json");
const jsonViewer = document.querySelector("#json-viewer");
const jsonViewerTree = document.querySelector("#json-viewer-tree");
const jsonViewerNote = document.querySelector("#json-viewer-note");
const formError = document.querySelector("#form-error");
const whanauSearch = document.querySelector("#whanau-search");
const whanauList = document.querySelector("#whanau-list");
const whanauMode = document.querySelector("#whanau-mode");
const whanauClear = document.querySelector("#whanau-clear");
const cohortCount = document.querySelector("#cohort-count");

let model;
let metrics;
let cohort = [];
let examples = [];
let histories = {};
let exampleById = new Map();
let activeExample = null;
let selectedId = null;
let listOpen = false;
let activeOption = 0;
let cohortTableBody = null;
let cohortColumns = [];
let cohortSort = { key: null, dir: null };
let scoreModel = "tft";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fmt(value) {
  return Number(value).toFixed(3);
}

function pct(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

let vizFloatTip = null;

function ensureVizFloatTip() {
  if (!vizFloatTip) {
    vizFloatTip = el("div", "viz-float-tip");
    vizFloatTip.hidden = true;
    vizFloatTip.setAttribute("role", "tooltip");
    vizFloatTip.style.position = "fixed";
    vizFloatTip.style.left = "0";
    vizFloatTip.style.top = "0";
    document.body.append(vizFloatTip);
  }
  return vizFloatTip;
}

function positionVizFloatTip(clientX, clientY) {
  const tip = ensureVizFloatTip();
  if (tip.hidden) return;
  const pad = 12;
  const width = tip.offsetWidth;
  const height = tip.offsetHeight;
  let left = clientX + pad;
  let top = clientY + pad;
  if (left + width > window.innerWidth - pad) left = clientX - width - pad;
  if (top + height > window.innerHeight - pad) top = clientY - height - pad;
  tip.style.left = `${Math.max(pad, left)}px`;
  tip.style.top = `${Math.max(pad, top)}px`;
}

function showVizFloatTip(nodes, clientX, clientY, tipKind) {
  const tip = ensureVizFloatTip();
  tip.className = `viz-float-tip ${tipKind} has-focus`;
  tip.replaceChildren(...nodes);
  tip.hidden = false;
  positionVizFloatTip(clientX, clientY);
  requestAnimationFrame(() => positionVizFloatTip(clientX, clientY));
}

function hideVizFloatTip() {
  if (!vizFloatTip) return;
  vizFloatTip.hidden = true;
  vizFloatTip.className = "viz-float-tip";
  vizFloatTip.replaceChildren();
}

function pointerFromAnchor(anchor, event) {
  if (event && Number.isFinite(event.clientX)) return [event.clientX, event.clientY];
  if (!anchor) return [window.innerWidth / 2, window.innerHeight / 2];
  const rect = anchor.getBoundingClientRect();
  return [rect.left + rect.width / 2, rect.top];
}

function shiftMonth(value, steps) {
  const match = String(value || "").match(/^(\d{4})-(\d{2})$/);
  if (!match) return String(value || "");
  const cursor = Number(match[1]) * 12 + (Number(match[2]) - 1) + steps;
  const year = Math.floor(cursor / 12);
  const month = (cursor % 12) + 1;
  return `${year}-${String(month).padStart(2, "0")}`;
}

function prettyMonth(value, long) {
  const match = String(value || "").match(/^(\d{4})-(\d{2})$/);
  if (!match) return String(value || "");
  const names = long
    ? ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    : ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${names[Number(match[2]) - 1]} ${match[1]}`;
}

function clear(node) {
  node.replaceChildren();
}

const seedPick = document.querySelector("#seed-pick");
const seedValue = document.querySelector("#seed-value");
const seedStatus = document.querySelector("#seed-status");

function bundleBase(seed) {
  return Number(seed) === 42 ? "model" : `model/seeds/${seed}`;
}

function randomForestBlock() {
  const block = metrics?.random_forest;
  if (!block?.test_origin?.h6 || !block?.performance_h6) return null;
  return block;
}

function hasRandomForestMetrics() {
  return Boolean(randomForestBlock() && metrics?.performance_h6);
}

function updateScoreTabs() {
  const rfTab = document.querySelector("#score-tab-rf");
  const compareTab = document.querySelector("#score-tab-compare");
  const tftTab = document.querySelector("#score-tab-tft");
  const hasRf = hasRandomForestMetrics();
  rfTab.hidden = !hasRf;
  compareTab.hidden = !hasRf;
  if (!hasRf && (scoreModel === "rf" || scoreModel === "compare")) scoreModel = "tft";
  [compareTab, tftTab, rfTab].forEach((tab) => {
    const on = tab.dataset.model === scoreModel;
    tab.setAttribute("aria-selected", on ? "true" : "false");
    tab.classList.toggle("active", on);
  });
}

function setScorePanelMode(compare) {
  document.querySelector("#score-panel").classList.toggle("compare-mode", compare);
}

function wireScoreTabs() {
  document.querySelectorAll(".score-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      if (tab.hidden) return;
      scoreModel = tab.dataset.model;
      updateScoreTabs();
      renderScore();
    });
  });
}

async function loadBundle(seed) {
  const base = bundleBase(seed);
  const stamp = Date.now();
  const [modelDoc, metricsDoc, cohortDoc, exampleDoc, historyRes] = await Promise.all([
    ...["model.json", "metrics.json", "cohort.json", "examples.json"].map((name) =>
      fetch(`${base}/${name}?t=${stamp}`).then((res) => {
        if (!res.ok) throw new Error(`Could not read the seed ${seed} bundle.`);
        return res.json();
      }),
    ),
    fetch(`${base}/histories.json?t=${stamp}`),
  ]);
  model = loadModel(modelDoc);
  metrics = metricsDoc;
  scoreModel = hasRandomForestMetrics() ? "compare" : "tft";
  cohort = cohortDoc;
  examples = exampleDoc;
  histories = historyRes.ok ? await historyRes.json() : {};
  exampleById = new Map(examples.map((example) => [example.id, example]));
  selectedId = null;
  listOpen = false;
  activeOption = 0;
  whanauSearch.value = "";
  whanauMode.value = "All whānau";
  updateScoreTabs();
  try {
    renderScore();
  } catch (error) {
    scoreLead.textContent = `Score metrics could not render. ${error.message}`;
    [scoreStats, scoreViz, scoreRecall, scoreFoot].forEach(clear);
    clear(matrixBody);
    scoreModel = "tft";
    updateScoreTabs();
  }
  renderDrivers();
  renderCohort();
  renderDictionary();
  const first = cohort.find((row) => row.id === examples[0]?.id) || cohort[0];
  if (first) selectFamily(first);
  const fit = metrics.families;
  if (seedStatus) {
    seedStatus.textContent = `Fit ${fit.fit}, validation ${fit.validation}, test ${fit.test}.`;
  }
}

let seedTicket = 0;

async function useSeed(seed) {
  const ticket = ++seedTicket;
  const previous = metrics ? String(metrics.seed) : "42";
  if (seedPick) seedPick.disabled = true;
  if (seedStatus) {
    seedStatus.textContent = Number(seed) === 42
      ? "Loading seed 42…"
      : `Training and testing seed ${seed}. The weights are fit again on a new 240 / 60 / 200 split.`;
  }
  try {
    if (Number(seed) !== 42) {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seed: Number(seed) }),
      });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || "Training failed.");
    }
    if (ticket !== seedTicket) return;
    await loadBundle(seed);
  } catch (error) {
    if (ticket !== seedTicket) return;
    if (seedStatus) seedStatus.textContent = error.message;
    if (seedPick) seedPick.value = previous;
    if (seedValue) seedValue.textContent = previous;
  } finally {
    if (ticket === seedTicket && seedPick) seedPick.disabled = false;
  }
}

function wireFinder() {
  whanauSearch.addEventListener("input", () => {
    listOpen = true;
    activeOption = 0;
    const exact = cohort.find((row) => row.id.toLowerCase() === whanauSearch.value.trim().toLowerCase());
    if (exact) {
      listOpen = false;
      selectFamily(exact);
      return;
    }
    paintCohortLists();
  });
  whanauSearch.addEventListener("focus", () => {
    listOpen = true;
    paintCohortLists();
  });
  whanauSearch.addEventListener("keydown", (event) => {
    const rows = matchingRows();
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (!listOpen) {
        listOpen = true;
        activeOption = 0;
      } else activeOption = Math.min(Math.max(rows.length - 1, 0), activeOption + 1);
      paintCohortLists();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      listOpen = true;
      activeOption = Math.max(0, activeOption - 1);
      paintCohortLists();
    } else if (event.key === "Enter") {
      event.preventDefault();
      const row = rows[activeOption] || rows[0];
      if (row) selectFamily(row, { fillSearch: true, scroll: true });
    } else if (event.key === "Escape") {
      listOpen = false;
      paintCohortLists();
    }
  });
  document.querySelector("#whanau-toggle").addEventListener("mousedown", (event) => event.preventDefault());
  document.querySelector("#whanau-toggle").addEventListener("click", () => {
    listOpen = !listOpen;
    activeOption = 0;
    paintCohortLists();
  });
  whanauClear.addEventListener("mousedown", (event) => event.preventDefault());
  whanauClear.addEventListener("click", () => {
    whanauSearch.value = "";
    listOpen = true;
    activeOption = 0;
    paintCohortLists();
  });
  whanauMode.addEventListener("change", () => {
    activeOption = 0;
    paintCohortLists();
  });
  document.addEventListener("click", (event) => {
    if (!listOpen || document.querySelector("#whanau-combo").contains(event.target)) return;
    listOpen = false;
    paintCohortLists();
  });
}

function stickyHeaderOffset() {
  const bar = document.querySelector(".site-sticky");
  return bar ? bar.getBoundingClientRect().height + 8 : 10;
}

function syncStickyPad() {
  const bar = document.querySelector(".site-sticky");
  const spacer = document.querySelector(".site-sticky-spacer");
  if (!bar) return;
  const height = Math.ceil(bar.offsetHeight) + 8;
  const pad = `${height}px`;
  document.documentElement.style.setProperty("--site-sticky-pad", pad);
  if (spacer) spacer.style.height = pad;
}

function initJumpScroll() {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.querySelectorAll(".jump-tabs a[href^='#']").forEach((link) => {
    link.addEventListener("click", (event) => {
      const id = link.getAttribute("href")?.slice(1);
      const target = id ? document.getElementById(id) : null;
      if (!target) return;
      event.preventDefault();
      const top = target.getBoundingClientRect().top + window.scrollY - stickyHeaderOffset();
      window.scrollTo({ top, behavior: reduce ? "auto" : "smooth" });
      history.replaceState(null, "", `#${id}`);
    });
  });
}

function initStickyHeader() {
  const bar = document.querySelector(".site-sticky");
  if (!bar) return;
  syncStickyPad();
  window.addEventListener("resize", syncStickyPad, { passive: true });
  if ("ResizeObserver" in window) {
    const watch = new ResizeObserver(syncStickyPad);
    watch.observe(bar);
  }
}

async function boot() {
  initStickyHeader();
  initJumpScroll();
  wireFinder();
  wireScoreTabs();
  await loadBundle(42);
  syncStickyPad();
  if (seedPick) {
    seedPick.addEventListener("input", () => {
      if (seedValue) seedValue.textContent = seedPick.value;
    });
    seedPick.addEventListener("change", () => {
      if (seedPick.disabled) return;
      if (metrics && Number(seedPick.value) === Number(metrics.seed)) return;
      useSeed(seedPick.value);
    });
  }
}

function fmtDelta(tftValue, rfValue) {
  const tft = Number(tftValue);
  const rf = Number(rfValue);
  if (!Number.isFinite(tft) || !Number.isFinite(rf)) return "—";
  const delta = tft - rf;
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(3)}`;
}

function deltaCell(tftValue, rfValue, higherIsBetter = true) {
  const tft = Number(tftValue);
  const rf = Number(rfValue);
  const td = el("td", "n");
  if (!Number.isFinite(tft) || !Number.isFinite(rf)) {
    td.textContent = "—";
    return td;
  }
  const delta = tft - rf;
  td.textContent = fmtDelta(tft, rf);
  if (Math.abs(delta) < 0.0005) td.classList.add("tie");
  else if (higherIsBetter ? delta > 0 : delta < 0) td.classList.add("tft-win");
  else td.classList.add("rf-win");
  return td;
}

function fmtMetricValue(value) {
  return value === null || value === undefined ? "—" : fmt(value);
}

function metricTone(value) {
  const v = Number(value);
  if (!Number.isFinite(v)) return "";
  if (v >= 0.75) return "val-strong";
  if (v >= 0.55) return "val-mid";
  if (v > 0 && v < 0.35) return "val-weak";
  if (v === 0) return "val-zero";
  return "";
}

function supportTone(n) {
  const v = Number(n);
  if (v === 0) return "val-zero";
  if (v <= 2) return "val-weak";
  if (v >= 10) return "val-strong";
  return "";
}

function numericTd(text, tone = "") {
  const td = el("td", ["n", tone].filter(Boolean).join(" "));
  td.textContent = text;
  return td;
}

function comparisonTable(headings, rows) {
  const table = el("table", "compare-table");
  const head = el("tr");
  headings.forEach((label, i) => head.append(el("th", i ? "n" : null, label)));
  table.append(el("thead").appendChild(head).parentNode);
  const body = el("tbody");
  rows.forEach((cells) => {
    const row = el("tr");
    cells.forEach((text, i) => row.append(el("td", i ? "n" : null, text)));
    body.append(row);
  });
  table.append(body);
  return table;
}

function comparisonHorizonTable(tftOrigin, rfOrigin) {
  const headings = ["Horizon", "TFT macro-F1", "Forest macro-F1", "Δ F1", "TFT accuracy", "Forest accuracy", "Δ accuracy"];
  const specs = [
    ["Latest month", tftOrigin.now, rfOrigin.now, false],
    ["+3 months", tftOrigin.h3, rfOrigin.h3, false],
    ["+6 months", tftOrigin.h6, rfOrigin.h6, true],
    ["+12 months", tftOrigin.h12, rfOrigin.h12, false],
  ];
  const table = el("table", "compare-table");
  const head = el("tr");
  headings.forEach((label, i) => head.append(el("th", i ? "n" : null, label)));
  table.append(el("thead").appendChild(head).parentNode);
  const body = el("tbody");
  specs.forEach(([label, tftH, rfH, headline]) => {
    const row = el("tr", headline ? "row-headline" : "");
    row.append(
      el("td", null, label),
      numericTd(fmt(tftH.macro_f1), metricTone(tftH.macro_f1)),
      numericTd(fmt(rfH.macro_f1), metricTone(rfH.macro_f1)),
      deltaCell(tftH.macro_f1, rfH.macro_f1),
      numericTd(pct(tftH.accuracy), metricTone(tftH.accuracy)),
      numericTd(pct(rfH.accuracy), metricTone(rfH.accuracy)),
      deltaCell(tftH.accuracy, rfH.accuracy),
    );
    body.append(row);
  });
  table.append(body);
  return table;
}

function labeledBlock(label, node) {
  const wrap = el("div", "compare-labeled");
  wrap.append(el("p", "compare-label", label), node);
  return wrap;
}

function setMatrixPanel(title, note) {
  const panel = document.querySelector(".score-matrix-panel");
  panel.querySelector("h3").textContent = title;
  panel.querySelector(".note").textContent = note;
}

function renderScoreCompare() {
  setScorePanelMode(true);
  const base = metrics.baselines_h6;
  const tft = metrics.test_origin;
  const rf = randomForestBlock();
  const rfTest = rf.test_origin;
  const tftPerf = metrics.performance_h6;
  const rfPerf = rf.performance_h6;
  const deltaF1 = tft.h6.macro_f1 - rfTest.h6.macro_f1;
  const deltaAcc = tft.h6.accuracy - rfTest.h6.accuracy;
  const leader = Math.abs(deltaF1) < 0.0005 ? "Both models tie on six-month macro-F1." : deltaF1 > 0 ? "TFT leads on six-month macro-F1." : "Random Forest leads on six-month macro-F1.";

  scoreLead.textContent = `Same ${metrics.families.test} held-out whānau and origin ${metrics.headline_origin.label}. At six months, TFT macro-F1 is ${fmt(tft.h6.macro_f1)} (${pct(tft.h6.accuracy)} accuracy) and Random Forest is ${fmt(rfTest.h6.macro_f1)} (${pct(rfTest.h6.accuracy)}). Δ macro-F1 ${fmtDelta(tft.h6.macro_f1, rfTest.h6.macro_f1)}, Δ accuracy ${fmtDelta(tft.h6.accuracy, rfTest.h6.accuracy)}. ${leader} Baselines for context: no-change ${fmt(base.persistence.macro_f1)}, linear with deltas ${fmt(base.last_month_plus_deltas_linear.macro_f1)}.`;

  const stats = el("div", "stats score-headline-stats");
  [
    ["TFT macro-F1 @ 6m", tft.h6.macro_f1, "Temporal Fusion Transformer"],
    ["Forest macro-F1 @ 6m", rfTest.h6.macro_f1, "Random Forest snapshot model"],
    ["Δ macro-F1 (TFT − RF)", deltaF1, leader.replace(".", "")],
    ["Δ accuracy (TFT − RF)", deltaAcc, `${pct(tft.h6.accuracy)} vs ${pct(rfTest.h6.accuracy)}`],
  ].forEach(([label, value, note], index) => {
    const card = el("div", index === 2 ? "stat mark" : "stat");
    const shown = index === 2 || index === 3 ? fmtDelta(index === 2 ? tft.h6.macro_f1 : tft.h6.accuracy, index === 2 ? rfTest.h6.macro_f1 : rfTest.h6.accuracy) : fmt(value);
    const tone = index < 2 ? metricTone(value) : deltaF1 > 0 && index === 2 ? "val-strong" : deltaF1 < 0 && index === 2 ? "val-weak" : "";
    card.append(el("span", null, label), el("b", tone, shown), el("span", null, note));
    stats.append(card);
  });
  scoreStats.append(stats);

  const viz = el("div", "compare-viz");
  viz.append(el("h3", null, "Macro-F1 and accuracy by horizon"));
  viz.append(comparisonHorizonTable(tft, rfTest));
  viz.append(el("h3", null, "Six-month classification metrics"));
  const metricRows = [
    ["Accuracy", tftPerf.accuracy, rfPerf.accuracy],
    ["Precision (macro)", tftPerf.precision_macro, rfPerf.precision_macro],
    ["Recall (macro)", tftPerf.recall_macro, rfPerf.recall_macro],
    ["Specificity (macro)", tftPerf.specificity_macro, rfPerf.specificity_macro],
    ["F1 (macro)", tftPerf.f1_macro, rfPerf.f1_macro],
    ["AUC-ROC (macro)", tftPerf.auc_macro, rfPerf.auc_macro],
  ];
  const metricTable = el("table", "compare-table");
  const metricHead = el("tr");
  ["Metric", "TFT", "Random Forest", "Δ (TFT − RF)"].forEach((label, i) => metricHead.append(el("th", i ? "n" : null, label)));
  metricTable.append(el("thead").appendChild(metricHead).parentNode);
  const metricBody = el("tbody");
  metricRows.forEach(([label, a, b]) => {
    const row = el("tr");
    row.append(el("td", null, label), numericTd(fmtMetricValue(a), metricTone(a)), numericTd(fmtMetricValue(b), metricTone(b)), deltaCell(a, b));
    metricBody.append(row);
  });
  metricTable.append(metricBody);
  viz.append(metricTable);

  viz.append(el("h3", null, "ROC at six months"));
  const rocPair = el("div", "compare-roc-pair");
  rocPair.append(labeledBlock("TFT", rocSvg(tftPerf.roc)), labeledBlock("Random Forest", rocSvg(rfPerf.roc)));
  viz.append(rocPair);
  viz.append(el("p", "section-note", "Macro averages across five tiers. Δ favours TFT when positive. Random Forest uses origin snapshot features; TFT uses the full twelve-month sequence and attention."));
  scoreViz.append(viz);

  const recallTable = el("table", "compare-table");
  const recallHead = el("tr");
  ["Tier", "Support", "TFT recall", "Forest recall", "Δ recall", "TFT F1", "Forest F1", "Δ F1"].forEach((label, i) => recallHead.append(el("th", i ? "n" : null, label)));
  recallTable.append(el("thead").appendChild(recallHead).parentNode);
  const recallBody = el("tbody");
  tft.h6.labels.forEach((label, i) => {
    const row = el("tr");
    row.append(
      el("td", null, label),
      numericTd(String(tft.h6.support[i]), supportTone(tft.h6.support[i])),
      numericTd(pct(tft.h6.recall[i]), metricTone(tft.h6.recall[i])),
      numericTd(pct(rfTest.h6.recall[i]), metricTone(rfTest.h6.recall[i])),
      deltaCell(tft.h6.recall[i], rfTest.h6.recall[i]),
      numericTd(fmt(tft.h6.f1[i]), metricTone(tft.h6.f1[i])),
      numericTd(fmt(rfTest.h6.f1[i]), metricTone(rfTest.h6.f1[i])),
      deltaCell(tft.h6.f1[i], rfTest.h6.f1[i]),
    );
    recallBody.append(row);
  });
  recallTable.append(recallBody);
  scoreRecall.append(el("h3", null, "Recall and F1 by tier at six months"), recallTable);

  setMatrixPanel("Confusion matrices at six months", "Rows are the tier in the data. Columns are the forecast. Left: TFT. Right: Random Forest.");
  clear(matrixBody);
  const matrixPair = el("div", "compare-matrix-pair");
  const labels = ["Severe", "Unstable", "At risk", "Assisted", "Stable"];
  matrixPair.append(labeledBlock("TFT", matrix(tft.h6.confusion, labels)), labeledBlock("Random Forest", matrix(rfTest.h6.confusion, labels)));
  matrixBody.append(matrixPair);

  const fit = metrics.families;
  const through = metrics.headline_origin.forecast_through || metrics.headline_origin.forecast_year;
  scoreFoot.append(el("p", "section-note", `TFT: seed ${metrics.inner_seed} holds out ${fit.validation} for early stopping on ${fit.fit} windows. Forest: ${rf.note} Seed ${metrics.seed} · ${fit.test} test whānau · window ${metrics.headline_origin.history} through ${through}.`));
  renderScoreExplain();
}

function renderScore() {
  clear(scoreStats);
  clear(scoreViz);
  clear(scoreRecall);
  clear(scoreFoot);
  if (scoreModel === "compare" && hasRandomForestMetrics()) {
    renderScoreCompare();
    return;
  }
  setScorePanelMode(false);
  const base = metrics.baselines_h6;
  const tft = metrics.test_origin;
  const rf = metrics.random_forest;
  const onRf = scoreModel === "rf" && rf?.test_origin?.h6;
  const test = onRf ? rf.test_origin : tft;
  const performance_h6 = onRf ? rf.performance_h6 : metrics.performance_h6;

  const stats = el("div", "stats score-headline-stats");
  const headlineCards = onRf
    ? [
        ["Nowcast macro-F1", test.now.macro_f1, `Forest · ${metrics.headline_origin.label}`],
        ["Six-month macro-F1", test.h6.macro_f1, "Forest on the same snapshot features"],
        ["Six-month TFT", tft.h6.macro_f1, "Temporal Fusion Transformer"],
        ["Linear with changes", base.last_month_plus_deltas_linear.macro_f1, "Last month plus 3- and 6-month deltas"],
      ]
    : [
        ["Nowcast macro-F1", test.now.macro_f1, `Latest month, ${metrics.headline_origin.label}`],
        ["Six-month macro-F1", test.h6.macro_f1, "Six months after that snapshot"],
        ["No-change macro-F1", base.persistence.macro_f1, "Carry the snapshot tier forward"],
        ["Linear with changes", base.last_month_plus_deltas_linear.macro_f1, "Last month plus 3- and 6-month deltas"],
      ];
  headlineCards.forEach(([label, value, note], index) => {
    const card = el("div", index === 1 ? "stat mark" : "stat");
    const val = el("b", metricTone(value), fmt(value));
    card.append(el("span", null, label), val, el("span", null, note));
    stats.append(card);
  });
  scoreStats.append(stats);
  if (performance_h6) scoreViz.append(metricBlock(performance_h6));

  if (onRf) {
    scoreLead.textContent = `On ${metrics.families.test} held-out whānau at ${metrics.headline_origin.label}, a Random Forest trained on the fit split scores ${fmt(test.h6.macro_f1)} macro-F1 (${pct(test.h6.accuracy)} accuracy) six months ahead. The TFT on the same families is ${fmt(tft.h6.macro_f1)} macro-F1 (${pct(tft.h6.accuracy)}). Carrying the latest month forward is ${fmt(base.persistence.macro_f1)}; a linear model with month deltas is ${fmt(base.last_month_plus_deltas_linear.macro_f1)}.`;
  } else {
    const correct = cohort.filter((row) => row.predicted.h6 === row.actual.h6).length;
    const unchanged = cohort.filter((row) => row.actual.now === row.actual.h6).length;
    const changers = cohort.length - unchanged;
    const caught = cohort.filter((row) => row.actual.now !== row.actual.h6 && row.predicted.h6 === row.actual.h6).length;
    const rfLine = rf?.test_origin?.h6 ? ` Random Forest on the same snapshot is ${fmt(rf.test_origin.h6.macro_f1)} macro-F1.` : "";
    scoreLead.textContent = `On ${cohort.length} held-out whānau, looking six months past ${metrics.headline_origin.label}, the tier is right for ${correct}. ${unchanged} do not change tier, so carrying that month forward scores ${fmt(base.persistence.macro_f1)} macro-F1 (${pct(base.persistence.accuracy)} accuracy) against the transformer at ${fmt(test.h6.macro_f1)} (${pct(test.h6.accuracy)}).${rfLine} Of the ${changers} who change, the transformer calls ${caught}. A last-month linear model scores ${fmt(base.last_month_linear.macro_f1)}; with 3- and 6-month changes it scores ${fmt(base.last_month_plus_deltas_linear.macro_f1)}.`;
  }

  const table = el("table");
  const head = el("tr");
  ["Tier", "Support", "Recall", "F1"].forEach((label, i) => head.append(el("th", i ? "n" : null, label)));
  table.append(el("thead").appendChild(head).parentNode);
  const body = el("tbody");
  test.h6.labels.forEach((label, i) => {
    const row = el("tr");
    row.append(
      el("td", null, label),
      numericTd(String(test.h6.support[i]), supportTone(test.h6.support[i])),
      numericTd(pct(test.h6.recall[i]), metricTone(test.h6.recall[i])),
      numericTd(fmt(test.h6.f1[i]), metricTone(test.h6.f1[i])),
    );
    body.append(row);
  });
  table.append(body);
  const recallTitle = onRf ? "Recall by tier at six months (Random Forest)" : "Recall by tier at six months";
  scoreRecall.append(el("h3", null, recallTitle), table);
  scoreRecall.append(el("p", "section-note", `Same 200 whānau: nowcast macro-F1 ${fmt(test.now.macro_f1)}, +3 months ${fmt(test.h3.macro_f1)}, +12 months ${fmt(test.h12.macro_f1)}. Severe deprivation has single-digit support here, so that recall is a small count.`));
  setMatrixPanel("Confusion matrix", "Rows are the tier in the data. Columns are the forecast.");
  clear(matrixBody);
  matrixBody.append(matrix(test.h6.confusion, ["Severe", "Unstable", "At risk", "Assisted", "Stable"]));

  const fit = metrics.families;
  const through = metrics.headline_origin.forecast_through || metrics.headline_origin.forecast_year;
  const seedText = onRf
    ? `${rf.note} Seed ${metrics.seed} · ${fit.train_pool} train / ${fit.test} test · fit on ${fit.fit}. Window ${metrics.headline_origin.history}, forecast through ${through}.`
    : `Seed ${metrics.seed} · ${fit.train_pool} train / ${fit.test} test · seed ${metrics.inner_seed} holds out ${fit.validation} for early stopping · fit on ${fit.fit}. Window ${metrics.headline_origin.history}, forecast through ${through}.`;
  scoreFoot.append(el("p", "section-note", seedText));
  renderScoreExplain();
}

function metricBlock(perf) {
  const wrap = el("div", "metric-block");
  const grid = el("div", "metrics");
  [
    ["Accuracy", perf.accuracy],
    ["Precision", perf.precision_macro],
    ["Recall", perf.recall_macro],
    ["Specificity", perf.specificity_macro],
    ["F1", perf.f1_macro],
    ["AUC-ROC", perf.auc_macro],
  ].forEach(([label, value]) => {
    const card = el("div", "metric");
    const tone = value === null || value === undefined ? "" : metricTone(value);
    card.append(el("span", null, label), el("b", tone, value === null || value === undefined ? "—" : fmt(value)));
    grid.append(card);
  });
  wrap.append(grid);
  wrap.append(el("p", "section-note", "Macro averages across the five tiers. Recall is sensitivity. Specificity and AUC are one-versus-rest. A class with no cases in this snapshot has no AUC."));
  wrap.append(rocSvg(perf.roc));
  return wrap;
}

const ROC_X0 = 30;
const ROC_Y1 = 205;
const ROC_W = 185;
const ROC_H = 195;

function rocLineD(points) {
  return points.map(([fpr, tpr], i) => `${i ? "L" : "M"}${ROC_X0 + fpr * ROC_W} ${ROC_Y1 - tpr * ROC_H}`).join(" ");
}

function rocAreaD(points) {
  if (!points.length) return "";
  const last = points[points.length - 1];
  const first = points[0];
  return `${rocLineD(points)} L${ROC_X0 + last[0] * ROC_W} ${ROC_Y1} L${ROC_X0 + first[0] * ROC_W} ${ROC_Y1} Z`;
}

function rocPlotToRates(x, y) {
  const fpr = Math.max(0, Math.min(1, (x - ROC_X0) / ROC_W));
  const tpr = Math.max(0, Math.min(1, (ROC_Y1 - y) / ROC_H));
  return [fpr, tpr];
}

function rocEl(tag, className) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  if (className) node.setAttribute("class", className);
  return node;
}

function nearestRocPoint(points, fpr, tpr) {
  let best = points[0];
  let bestDist = Infinity;
  points.forEach((point) => {
    const dist = (point[0] - fpr) ** 2 + (point[1] - tpr) ** 2;
    if (dist < bestDist) {
      bestDist = dist;
      best = point;
    }
  });
  return best;
}

function rocSvg(curves) {
  const wrap = el("div", "roc-wrap roc-interactive");
  const block = el("div", "roc-block");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 240 240");
  svg.setAttribute("class", "roc");
  svg.setAttribute("role", "group");
  svg.setAttribute("aria-label", "ROC curves for the six-month forecast");
  const axis = document.createElementNS("http://www.w3.org/2000/svg", "path");
  axis.setAttribute("d", "M30 10 V205 H215");
  axis.setAttribute("class", "axis");
  svg.append(axis);
  const chance = document.createElementNS("http://www.w3.org/2000/svg", "path");
  chance.setAttribute("d", "M30 205 L215 10");
  chance.setAttribute("class", "chance roc-chance");
  chance.setAttribute("aria-label", "No-skill reference, AUC 0.5");
  svg.append(chance);
  const tone = getComputedStyle(document.documentElement);
  const colors = ["--severe", "--unstable", "--risk", "--subsidised", "--stable"].map((name) => tone.getPropertyValue(name).trim());
  const layers = rocEl("g", "roc-layers");
  const crosshair = rocEl("g", "roc-crosshair");
  const vGuide = rocEl("line", "roc-guide v");
  vGuide.setAttribute("y1", "10");
  vGuide.setAttribute("y2", String(ROC_Y1));
  const hGuide = rocEl("line", "roc-guide h");
  hGuide.setAttribute("x1", String(ROC_X0));
  hGuide.setAttribute("x2", "215");
  const marker = rocEl("circle", "roc-marker");
  marker.setAttribute("r", "4.5");
  crosshair.append(vGuide, hGuide, marker);
  const curveMeta = [];
  const legend = el("div", "roc-legend");
  curves.forEach((curve, index) => {
    if (!curve.points || !curve.points.length) return;
    const color = colors[index % colors.length];
    const group = rocEl("g", "roc-tier");
    group.dataset.index = String(index);
    const area = rocEl("path", "roc-area");
    area.setAttribute("d", rocAreaD(curve.points));
    area.setAttribute("fill", color);
    const line = rocEl("path", "roc-curve");
    line.setAttribute("d", rocLineD(curve.points));
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", color);
    line.setAttribute("stroke-width", "2.25");
    const hit = rocEl("path", "roc-hit");
    hit.setAttribute("d", rocLineD(curve.points));
    hit.setAttribute("stroke", color);
    hit.setAttribute("tabindex", "0");
    hit.setAttribute("role", "button");
    hit.setAttribute("aria-label", `${curve.name} ROC curve, AUC ${curve.auc === null || curve.auc === undefined ? "n/a" : fmt(curve.auc)}`);
    group.append(area, line, hit);
    layers.append(group);
    const legendItem = el("button", "roc-legend-btn");
    legendItem.type = "button";
    legendItem.dataset.index = String(index);
    legendItem.append(el("i", "swatch"), document.createTextNode(`${curve.name} ${curve.auc === null || curve.auc === undefined ? "n/a" : fmt(curve.auc)}`));
    legendItem.querySelector(".swatch").style.background = color;
    legend.append(legendItem);
    curveMeta.push(curve);
  });
  svg.append(layers, crosshair);
  const x = rocEl("text", "tick");
  x.setAttribute("x", "120");
  x.setAttribute("y", "222");
  x.textContent = "False positive rate";
  const y = rocEl("text", "tick");
  y.setAttribute("x", "8");
  y.setAttribute("y", "16");
  y.textContent = "True positive rate";
  svg.append(x, y);

  const key = el("div", "roc-key");
  [
    ["metric-recall", "TPR · recall (vertical guide)"],
    ["metric-precision", "FPR · one minus specificity (horizontal guide)"],
    ["metric-accuracy", "AUC · shaded area under curve"],
    ["metric-specificity", "Chance · no skill at 0.5"],
  ].forEach(([kind, text]) => {
    const chip = el("span", `roc-key-chip ${kind}`);
    chip.append(el("i", "swatch"), document.createTextNode(text));
    key.append(chip);
  });

  let focusIndex = null;
  let lastPointer = null;

  function placeCrosshair(fpr, tpr) {
    const cx = ROC_X0 + fpr * ROC_W;
    const cy = ROC_Y1 - tpr * ROC_H;
    vGuide.setAttribute("x1", String(cx));
    vGuide.setAttribute("x2", String(cx));
    hGuide.setAttribute("y1", String(cy));
    hGuide.setAttribute("y2", String(cy));
    marker.setAttribute("cx", String(cx));
    marker.setAttribute("cy", String(cy));
    crosshair.classList.add("show");
  }

  function hideCrosshair() {
    crosshair.classList.remove("show");
  }

  function rocTipNodes(curve, thresholdText) {
    const nodes = [
      el("p", "roc-tip-title", `${curve.name} · one-vs-rest AUC ${curve.auc === null || curve.auc === undefined ? "n/a" : fmt(curve.auc)}`),
      el("p", "roc-tip-line metric-accuracy", "Shaded area = AUC. A steeper curve hugging the top-left means more true positives before false positives."),
      el("p", "roc-tip-line metric-recall", "Vertical axis = true positive rate (recall for this tier)."),
      el("p", "roc-tip-line metric-precision", "Horizontal axis = false positive rate (one minus specificity for this tier)."),
      el("p", "roc-tip-line", thresholdText || "Move the pointer along the plot to inspect a threshold."),
    ];
    if (thresholdText) nodes[nodes.length - 1].classList.add("roc-threshold", "metric-recall");
    return nodes;
  }

  function showRocTip(nodes, event) {
    const [x, y] = pointerFromAnchor(null, event || lastPointer);
    showVizFloatTip(nodes, x, y, "roc-tip");
  }

  function clearRocFocus() {
    focusIndex = null;
    lastPointer = null;
    block.classList.remove("roc-active", "roc-chance-focus");
    layers.querySelectorAll(".roc-tier").forEach((tier) => tier.classList.remove("focus"));
    legend.querySelectorAll(".roc-legend-btn").forEach((btn) => btn.classList.remove("active"));
    hideCrosshair();
    hideVizFloatTip();
  }

  function focusCurve(index, event) {
    if (!curveMeta[index]) return;
    focusIndex = index;
    if (event) lastPointer = event;
    const curve = curveMeta[index];
    block.classList.add("roc-active");
    block.classList.remove("roc-chance-focus");
    layers.querySelectorAll(".roc-tier").forEach((tier) => tier.classList.toggle("focus", Number(tier.dataset.index) === index));
    legend.querySelectorAll(".roc-legend-btn").forEach((btn) => btn.classList.toggle("active", Number(btn.dataset.index) === index));
    showRocTip(rocTipNodes(curve), event);
  }

  function focusChance(event) {
    focusIndex = null;
    if (event) lastPointer = event;
    block.classList.add("roc-active", "roc-chance-focus");
    layers.querySelectorAll(".roc-tier").forEach((tier) => tier.classList.remove("focus"));
    legend.querySelectorAll(".roc-legend-btn").forEach((btn) => btn.classList.remove("active"));
    hideCrosshair();
    showRocTip([
      el("p", "roc-tip-title", "No-skill reference · AUC 0.5"),
      el("p", "roc-tip-line metric-specificity", "Random ranking of positives and negatives follows this dashed diagonal."),
      el("p", "roc-tip-line", "Curves above this line beat chance for that tier at some thresholds."),
    ], event);
  }

  function updateCrosshairFromPointer(event) {
    if (focusIndex === null) return;
    lastPointer = event;
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const plot = point.matrixTransform(svg.getScreenCTM().inverse());
    const [fpr, tpr] = rocPlotToRates(plot.x, plot.y);
    const curve = curveMeta[focusIndex];
    const [nfpr, ntpr] = nearestRocPoint(curve.points, fpr, tpr);
    placeCrosshair(nfpr, ntpr);
    const text = `Threshold readout: FPR ${pct(nfpr)} · TPR ${pct(ntpr)}.`;
    showRocTip(rocTipNodes(curve, text), event);
  }

  layers.querySelectorAll(".roc-hit").forEach((hit) => {
    const index = Number(hit.closest(".roc-tier").dataset.index);
    hit.addEventListener("mouseenter", (event) => focusCurve(index, event));
    hit.addEventListener("focus", (event) => focusCurve(index, event));
    hit.addEventListener("keydown", (event) => {
      if (event.key === "Escape") clearRocFocus();
    });
  });
  legend.querySelectorAll(".roc-legend-btn").forEach((btn) => {
    const index = Number(btn.dataset.index);
    btn.addEventListener("mouseenter", (event) => focusCurve(index, event));
    btn.addEventListener("focus", (event) => focusCurve(index, event));
    btn.addEventListener("click", (event) => focusCurve(index, event));
  });
  chance.addEventListener("mouseenter", (event) => focusChance(event));
  chance.addEventListener("focus", (event) => focusChance(event));
  chance.setAttribute("tabindex", "0");
  chance.setAttribute("role", "button");
  svg.addEventListener("mousemove", updateCrosshairFromPointer);
  wrap.addEventListener("mousemove", (event) => {
    if (!vizFloatTip || vizFloatTip.hidden || !wrap.contains(event.target)) return;
    positionVizFloatTip(event.clientX, event.clientY);
  });
  wrap.addEventListener("mouseleave", clearRocFocus);
  const hint = el("p", "viz-hint roc-hint", "Hover a tier curve or legend, then move across the plot to read FPR and TPR at a threshold. The fill is AUC (one-vs-rest).");
  block.append(svg, legend, key, hint);
  wrap.append(block);
  return wrap;
}

function matrixCellColors(count, max, row, col) {
  const tone = getComputedStyle(document.documentElement);
  if (count === 0) {
    return {
      background: "color-mix(in srgb, var(--line) 35%, transparent)",
      color: tone.getPropertyValue("--muted").trim(),
    };
  }
  const share = count / max;
  const isDiag = row === col;
  if (isDiag) {
    const leaf = tone.getPropertyValue("--metric-recall").trim() || "#87aa3e";
    const [r, g, b] = leaf.replace("#", "").match(/../g).map((part) => parseInt(part, 16));
    return {
      background: `rgba(${r}, ${g}, ${b}, ${0.22 + 0.62 * share})`,
      color: share > 0.5 ? tone.getPropertyValue("--bg").trim() : tone.getPropertyValue("--ink").trim(),
    };
  }
  const alert = tone.getPropertyValue("--severe").trim() || "#ee2e27";
  const [r, g, b] = alert.replace("#", "").match(/../g).map((part) => parseInt(part, 16));
  return {
    background: `rgba(${r}, ${g}, ${b}, ${0.14 + 0.48 * share})`,
    color: share > 0.45 ? tone.getPropertyValue("--bg").trim() : tone.getPropertyValue("--ink").trim(),
  };
}

function matrixFocusMetrics(confusion, row, col) {
  const n = confusion.reduce((sum, cells) => sum + cells.reduce((a, b) => a + b, 0), 0);
  const correct = confusion.reduce((sum, cells, i) => sum + cells[i], 0);
  const rowSum = confusion[row].reduce((a, b) => a + b, 0);
  const colSum = confusion.reduce((sum, cells) => sum + cells[col], 0);
  const tpRecall = confusion[row][row];
  const tpPrecision = confusion[col][col];
  let tn = 0;
  let fp = 0;
  confusion.forEach((cells, i) => {
    if (i === row) return;
    cells.forEach((count, j) => {
      if (j === row) fp += count;
      else tn += count;
    });
  });
  return {
    n,
    count: confusion[row][col],
    hit: row === col,
    accuracy: n ? correct / n : 0,
    recall: rowSum ? tpRecall / rowSum : 0,
    precision: colSum ? tpPrecision / colSum : 0,
    specificity: tn + fp ? tn / (tn + fp) : 0,
    recallTp: tpRecall,
    recallFn: rowSum - tpRecall,
    precisionTp: tpPrecision,
    precisionFp: colSum - tpPrecision,
    correct,
  };
}

function paintMatrixFocus(wrap, row, col) {
  wrap.classList.add("matrix-active");
  wrap.querySelectorAll(".cell").forEach((cell) => {
    cell.classList.remove("hit-recall", "hit-precision", "hit-accuracy", "hit-specificity-tn", "hit-specificity-fp", "focus");
    const r = Number(cell.dataset.row);
    const c = Number(cell.dataset.col);
    if (r === row) cell.classList.add("hit-recall");
    if (c === col) cell.classList.add("hit-precision");
    if (r === c) cell.classList.add("hit-accuracy");
    if (r !== row) {
      if (c === row) cell.classList.add("hit-specificity-fp");
      else cell.classList.add("hit-specificity-tn");
    }
    if (r === row && c === col) cell.classList.add("focus");
  });
}

function clearMatrixFocus(wrap) {
  wrap.classList.remove("matrix-active");
  wrap.querySelectorAll(".cell").forEach((cell) => {
    cell.classList.remove("hit-recall", "hit-precision", "hit-accuracy", "hit-specificity-tn", "hit-specificity-fp", "focus");
  });
}

function matrixTipNodes(labels, row, col, stats) {
  const actual = labels[row];
  const predicted = labels[col];
  const match = stats.hit ? "Forecast matches actual tier." : "Forecast does not match actual tier.";
  return [
    el("p", "matrix-tip-title", `${stats.count} whānau · actual ${actual} · forecast ${predicted}`),
    el("p", "matrix-tip-line", match),
    el("p", "matrix-tip-line metric-recall", `Recall (actual ${actual}): ${stats.recallTp} correct on the diagonal of this row, ${stats.recallFn} elsewhere → ${pct(stats.recall)}`),
    el("p", "matrix-tip-line metric-precision", `Precision (forecast ${predicted}): ${stats.precisionTp} correct in this column, ${stats.precisionFp} elsewhere → ${pct(stats.precision)}`),
    el("p", "matrix-tip-line metric-accuracy", `Accuracy (all tiers): ${stats.correct} on the diagonal of ${stats.n} → ${pct(stats.accuracy)}`),
    el("p", "matrix-tip-line metric-specificity", `Specificity (one-vs-rest for ${actual}): true negatives ${stats.tn}, false positives ${stats.fp} → ${pct(stats.specificity)}`),
  ];
}

function matrix(confusion, labels) {
  const shell = el("div", "matrix-wrap");
  const grid = el("div", "matrix matrix-interactive");
  const key = el("div", "matrix-key");
  [
    ["metric-recall", "Recall · actual tier row"],
    ["metric-precision", "Precision · forecast column"],
    ["metric-accuracy", "Accuracy · diagonal"],
    ["metric-specificity", "Specificity · other actuals"],
  ].forEach(([kind, text]) => {
    const chip = el("span", `matrix-key-chip ${kind}`);
    chip.append(el("i", "swatch"), document.createTextNode(text));
    key.append(chip);
  });
  const max = Math.max(...confusion.flat(), 1);
  grid.append(el("div", "h", ""));
  labels.forEach((label) => grid.append(el("div", "h", label)));
  confusion.forEach((row, i) => {
    grid.append(el("div", "lab", labels[i]));
    row.forEach((count, j) => {
      const cell = el("div", "cell", String(count));
      cell.dataset.row = String(i);
      cell.dataset.col = String(j);
      cell.tabIndex = 0;
      cell.setAttribute("role", "button");
      cell.setAttribute("aria-label", `${count} whānau, actual ${labels[i]}, forecast ${labels[j]}`);
      const colors = matrixCellColors(count, max, i, j);
      cell.style.background = colors.background;
      cell.style.color = colors.color;
      cell.addEventListener("focus", (event) => activateMatrixCell(grid, confusion, labels, i, j, event));
      grid.append(cell);
    });
  });
  grid.addEventListener("mouseover", (event) => {
    const cell = event.target.closest(".cell");
    if (!cell || !grid.contains(cell)) return;
    activateMatrixCell(grid, confusion, labels, Number(cell.dataset.row), Number(cell.dataset.col), event);
  });
  grid.addEventListener("mousemove", (event) => {
    if (!vizFloatTip || vizFloatTip.hidden) return;
    if (!event.target.closest(".cell")) return;
    positionVizFloatTip(event.clientX, event.clientY);
  });
  grid.addEventListener("mouseleave", () => {
    clearMatrixFocus(grid);
    hideVizFloatTip();
  });
  const hint = el("p", "viz-hint matrix-hint", "Hover a cell to see how it sits inside recall (row), precision (column), accuracy (diagonal), and specificity (other actual tiers).");
  shell.append(grid, key, hint);
  return shell;
}

function activateMatrixCell(grid, confusion, labels, row, col, event) {
  const stats = matrixFocusMetrics(confusion, row, col);
  let tn = 0;
  let fp = 0;
  confusion.forEach((cells, ri) => {
    if (ri === row) return;
    cells.forEach((value, ci) => {
      if (ci === row) fp += value;
      else tn += value;
    });
  });
  paintMatrixFocus(grid, row, col);
  const anchor = event?.target?.closest?.(".cell");
  const [x, y] = pointerFromAnchor(anchor, event);
  showVizFloatTip(matrixTipNodes(labels, row, col, { ...stats, tn, fp }), x, y, "matrix-tip");
}

function importanceRows(key, limit = 10) {
  const rows = metrics?.importance?.[key] || [];
  return rows.slice(0, limit).map((row) => ({
    name: row.name,
    domain: row.domain,
    sensitive: row.sensitive,
    description: model?.byName?.[row.name]?.description || "",
    weight: row.weight,
  }));
}

function explainChartKey() {
  const list = el("ul", "notes explain-key");
  [
    "Domain share — variable-selection weights rolled up by input domain (this whānau).",
    "Heatmap — encoder emphasis per history month (rows = inputs, columns = months).",
    "Attention — which timeline positions the forecast query uses (The call · 3 / 6 / 12 mo).",
    "What-if — Δ probability for bounded policy levers at six months (The call).",
    "Cohort bars — mean weights over held-out test whānau (below and Score tab).",
  ].forEach((line) => list.append(el("li", null, line)));
  return list;
}

function attentionBarsChart(labels, weights, subtitle) {
  const wrap = el("div", "attn-labeled-wrap");
  if (subtitle) wrap.append(el("p", "section-note", subtitle));
  const max = Math.max(...weights, 1e-9);
  const attnWrap = el("div", "attn-wrap");
  const attn = el("div", "attn");
  weights.forEach((weight, index) => {
    const bar = el("span");
    bar.style.height = `${Math.max(4, (weight / max) * 100)}%`;
    bar.style.background = index < 12 ? "var(--accent)" : "var(--risk)";
    bar.title = `${labels[index]} · ${weight.toFixed(3)}`;
    attn.append(bar);
  });
  attnWrap.append(attn);
  const xlab = el("div", "attn-xlabels");
  labels.forEach((label, index) => {
    const tick = el("span");
    const show = index < 12 ? index % 2 === 0 : index % 3 === 1;
    if (show) tick.textContent = prettyMonth(label, false);
    tick.title = label;
    xlab.append(tick);
  });
  wrap.append(attnWrap, xlab);
  return wrap;
}

function counterfactualChart(report) {
  const chart = el("div", "cf-chart");
  const maxAbs = Math.max(0.01, ...report.scenarios.map((row) => Math.abs(row.delta_top_probability)));
  report.scenarios.forEach((row) => {
    const line = el("div", "cf-chart-row");
    const label = el("span", "cf-label", row.label);
    label.title = row.note;
    const track = el("div", "cf-track");
    const fill = document.createElement("i");
    const delta = row.delta_top_probability;
    const width = (Math.abs(delta) / maxAbs) * 50;
    fill.style.width = `${width}%`;
    fill.style.background = delta >= 0 ? "var(--stable)" : "var(--risk)";
    if (delta < 0) {
      fill.style.marginLeft = `${50 - width}%`;
    } else {
      fill.style.marginLeft = "50%";
    }
    track.append(fill);
    line.append(label, track, el("span", "num", `${delta > 0 ? "+" : ""}${delta.toFixed(3)}`));
    chart.append(line);
  });
  chart.append(el("p", "viz-hint", "Centre is the baseline top-tier probability. Bars show ΔP for the forecast tier under each scenario."));
  return chart;
}

function renderScoreExplain() {
  if (!scoreExplainBody || !metrics?.importance) return;
  clear(scoreExplainBody);
  const n = metrics.families?.test ?? cohort.length;
  scoreExplainBody.append(
    barBlock(`Encoder selection · mean over ${n} test histories`, importanceRows("history", 10)),
    barBlock("Static selection · test cohort mean", importanceRows("static", 8)),
  );
  if (metrics.importance.future?.length) {
    scoreExplainBody.append(barBlock("Known-future selection · test cohort mean", importanceRows("future", 8)));
  }
  if (metrics.attention_h6?.length && metrics.attention_labels?.length) {
    scoreExplainBody.append(el("h4", null, "Mean attention at the six-month query"));
    scoreExplainBody.append(attentionBarsChart(
      metrics.attention_labels,
      metrics.attention_h6,
      "Teal: history months. Ochre: known-future months. Averaged over held-out whānau at the forecast origin.",
    ));
  }
  const ab = metrics.ablation_h6;
  if (ab) {
    scoreExplainBody.append(el("p", "section-note", `Input ablation (no retrain): macro-F1 at six months is ${fmt(ab.full.macro_f1)} with all inputs and ${fmt(ab.without_gambling_and_justice.macro_f1)} with gambling and justice cleared.`));
  }
}

function domainShareBlock(title, domains) {
  if (!domains?.length) return el("div");
  const wrap = el("div");
  wrap.append(el("h3", null, title));
  const bars = el("div", "bars domain-bars");
  const max = Math.max(...domains.map((row) => row.share));
  domains.slice(0, 6).forEach((row) => {
    const line = el("div", "bar-row");
    line.append(el("span", null, row.domain));
    const track = el("div", "bar");
    const fill = document.createElement("i");
    fill.style.width = `${(row.share / max) * 100}%`;
    fill.style.background = domainColor(row.domain);
    track.append(fill);
    line.append(track, el("span", "num", pct(row.share)));
    bars.append(line);
  });
  wrap.append(bars);
  return wrap;
}

function vsnHeatmap(block, title) {
  if (!block?.weights?.length) return el("div");
  const wrap = el("div", "vsn-heat-wrap");
  wrap.append(el("h3", null, title));
  const top = block.top_features.slice(0, 8);
  const nameToIndex = Object.fromEntries(block.feature_names.map((name, index) => [name, index]));
  const matrix = document.createElement("table");
  matrix.className = "vsn-heat";
  matrix.setAttribute("role", "grid");
  const head = document.createElement("tr");
  head.append(el("th", "feat", "Input"));
  block.month_labels.forEach((label) => head.append(el("th", "mo", prettyMonth(label, false))));
  matrix.append(head);
  let peak = 0;
  top.forEach((feat) => {
    const fi = nameToIndex[feat.name];
    block.weights.forEach((monthRow) => { peak = Math.max(peak, monthRow[fi] || 0); });
  });
  peak = peak || 1;
  top.forEach((feat) => {
    const fi = nameToIndex[feat.name];
    const tr = document.createElement("tr");
    if (feat.sensitive) tr.className = "sensitive";
    const label = el("td", "feat", feat.name.replaceAll("_", " "));
    label.title = feat.description;
    tr.append(label);
    block.weights.forEach((monthRow, monthIndex) => {
      const w = monthRow[fi] || 0;
      const cell = el("td", "cell");
      const intensity = w / peak;
      cell.style.background = `color-mix(in srgb, ${domainColor(feat.domain)} ${Math.round(18 + intensity * 72)}%, transparent)`;
      cell.title = `${block.month_labels[monthIndex]} · ${feat.name} · ${fmt(w)}`;
      tr.append(cell);
    });
    matrix.append(tr);
  });
  wrap.append(matrix);
  wrap.append(el("p", "section-note", "Each row is one input; columns are encoder months. Colour intensity is the variable-selection weight (association, not causation)."));
  return wrap;
}

function renderDrivers(output) {
  clear(driversBody);
  driversBody.append(explainChartKey());
  if (output?.selection) {
    driversBody.append(el("p", "section-note", "Weights for the whānau on the right. Amber marks a sensitive input. These are associations, not causes."));
    driversBody.append(domainShareBlock("History domains (average month)", output.selection.history.domains));
    if (output.selection.static?.domains?.length) {
      driversBody.append(domainShareBlock("Static domains", output.selection.static.domains));
    }
    driversBody.append(vsnHeatmap(output.selection.history, "History weights over time"));
    if (output.selection.future?.at_horizon?.[6]?.length) {
      driversBody.append(barBlock("Known-future inputs at the 6-month decoder step", output.selection.future.at_horizon[6].slice(0, 6)));
    }
    driversBody.append(barBlock("Strongest history inputs (mean)", output.variables.history.slice(0, 6)));
    driversBody.append(barBlock("Static inputs", output.variables.static.slice(0, 4)));
  } else if (output) {
    driversBody.append(el("p", "section-note", "Weights for the whānau on the right. Amber marks a sensitive input. These are associations, not causes."));
    driversBody.append(barBlock("This history", output.variables.history.slice(0, 6)));
    driversBody.append(barBlock("Static inputs for this whānau", output.variables.static.slice(0, 4)));
  }
  const nTest = metrics.families?.test ?? cohort.length;
  if (metrics.importance?.history?.length) {
    driversBody.append(barBlock(`Test cohort · mean encoder weights (${nTest} whānau)`, importanceRows("history", 8)));
  }
}

function barBlock(title, rows) {
  const wrap = el("div");
  wrap.append(el("h3", null, title));
  const bars = el("div", "bars");
  const max = Math.max(...rows.map((row) => row.weight));
  rows.forEach((row) => {
    const line = el("div", row.sensitive ? "bar-row sensitive" : "bar-row");
    line.append(el("span", null, row.name));
    const track = el("div", "bar");
    const fill = document.createElement("i");
    fill.style.width = `${(row.weight / max) * 100}%`;
    fill.style.background = domainColor(row.domain);
    track.append(fill);
    line.append(track, el("span", "num", fmt(row.weight)));
    bars.append(line);
  });
  wrap.append(bars);
  return wrap;
}

function cohortField(row, key) {
  if (key === "id") return row.id;
  if (key === "board") return row.local_board;
  if (key === "ethnicity") return row.ethnicity;
  if (key === "now") return row.actual.now;
  if (key === "h6actual") return row.actual.h6;
  if (key === "h6forecast") return row.predicted.h6;
  if (key === "prob") return row.probability_h6[row.predicted.h6 - 1];
  return "";
}

function cohortSortHint(col, dir) {
  if (col.sort === "text") return dir === "asc" ? "A to Z" : "Z to A";
  if (col.sort === "tier") return dir === "asc" ? "Group: severe to stable" : "Group: stable to severe";
  return dir === "asc" ? "Low to high" : "High to low";
}

function sortCohortRows(rows) {
  if (!cohortSort.key || !cohortSort.dir) return rows;
  const col = cohortColumns.find((item) => item.key === cohortSort.key);
  if (!col) return rows;
  const dir = cohortSort.dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const av = cohortField(a, col.key);
    const bv = cohortField(b, col.key);
    if (col.sort === "text") return dir * String(av).localeCompare(String(bv), undefined, { sensitivity: "base", numeric: true });
    return dir * (Number(av) - Number(bv));
  });
}

function toggleCohortSort(key) {
  const col = cohortColumns.find((item) => item.key === key);
  if (!col) return;
  if (cohortSort.key !== key) {
    cohortSort = { key, dir: col.sort === "number" ? "desc" : "asc" };
  } else if (cohortSort.dir === "asc") {
    cohortSort.dir = "desc";
  } else if (cohortSort.dir === "desc") {
    cohortSort = { key: null, dir: null };
  } else {
    cohortSort.dir = "asc";
  }
  paintCohortLists();
  updateCohortHeaderSort();
}

function cohortSortButton(col) {
  const th = el("th", col.className);
  const btn = el("button", "th-sort");
  btn.type = "button";
  const active = cohortSort.key === col.key;
  const dir = active ? cohortSort.dir : null;
  btn.title = active ? cohortSortHint(col, dir) : col.hint;
  btn.setAttribute("aria-sort", active ? (dir === "asc" ? "ascending" : "descending") : "none");
  btn.append(el("span", "th-label", col.label));
  btn.append(el("span", `sort-mark${active ? "" : " sort-idle"}`, active ? (dir === "asc" ? "↑" : "↓") : "⇅"));
  btn.addEventListener("click", (event) => {
    event.stopPropagation();
    toggleCohortSort(col.key);
  });
  if (active) th.classList.add("sorted");
  th.append(btn);
  return th;
}

function updateCohortHeaderSort() {
  const table = cohortTableBody?.closest("table");
  if (!table) return;
  table.querySelectorAll("thead th").forEach((th, index) => {
    const col = cohortColumns[index];
    const btn = th.querySelector(".th-sort");
    if (!col || !btn) return;
    const active = cohortSort.key === col.key;
    const dir = active ? cohortSort.dir : null;
    th.classList.toggle("sorted", active);
    btn.title = active ? cohortSortHint(col, dir) : col.hint;
    btn.setAttribute("aria-sort", active ? (dir === "asc" ? "ascending" : "descending") : "none");
    let mark = btn.querySelector(".sort-mark");
    if (!mark) {
      mark = el("span", "sort-mark");
      btn.append(mark);
    }
    mark.classList.toggle("sort-idle", !active);
    mark.textContent = active ? (dir === "asc" ? "↑" : "↓") : "⇅";
  });
}

function renderCohort() {
  clear(cohortBody);
  cohortBody.append(tierCompare());
  const scroller = el("div", "scroll");
  const table = el("table");
  const head = el("tr");
  const originLabel = prettyMonth(metrics.headline_origin.label);
  const sixLabel = prettyMonth(shiftMonth(metrics.headline_origin.label, 6));
  cohortColumns = [
    { key: "id", sort: "text", label: "Whānau", hint: "Sort A to Z, then Z to A" },
    { key: "board", sort: "text", label: "Board", hint: "Sort A to Z, then Z to A" },
    { key: "ethnicity", sort: "text", label: "Ethnicity", hint: "Sort A to Z, then Z to A" },
    { key: "now", sort: "tier", label: originLabel, hint: "Sort by tier group, severe to stable or stable to severe" },
    { key: "h6actual", sort: "tier", label: `${sixLabel} actual`, hint: "Sort by tier group, severe to stable or stable to severe" },
    { key: "h6forecast", sort: "tier", label: `${sixLabel} forecast`, hint: "Sort by tier group, severe to stable or stable to severe" },
    { key: "prob", sort: "number", label: "P", className: "n", hint: "Sort low to high, then high to low" },
  ];
  cohortColumns.forEach((col) => head.append(cohortSortButton(col)));
  table.append(el("thead").appendChild(head).parentNode);
  cohortTableBody = el("tbody");
  table.append(cohortTableBody);
  scroller.append(table);
  cohortBody.append(scroller);
  paintCohortLists();
}

function passesMode(row, mode) {
  const changed = row.actual.now !== row.actual.h6;
  const hit = row.predicted.h6 === row.actual.h6;
  if (mode === "Tier changed") return changed;
  if (mode === "Forecast missed") return !hit;
  if (mode === "Forecast matched") return hit;
  return true;
}

function matchingRows() {
  const q = whanauSearch.value.trim().toLowerCase();
  return cohort.filter((row) => {
    if (q && !`${row.id} ${row.local_board}`.toLowerCase().includes(q)) return false;
    return passesMode(row, whanauMode.value);
  });
}

function familyPayload(id) {
  const loaded = histories && histories[id];
  if (Array.isArray(loaded)) return { history: loaded };
  if (loaded && loaded.history) return loaded;
  const row = exampleById.get(id);
  if (!row) return null;
  const payload = { history: row.history };
  if (row.future_known) payload.future_known = row.future_known;
  return payload;
}

function tierMark(id, tone) {
  const pill = el("span", tone ? `pill ${tone}` : "pill fact");
  const dot = document.createElement("i");
  dot.style.background = TIER_COLOR[id];
  pill.append(dot, document.createTextNode(tierShort(id)));
  return pill;
}

function chanceCell(row) {
  const probability = row.probability_h6[row.predicted.h6 - 1];
  const wrap = el("span", "chance");
  const track = document.createElement("i");
  const fill = document.createElement("b");
  fill.style.width = `${probability * 100}%`;
  fill.style.background = row.predicted.h6 === row.actual.h6 ? "var(--stable)" : "var(--severe)";
  track.append(fill);
  wrap.append(track, el("span", null, pct(probability)));
  return wrap;
}

function paintCohortLists() {
  const rows = sortCohortRows(matchingRows());
  if (activeOption > rows.length - 1) activeOption = 0;
  if (cohortCount) {
    cohortCount.textContent = rows.length === 1 && rows[0].id === selectedId
      ? `${rows[0].id} loaded`
      : `${rows.length} shown`;
  }
  whanauClear.hidden = whanauSearch.value.trim() === "";
  whanauSearch.setAttribute("aria-expanded", listOpen ? "true" : "false");
  whanauList.hidden = !listOpen;
  clear(whanauList);
  if (!rows.length) {
    whanauSearch.removeAttribute("aria-activedescendant");
    const empty = el("li", "empty", "No whānau matches that id.");
    empty.setAttribute("role", "presentation");
    whanauList.append(empty);
  } else {
    if (listOpen && rows[activeOption]) whanauSearch.setAttribute("aria-activedescendant", `whanau-opt-${activeOption}`);
    else whanauSearch.removeAttribute("aria-activedescendant");
    rows.forEach((row, index) => {
      const option = el("li");
      option.id = `whanau-opt-${index}`;
      option.setAttribute("role", "option");
      option.setAttribute("aria-selected", index === activeOption ? "true" : "false");
      const board = el("span", "board", row.local_board);
      option.append(el("b", null, row.id), board, tierMark(row.predicted.h6, row.predicted.h6 === row.actual.h6 ? "hit" : "miss"));
      option.addEventListener("mousedown", (event) => {
        event.preventDefault();
        selectFamily(row, { fillSearch: true, scroll: true });
      });
      whanauList.append(option);
    });
    const active = listOpen ? whanauList.querySelector("[aria-selected='true']") : null;
    if (active) {
      const top = active.offsetTop;
      const bottom = top + active.offsetHeight;
      if (top < whanauList.scrollTop) whanauList.scrollTop = top;
      else if (bottom > whanauList.scrollTop + whanauList.clientHeight) {
        whanauList.scrollTop = bottom - whanauList.clientHeight;
      }
    }
  }
  if (!cohortTableBody) return;
  clear(cohortTableBody);
  rows.forEach((row) => {
    const tr = el("tr");
    const hit = row.predicted.h6 === row.actual.h6;
    if (row.id === selectedId) tr.classList.add("picked");
    tr.setAttribute("aria-selected", row.id === selectedId ? "true" : "false");
    const forecastCell = el("td");
    forecastCell.append(tierMark(row.predicted.h6, hit ? "hit" : "miss"));
    const probabilityCell = el("td", "n");
    probabilityCell.append(chanceCell(row));
    const nowCell = el("td");
    nowCell.append(tierMark(row.actual.now));
    const juneCell = el("td");
    juneCell.append(tierMark(row.actual.h6));
    tr.append(el("td", "wid", row.id), el("td", null, row.local_board), el("td", null, row.ethnicity), nowCell, juneCell, forecastCell, probabilityCell);
    tr.addEventListener("click", () => selectFamily(row, { fillSearch: true, scroll: true }));
    cohortTableBody.append(tr);
  });
}

function selectFamily(row, opts = {}) {
  if (!row) return;
  selectedId = row.id;
  if (opts.fillSearch) {
    whanauSearch.value = row.id;
    listOpen = false;
    activeOption = 0;
  }
  if (!passesMode(row, whanauMode.value)) whanauMode.value = "All whānau";
  const payload = familyPayload(row.id);
  const example = exampleById.get(row.id);
  formError.textContent = "";
  if (payload) {
    activeExample = example || { id: row.id, ...payload, actual: row.actual };
    jsonBox.value = JSON.stringify(payload, null, 2);
    lastClassifyPayload = payload;
    attentionHorizon = 6;
    paintResult(classify(model, payload), activeExample);
  } else {
    activeExample = { id: row.id, actual: row.actual };
    jsonBox.value = JSON.stringify(row, null, 2);
    paintPublished(row);
  }
  paintCohortLists();
  if (opts.scroll) document.querySelector("#call").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function paintPublished(row) {
  renderDrivers();
  const forecast = model.doc.tiers[row.predicted.h6 - 1];
  const snapshot = model.doc.tiers[row.actual.now - 1];
  const june = model.doc.tiers[row.actual.h6 - 1];
  const probability = row.probability_h6[row.predicted.h6 - 1];
  const runnerUp = Math.max(...row.probability_h6.filter((_, index) => index !== forecast.id - 1));
  const hit = row.predicted.h6 === row.actual.h6;
  document.querySelector("#flow-input").textContent = `${row.id}, ${row.local_board}. ${row.ethnicity}.`;
  document.querySelector("#flow-weights").textContent = "Weights appear once this history is on the page.";
  document.querySelector("#flow-attend").textContent = "Attention is drawn from the loaded twelve months.";
  document.querySelector("#flow-out").textContent = `${forecast.short}, ${pct(probability)}.`;
  clear(result);
  result.append(el("p", "kicker", `${row.id} · ${row.local_board}`));
  const pair = el("div", "pair");
  pair.append(
    tierCard("Six-month forecast", {
      tier_id: forecast.id,
      name: forecast.name,
      probability,
      margin: probability - runnerUp,
      low_confidence: probability < 0.4,
    }),
    factCard(prettyMonth(metrics.headline_origin.label, true), snapshot),
  );
  result.append(pair);
  const sixName = prettyMonth(shiftMonth(metrics.headline_origin.label, 6), true);
  result.append(el("p", null, `In the workbook, ${sixName} is ${june.name}. The forecast ${hit ? "matches" : "does not match"} that outcome.`));
  result.append(el("h3", null, "Six-month probabilities"));
  const probs = el("div", "prob");
  row.probability_h6.forEach((value, index) => {
    const tier = model.doc.tiers[index];
    const line = el("div", "prob-row");
    line.append(el("span", null, tier.short));
    const track = el("div", "track");
    const fill = document.createElement("i");
    fill.style.width = `${value * 100}%`;
    fill.style.background = TIER_COLOR[tier.id];
    track.append(fill);
    line.append(track, el("span", "num", pct(value)));
    probs.append(line);
  });
  result.append(probs);
  result.append(el("p", "section-note", "Published test forecast for this whānau. The month path and attention appear when the twelve-month history is in the bundle."));
}

function tierCompare() {
  const actual = [0, 0, 0, 0, 0];
  const predicted = [0, 0, 0, 0, 0];
  cohort.forEach((row) => {
    actual[row.actual.h6 - 1] += 1;
    predicted[row.predicted.h6 - 1] += 1;
  });
  const max = Math.max(...actual, ...predicted, 1);
  const wrap = el("div", "tier-bars");
  model.doc.tiers.forEach((tier, index) => {
    const row = el("div", "row");
    row.append(el("span", null, tier.short));
    ["actual", "pred"].forEach((kind) => {
      const count = kind === "actual" ? actual[index] : predicted[index];
      const meter = el("div", `meter ${kind}`);
      const fill = document.createElement("i");
      fill.style.width = `${(count / max) * 100}%`;
      fill.style.background = kind === "actual" ? "var(--accent-2)" : TIER_COLOR[tier.id];
      meter.append(fill);
      meter.title = `${count}`;
      row.append(meter);
    });
    wrap.append(row);
  });
  const key = el("div", "chart-key");
  const sixLabel = prettyMonth(shiftMonth(metrics.headline_origin.label, 6));
  key.append(el("span", "a", `${sixLabel} actual`), el("span", "p", `${sixLabel} forecast`));
  const block = el("div", "viz-block");
  block.append(wrap, key);
  return block;
}

function tierShort(id) {
  return model.doc.tiers[id - 1].short;
}

function domainColor(name) {
  const variable = {
    "Housing": "--d-housing",
    "Temporal": "--d-temporal",
    "Demographic": "--d-demographic",
    "Area": "--d-area",
    "Household": "--d-household",
    "Socio-economic": "--d-socio",
    "Service / Policy": "--d-service",
    "Health": "--d-health",
    "Justice": "--d-justice",
    "Behavioural": "--d-behaviour",
    "Macro & Events": "--d-macro",
  }[name];
  return variable ? `var(${variable})` : "var(--signal)";
}

function renderDictionary() {
  dictNote.textContent = "Domains and roles are the workbook’s Column_Domains sheet. Outcome components define the tier. Ethnicity is audit-only. Major event context is not a predictor.";
  const legend = document.querySelector("#domain-legend");
  clear(legend);
  clear(dictBody);
  const domains = [];
  model.doc.features.forEach((feature) => {
    let group = domains.find((item) => item.name === feature.domain);
    if (!group) {
      group = { name: feature.domain, features: [] };
      domains.push(group);
    }
    group.features.push(feature);
  });
  const grid = el("div", "domain-grid");
  domains.forEach((group) => {
    const swatch = el("i", `swatch ${DOMAIN_CLASS[group.name] || ""}`);
    const label = el("span");
    label.append(swatch, document.createTextNode(`${group.name} · ${group.features.length}`));
    legend.append(label);
    const block = el("div");
    const title = el("h3");
    title.append(el("i", `swatch ${DOMAIN_CLASS[group.name] || ""}`), document.createTextNode(group.name));
    block.append(title);
    group.features.forEach((feature) => {
      const chip = el("span", `chip ${DOMAIN_CLASS[feature.domain] || ""}`);
      chip.textContent = feature.name;
      chip.title = `${feature.role} · ${feature.description}`;
      block.append(chip);
    });
    grid.append(block);
  });
  dictBody.append(grid);
}

function factCard(label, tier) {
  const card = el("div", "card");
  card.style.borderTopColor = TIER_COLOR[tier.id];
  card.append(el("p", "kicker", label), el("p", "tier-name", tier.name));
  return card;
}

function renderAttentionBlock(output, mount) {
  const byH = output.attention_by_horizon || { 6: output.attention };
  const tabs = el("div", "horizon-tabs");
  [3, 6, 12].forEach((months) => {
    const btn = el("button", months === attentionHorizon ? "horizon-tab active" : "horizon-tab", `${months} mo`);
    btn.type = "button";
    btn.setAttribute("aria-pressed", months === attentionHorizon ? "true" : "false");
    btn.addEventListener("click", () => {
      attentionHorizon = months;
      clear(mount);
      mount.append(renderAttentionBlock(output, mount));
    });
    tabs.append(btn);
  });
  const slice = byH[String(attentionHorizon)] || output.attention;
  const wrap = el("div");
  wrap.append(
    tabs,
    attentionBarsChart(
      slice.labels,
      slice.weights,
      `Attention for the ${attentionHorizon}-month forecast query. Hover a bar for the exact weight.`,
    ),
  );
  return wrap;
}

function renderCounterfactualPanel(payload) {
  const wrap = el("div", "counterfactual-wrap");
  wrap.append(el("h3", null, "What-if at six months"));
  try {
    const report = counterfactuals(model, payload);
    const table = document.createElement("table");
    table.className = "counter-table";
    const head = document.createElement("tr");
    ["Scenario", "Forecast", "P(top)", "ΔP(top)", ""].forEach((label) => head.append(el("th", null, label)));
    table.append(head);
    report.scenarios.forEach((row) => {
      const tr = document.createElement("tr");
      const title = el("td", null, row.label);
      title.title = row.note;
      tr.append(title);
      const tier = el("td", row.tier_changed ? "cf-changed" : null, row.short);
      const delta = row.probability - report.baseline.probability;
      tr.append(tier, el("td", "num", pct(row.probability)), el("td", "num", `${delta > 0 ? "+" : ""}${delta.toFixed(3)}`));
      tr.append(el("td", "cf-flag", row.tier_changed ? "Tier shift" : "—"));
      table.append(tr);
    });
    wrap.append(el("p", "section-note", `Baseline: ${report.baseline.short} at ${pct(report.baseline.probability)}.`));
    wrap.append(counterfactualChart(report));
    wrap.append(table);
    wrap.append(el("p", "section-note", report.disclaimer));
  } catch (error) {
    wrap.append(el("p", "error", String(error.message || error)));
  }
  return wrap;
}

function paintResult(output, example) {
  renderDrivers(output);
  const top = output.variables.history[0];
  const domainLead = output.selection?.history?.domains?.slice(0, 2).map((row) => row.domain).join(" and ") || "";
  document.querySelector("#flow-weights").textContent = domainLead
    ? `Domains: ${domainLead}. Inputs: ${output.variables.history.slice(0, 3).map((row) => row.name.replaceAll("_", " ")).join(" · ")}`
    : output.variables.history.slice(0, 3).map((row) => row.name.replaceAll("_", " ")).join(" · ");
  document.querySelector("#flow-out").textContent = `${output.classification.short}, ${pct(output.classification.probability)}. Latest month: ${output.nowcast.short}.`;
  const attnSlice = (output.attention_by_horizon && output.attention_by_horizon["6"]) || output.attention;
  const peak = attnSlice.weights.map((weight, index) => [weight, attnSlice.labels[index]]).sort((a, b) => b[0] - a[0])[0];
  document.querySelector("#flow-attend").textContent = peak ? `Strongest month in this case: ${peak[1]}.` : "Attention over the 24 months.";
  document.querySelector("#flow-input").textContent = top ? `This case leans first on ${top.name.replaceAll("_", " ")}.` : "Static identity and place, the observed past, and a known future calendar.";
  clear(result);
  result.append(el("p", "kicker", example ? `Test whānau ${example.id}` : (output.whanau_id || "Uploaded history")));
  const pair = el("div", "pair");
  pair.append(tierCard("Six-month forecast", output.classification), tierCard("Latest month", output.nowcast));
  result.append(pair);
  if (output.origin_label) {
    result.append(el("p", null, `History ends ${output.origin_label}. The forecast months are ${output.forecasts["3"].label}, ${output.forecasts["6"].label} and ${output.forecasts["12"].label}.`));
  }
  if (example) {
    const actual = model.doc.tiers[example.actual.h6 - 1].name;
    const hit = example.actual.h6 === output.classification.tier_id;
    result.append(el("p", null, `In the workbook, the six-month tier is ${actual}. The forecast ${hit ? "matches" : "does not match"} that outcome.`));
  }

  result.append(el("h3", null, "Six-month probabilities"));
  const probs = el("div", "prob");
  output.classification.probabilities.forEach((row) => {
    const line = el("div", "prob-row");
    line.append(el("span", null, row.short));
    const track = el("div", "track");
    const fill = document.createElement("i");
    fill.style.width = `${row.probability * 100}%`;
    fill.style.background = TIER_COLOR[row.tier_id];
    track.append(fill);
    line.append(track, el("span", "num", pct(row.probability)));
    probs.append(line);
  });
  result.append(probs);

  result.append(el("h3", null, "Path of the next twelve months"));
  const path = el("div", "path");
  output.path.forEach((step) => {
    const cell = el("div", step.step === 3 || step.step === 6 || step.step === 12 ? "key" : "");
    cell.style.borderTop = `4px solid ${TIER_COLOR[step.tier_id]}`;
    cell.append(el("strong", null, step.label), document.createTextNode(step.short));
    path.append(cell);
  });
  result.append(path);

  const attnMount = el("div");
  attnMount.append(renderAttentionBlock(output, attnMount));
  result.append(el("h3", null, "Attention by forecast horizon"));
  result.append(attnMount);

  if (lastClassifyPayload) {
    result.append(renderCounterfactualPanel(lastClassifyPayload));
  }

  result.append(el("h3", null, "Strongest history inputs for this case"));
  const list = el("ul", "notes");
  output.variables.history.slice(0, 5).forEach((row) => {
    list.append(el("li", null, `${row.name} · ${row.domain} · weight ${fmt(row.weight)}`));
  });
  result.append(list);
  if (output.notes.length) {
    const notesScroll = el("div", "scroll notes-scroll");
    const notes = el("ul", "notes");
    output.notes.forEach((note) => notes.append(el("li", null, note)));
    notesScroll.append(notes);
    result.append(notesScroll);
  }
  result.append(el("p", "section-note", output.disclaimer));
}

function tierCard(label, packed) {
  const card = el("div", "card");
  card.style.borderTopColor = TIER_COLOR[packed.tier_id];
  card.append(el("p", "kicker", label), el("p", "tier-name", packed.name), el("p", null, `${pct(packed.probability)} · margin ${fmt(packed.margin)}`));
  if (packed.low_confidence) card.append(el("p", "section-note", "Low score. A caseworker should look at this case."));
  return card;
}

function jsonTypeLabel(value) {
  if (value === null) return "null";
  if (Array.isArray(value)) return `Array(${value.length})`;
  if (typeof value === "object") return `Object{${Object.keys(value).length}}`;
  return typeof value;
}

function jsonLeafText(value) {
  if (value === null) return "null";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "boolean") return value ? "true" : "false";
  return String(value);
}

function appendJsonTree(parent, key, value, depth = 0) {
  if (value !== null && typeof value === "object") {
    const details = document.createElement("details");
    details.className = "json-branch";
    details.open = depth < 2;
    const summary = document.createElement("summary");
    if (key !== null) summary.append(el("span", "json-key", key), document.createTextNode(": "));
    summary.append(el("span", "json-meta", jsonTypeLabel(value)));
    details.append(summary);
    const inner = el("div", "json-tree-inner");
    const entries = Array.isArray(value) ? value.map((entry, index) => [String(index), entry]) : Object.entries(value);
    entries.forEach(([childKey, childValue]) => appendJsonTree(inner, childKey, childValue, depth + 1));
    details.append(inner);
    parent.append(details);
    return;
  }
  const leaf = el("div", "json-leaf");
  if (key !== null) leaf.append(el("span", "json-key", key), document.createTextNode(": "));
  const kind = value === null ? "null" : typeof value;
  leaf.append(el("span", `json-value json-${kind}`, jsonLeafText(value)));
  parent.append(leaf);
}

function openJsonViewer() {
  jsonViewerNote.textContent = "";
  clear(jsonViewerTree);
  const trimmed = jsonBox.value.trim();
  if (!trimmed) {
    jsonViewerNote.textContent = "Paste or generate JSON first.";
    jsonViewer.showModal();
    return;
  }
  try {
    const data = trimmed.startsWith("{") || trimmed.startsWith("[") ? JSON.parse(trimmed) : payloadFromText(trimmed);
    appendJsonTree(jsonViewerTree, null, data);
    const months = Array.isArray(data) ? data.length : data?.history?.length;
    if (months) jsonViewerNote.textContent = `${months} month${months === 1 ? "" : "s"} in view. Expand nodes to inspect fields.`;
    jsonViewer.showModal();
  } catch (error) {
    jsonViewerNote.textContent = error instanceof SyntaxError
      ? "That text is not valid JSON."
      : (error.message || "Could not parse the pasted table.");
    jsonViewer.showModal();
  }
}

function payloadFromText(text) {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("Paste JSON or CSV first.");
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) return JSON.parse(trimmed);
  return csvToPayload(trimmed);
}

function csvToPayload(text) {
  const rows = parseCsv(text);
  if (rows.length < 2) throw new Error("CSV needs a header row and at least one month.");
  const header = rows[0].map((name) => name.trim());
  const history = rows.slice(1).map((cells) => {
    const record = {};
    header.forEach((name, index) => { if (name) record[name] = cells[index] ?? ""; });
    return record;
  });
  return history.length === 1 ? history[0] : { history };
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (quoted) {
      if (char === "\"" && text[i + 1] === "\"") { cell += "\""; i += 1; }
      else if (char === "\"") quoted = false;
      else cell += char;
    } else if (char === "\"") quoted = true;
    else if (char === ",") { row.push(cell); cell = ""; }
    else if (char === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; }
    else if (char !== "\r") cell += char;
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((line) => line.some((value) => String(value).trim() !== ""));
}

async function fileToPayload(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".xlsx")) return xlsxToPayload(await file.arrayBuffer());
  const text = await file.text();
  jsonBox.value = text;
  if (name.endsWith(".json")) return JSON.parse(text);
  return csvToPayload(text);
}

async function xlsxToPayload(buffer) {
  const files = await unzip(buffer);
  const sheetName = Object.keys(files).find((key) => key.startsWith("xl/worksheets/sheet"));
  if (!sheetName) throw new Error("That workbook has no sheet.");
  const shared = parseSharedStrings(files["xl/sharedStrings.xml"] || "");
  const rows = parseSheet(files[sheetName], shared);
  if (rows.length < 2) throw new Error("The first sheet needs a header row and one month.");
  const header = rows[0];
  const history = rows.slice(1).filter((cells) => cells.some((value) => String(value).trim() !== "")).map((cells) => {
    const record = {};
    header.forEach((name, index) => { if (name) record[name] = cells[index] ?? ""; });
    return record;
  });
  jsonBox.value = JSON.stringify(history.length === 1 ? history[0] : { history }, null, 2);
  return history.length === 1 ? history[0] : { history };
}

function parseSharedStrings(xml) {
  const strings = [];
  for (const item of xml.matchAll(/<si[\s\S]*?<\/si>/g)) {
    strings.push([...item[0].matchAll(/<t[^>]*>([\s\S]*?)<\/t>/g)].map((match) => decodeXml(match[1])).join(""));
  }
  return strings;
}

function parseSheet(xml, shared) {
  const rows = [];
  for (const row of xml.matchAll(/<row[^>]*>([\s\S]*?)<\/row>/g)) {
    const cells = [];
    for (const cell of row[1].matchAll(/<c([^>]*)>([\s\S]*?)<\/c>/g)) {
      const ref = (cell[1].match(/r="([A-Z]+)\d+"/) || [])[1] || "";
      const type = (cell[1].match(/t="([^"]+)"/) || [])[1] || "";
      const column = columnIndex(ref);
      let value = (cell[2].match(/<v>([\s\S]*?)<\/v>/) || [])[1] || "";
      if (type === "s") value = shared[Number(value)] || "";
      else if (type === "inlineStr") value = [...cell[2].matchAll(/<t[^>]*>([\s\S]*?)<\/t>/g)].map((match) => decodeXml(match[1])).join("");
      else value = decodeXml(value);
      cells[column] = value;
    }
    rows.push(Array.from(cells, (value) => value ?? ""));
  }
  return rows;
}

function columnIndex(ref) {
  let index = 0;
  for (const char of ref) index = index * 26 + (char.charCodeAt(0) - 64);
  return Math.max(0, index - 1);
}

function decodeXml(value) {
  return value.replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&amp;", "&").replaceAll("&quot;", "\"").replaceAll("&apos;", "'");
}

async function unzip(buffer) {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const files = {};
  let offset = 0;
  while (offset + 30 < bytes.length && view.getUint32(offset, true) === 0x04034b50) {
    const method = view.getUint16(offset + 8, true);
    const size = view.getUint32(offset + 18, true);
    const nameLen = view.getUint16(offset + 26, true);
    const extraLen = view.getUint16(offset + 28, true);
    const start = offset + 30 + nameLen + extraLen;
    const name = new TextDecoder().decode(bytes.subarray(offset + 30, offset + 30 + nameLen));
    const compressed = bytes.subarray(start, start + size);
    let raw = compressed;
    if (method === 8) {
      const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
      raw = new Uint8Array(await new Response(stream).arrayBuffer());
    } else if (method !== 0) throw new Error("This workbook uses a compression the page cannot read. Save it as CSV.");
    if (name.endsWith(".xml")) files[name] = new TextDecoder().decode(raw);
    offset = start + size;
  }
  return files;
}

function classifyPayload(payload) {
  activeExample = null;
  selectedId = null;
  whanauSearch.value = "";
  listOpen = false;
  lastClassifyPayload = payload;
  attentionHorizon = 6;
  paintResult(classify(model, payload), null);
  paintCohortLists();
}

function runText() {
  formError.textContent = "";
  try {
    classifyPayload(payloadFromText(jsonBox.value));
  } catch (error) {
    formError.textContent = error.message === "Unexpected end of JSON input" || error instanceof SyntaxError
      ? "That text is not valid JSON or CSV."
      : error.message;
  }
}

function fillRandomFamily() {
  if (!model) {
    formError.textContent = "The model is still loading.";
    return;
  }
  formError.textContent = "";
  try {
    const origin = metrics?.headline_origin?.time_idx ?? 24;
    const payload = randomFamilyHistory(model, origin);
    activeExample = null;
    selectedId = null;
    whanauSearch.value = "";
    listOpen = false;
    jsonBox.value = JSON.stringify(payload, null, 2);
    jsonBox.focus();
    paintCohortLists();
  } catch (error) {
    formError.textContent = error.message;
  }
}

document.querySelector("#run").addEventListener("click", runText);
document.querySelector("#random-family").addEventListener("click", fillRandomFamily);
document.querySelector("#view-json").addEventListener("click", openJsonViewer);
document.querySelector("#json-viewer-close").addEventListener("click", () => jsonViewer.close());
jsonViewer.addEventListener("cancel", (event) => {
  event.preventDefault();
  jsonViewer.close();
});
document.querySelector("#download-year").addEventListener("click", () => {
  const blob = new Blob([jsonBox.value], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = activeExample ? `${activeExample.id}.json` : "whanau.json";
  link.click();
  URL.revokeObjectURL(link.href);
});

const file = document.querySelector("#file");
const drop = document.querySelector("#drop");
file.addEventListener("change", async () => {
  if (!file.files[0]) return;
  formError.textContent = "";
  try {
    classifyPayload(await fileToPayload(file.files[0]));
  } catch (error) {
    formError.textContent = error.message;
  }
});
["dragover", "dragenter"].forEach((name) => drop.addEventListener(name, (event) => {
  event.preventDefault();
  drop.classList.add("over");
}));
["dragleave", "drop"].forEach((name) => drop.addEventListener(name, (event) => {
  event.preventDefault();
  drop.classList.remove("over");
}));
drop.addEventListener("drop", async (event) => {
  const dropped = event.dataTransfer.files[0];
  if (!dropped) return;
  formError.textContent = "";
  try {
    classifyPayload(await fileToPayload(dropped));
  } catch (error) {
    formError.textContent = error.message;
  }
});

boot().catch((error) => {
  scoreLead.textContent = `The model file did not load. ${error.message}`;
  [scoreStats, scoreViz, scoreRecall, scoreFoot].forEach(clear);
  clear(matrixBody);
});
