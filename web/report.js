/** Methods figures — Auckland Council palette, Times New Roman, light panels. */

const AC = {
  ocean: "#1e3d51",
  shore: "#428fbf",
  shoreLight: "#6aa8cf",
  leaf: "#87aa3e",
  flower: "#ee2e27",
  warm: "#d4a85c",
  area: "#c96a52",
};

/** Single quoted value for valid SVG/CSS font-family attributes. */
const RP_FONT = "Times New Roman, Times, Georgia, serif";

const CHART = {
  bg: "#ffffff",
  fg: AC.ocean,
  muted: "#5a6d7a",
  grid: "#c5d0d8",
  barTrain: AC.ocean,
  barTest: AC.shore,
  barFit: AC.ocean,
  barVal: AC.shoreLight,
  barTestFill: "#ffffff",
  onDark: "#ffffff",
};

/** Tier hues aligned to council / stability legend (legible on white). */
const TIER_COLORS = [AC.flower, AC.area, AC.warm, AC.shore, AC.leaf];

const TIER_SHORT = ["T1 Severe", "T2 Unstable", "T3 At Risk", "T4 Assisted", "T5 Stable"];

const SPLIT_STYLE = {
  fit: { fill: AC.ocean, label: "Fit (training)", labelFill: CHART.onDark },
  validation: { fill: AC.shoreLight, label: "Validation (20% of train pool)", labelFill: CHART.onDark },
  test: { fill: CHART.barTestFill, stroke: AC.ocean, label: "Held-out test", labelFill: AC.ocean },
};

const BAR_PAIR_GAP = 52;

const RP_THRESH = { deltaHigh: 5, deltaMid: 2.5, f1Good: 0.7, f1Low: 0.35 };

function tdNum(text, extraClass = "") {
  const td = el("td", `rp-num ${extraClass}`.trim());
  td.textContent = text;
  return td;
}

function classDeltaPp(v) {
  const a = Math.abs(Number(v));
  if (!Number.isFinite(a)) return "";
  if (a >= RP_THRESH.deltaHigh) return "rp-flag rp-flag--high";
  if (a >= RP_THRESH.deltaMid) return "rp-flag rp-flag--mid";
  return "";
}

function classScore01(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "rp-muted-val";
  if (n >= RP_THRESH.f1Good) return "rp-good";
  if (n > 0 && n <= RP_THRESH.f1Low) return "rp-warn";
  if (n === 0) return "rp-zero";
  return "";
}

function classSupport(n) {
  const v = Number(n);
  if (v === 0) return "rp-zero";
  if (v <= 2) return "rp-warn";
  if (v >= 10) return "rp-good";
  return "";
}

function tdTier(label, index) {
  const td = el("td", "rp-tier-cell");
  const dot = el("i", "rp-tier-swatch");
  dot.style.background = TIER_COLORS[index];
  td.append(dot, document.createTextNode(label));
  return td;
}

function tierLabelColor(hex) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return lum > 0.52 ? AC.ocean : CHART.onDark;
}

/** Blend white → tier hue; higher share = stronger fill (not inverted). */
function tierHeatFill(hex, sharePct, scalePct) {
  const t = Math.min(1, Math.max(0, sharePct / scalePct));
  const r1 = parseInt(hex.slice(1, 3), 16);
  const g1 = parseInt(hex.slice(3, 5), 16);
  const b1 = parseInt(hex.slice(5, 7), 16);
  const mix = 0.18 + 0.82 * t;
  return `rgb(${Math.round(255 + (r1 - 255) * mix)}, ${Math.round(255 + (g1 - 255) * mix)}, ${Math.round(255 + (b1 - 255) * mix)})`;
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

function appendSvgMarkup(parent, svgString) {
  const holder = document.createElement("div");
  holder.innerHTML = svgString.trim();
  const node = holder.firstElementChild;
  if (node) parent.append(node);
  return node;
}

function fig(title, note, svgOrNode) {
  const figure = el("figure", "report-fig");
  figure.append(el("figcaption", null, title));
  if (typeof svgOrNode === "string") {
    appendSvgMarkup(figure, svgOrNode);
  } else {
    figure.append(svgOrNode);
  }
  if (note) figure.append(el("p", "fig-note", note));
  return figure;
}

function svgOpen(w, h) {
  return `<svg class="report-svg" viewBox="0 0 ${w} ${h}" role="img" xmlns="http://www.w3.org/2000/svg"><rect width="${w}" height="${h}" fill="${CHART.bg}" rx="6"/>`;
}

function tierLabels() {
  return TIER_SHORT;
}

function splitAllocationBar(diag, families, metrics) {
  const w = 680;
  const h = 132;
  const { fg, muted } = CHART;
  const fit = families.fit;
  const val = families.validation;
  const test = families.test;
  const total = fit + val + test;
  const cfg = metrics.split_config || {};
  const barY = 54;
  const barH = 34;
  const margin = 44;
  const inner = w - margin * 2;
  let x = margin;
  const parts = [
    [SPLIT_STYLE.fit.label, fit, SPLIT_STYLE.fit.fill, null, SPLIT_STYLE.fit.labelFill],
    [SPLIT_STYLE.validation.label, val, SPLIT_STYLE.validation.fill, null, SPLIT_STYLE.validation.labelFill],
    [SPLIT_STYLE.test.label, test, SPLIT_STYLE.test.fill, SPLIT_STYLE.test.stroke, SPLIT_STYLE.test.labelFill],
  ];
  let rects = "";
  parts.forEach(([, n, fill, stroke, countFill]) => {
    const seg = (n / total) * inner;
    const sw = stroke ? 1.5 : 0;
    rects += `<rect x="${x}" y="${barY}" width="${seg}" height="${barH}" fill="${fill}" stroke="${stroke || "none"}" stroke-width="${sw}"/>`;
    rects += `<text x="${x + seg / 2}" y="${barY + barH / 2 + 4}" text-anchor="middle" font-size="11" fill="${countFill}" font-family="${RP_FONT}" font-weight="700">${n}</text>`;
    x += seg;
  });
  const subtitle = cfg.n_whanau
    ? `${cfg.n_whanau} whānau · ${Math.round((cfg.train_fraction || 0.8) * 100)}% train pool / ${Math.round((cfg.test_fraction || 0.2) * 100)}% test · seed ${diag.seed ?? metrics.seed}`
    : `${total} whānau · seed ${diag.seed ?? metrics.seed}`;
  const legend = parts
    .map(([, , fill, stroke], i) => {
      const lx = margin + i * 215;
      const strokeAttr = stroke ? ` stroke="${stroke}"` : "";
      return `<rect x="${lx}" y="104" width="14" height="14" fill="${fill}"${strokeAttr}/><text x="${lx + 18}" y="115" font-size="10" fill="${fg}" font-family="${RP_FONT}">${parts[i][0]}</text>`;
    })
    .join("");
  return (
    svgOpen(w, h) +
    `<text x="${margin}" y="28" font-size="13" font-weight="700" fill="${fg}" font-family="${RP_FONT}">Whānau split (no tier stratification)</text>` +
    `<text x="${margin}" y="44" font-size="10" fill="${muted}" font-family="${RP_FONT}">${subtitle}. Validation is 20% of the train pool for early stopping only.</text>` +
    rects +
    legend +
    `</svg>`
  );
}

function groupedTierBars(block, labels) {
  const w = 680;
  const rowH = 30;
  const top = 64;
  const left = 128;
  const barW = 400;
  const colW = (barW - BAR_PAIR_GAP) / 2;
  const { fg, barTrain, barTest } = CHART;
  const max = Math.max(...block.train_pool, ...block.test, 1);
  const poolN = block.train_pool.reduce((a, b) => a + b, 0);
  const testN = block.test.reduce((a, b) => a + b, 0);
  const xTrain = left;
  const xTest = left + colW + BAR_PAIR_GAP;
  let body = "";
  labels.forEach((label, i) => {
    const y = top + i * rowH;
    body += `<text x="${left - 12}" y="${y + 16}" text-anchor="end" font-size="10" fill="${fg}" font-family="${RP_FONT}">${label}</text>`;
    const shareGap =
      poolN && testN
        ? Math.abs((block.train_pool[i] / poolN) * 100 - (block.test[i] / testN) * 100)
        : 0;
    [
      [block.train_pool, barTrain, xTrain, fg, false],
      [block.test, barTest, xTest, shareGap >= RP_THRESH.deltaHigh ? AC.flower : shareGap >= RP_THRESH.deltaMid ? AC.area : fg, shareGap >= RP_THRESH.deltaMid],
    ].forEach(([counts, fill, x0, numFill, emphasize]) => {
      const bw = (counts[i] / max) * (colW - 4);
      body += `<rect x="${x0}" y="${y}" width="${Math.max(bw, counts[i] ? 2 : 0)}" height="20" fill="${fill}" rx="2"/>`;
      const weight = emphasize ? ' font-weight="700"' : "";
      body += `<text x="${x0 + bw + 6}" y="${y + 14}" font-size="9" fill="${numFill}" font-family="${RP_FONT}"${weight}>${counts[i]}</text>`;
    });
  });
  const h = top + labels.length * rowH + 24;
  return (
    svgOpen(w, h) +
    `<text x="${left}" y="22" font-size="12" font-weight="700" fill="${fg}" font-family="${RP_FONT}">${block.label}: whānau counts by stability tier</text>` +
    `<rect x="${xTrain}" y="36" width="12" height="12" fill="${barTrain}" rx="1"/><text x="${xTrain + 16}" y="46" font-size="9" fill="${fg}" font-family="${RP_FONT}">Train pool (n=${poolN})</text>` +
    `<rect x="${xTest}" y="36" width="12" height="12" fill="${barTest}" rx="1"/><text x="${xTest + 16}" y="46" font-size="9" fill="${fg}" font-family="${RP_FONT}">Test (n=${testN})</text>` +
    body +
    `</svg>`
  );
}

function stackedCompare(block, labels) {
  const w = 700;
  const h = 230;
  const barW = 100;
  const stackH = 120;
  const gap = 56;
  const x0 = 200;
  const x1 = x0 + barW + gap;
  const { fg, muted } = CHART;
  const stacks = [
    ["Train pool", block.share_pct.train_pool],
    ["Test", block.share_pct.test],
  ];
  let svg = svgOpen(w, h);
  const maxDelta = block.max_abs_pp_vs_test;
  const deltaInk =
    maxDelta >= RP_THRESH.deltaHigh ? AC.flower : maxDelta >= RP_THRESH.deltaMid ? AC.area : fg;
  svg += `<text x="44" y="26" font-size="12" font-weight="700" fill="${fg}" font-family="${RP_FONT}">Tier composition (percent). Max |Δ| vs test: <tspan fill="${deltaInk}" font-weight="800">${maxDelta.toFixed(2)}</tspan> pp</text>`;
  stacks.forEach(([, shares], si) => {
    const x = si === 0 ? x0 : x1;
    let y = 52;
    shares.forEach((pct, ti) => {
      const color = TIER_COLORS[ti];
      const seg = (pct / 100) * stackH;
      if (seg < 0.5) return;
      svg += `<rect x="${x}" y="${y}" width="${barW}" height="${seg}" fill="${color}" rx="${ti === 4 ? 0 : 0}"/>`;
      const label = `${pct.toFixed(1)}%`;
      const inside = seg >= 15;
      const textFill = tierLabelColor(color);
      if (pct >= 0.5) {
        if (inside) {
          svg += `<text x="${x + barW / 2}" y="${y + seg / 2 + 4}" text-anchor="middle" font-size="9" font-weight="700" fill="${textFill}" font-family="${RP_FONT}">${label}</text>`;
        } else {
          svg += `<text x="${x + barW + 6}" y="${y + seg - 2}" font-size="8" fill="${fg}" font-family="${RP_FONT}">${label}</text>`;
        }
      }
      y += seg;
    });
    svg += `<text x="${x + barW / 2}" y="${52 + stackH + 18}" text-anchor="middle" font-size="10" font-weight="700" fill="${fg}" font-family="${RP_FONT}">${stacks[si][0]}</text>`;
  });
  labels.forEach((label, ti) => {
    const ly = 52 + ti * 22;
    svg += `<rect x="44" y="${ly}" width="12" height="12" fill="${TIER_COLORS[ti]}" rx="1"/>`;
    svg += `<text x="60" y="${ly + 10}" font-size="9" fill="${fg}" font-family="${RP_FONT}">${label}</text>`;
  });
  svg += `<text x="44" y="${h - 8}" font-size="8" fill="${muted}" font-family="${RP_FONT}">Solid fills use Auckland Council brand hues by tier.</text>`;
  svg += "</svg>";
  return svg;
}

function classWeightChart(diag, labels) {
  const counts = diag.class_counts_fit_windows;
  const weights = diag.class_weights_fit_windows;
  if (!counts || !weights) return null;
  const w = 680;
  const h = 200;
  const left = 100;
  const { fg, muted, barTrain, barFit } = CHART;
  const maxC = Math.max(...counts);
  const maxW = Math.max(...weights);
  let svg = svgOpen(w, h);
  svg += `<text x="44" y="24" font-size="12" font-weight="700" fill="${fg}" font-family="${RP_FONT}">Fit-window label counts and loss weights</text>`;
  labels.forEach((label, i) => {
    const y = 48 + i * 28;
    svg += `<text x="${left - 8}" y="${y + 13}" text-anchor="end" font-size="9" fill="${fg}" font-family="${RP_FONT}">${label}</text>`;
    const cW = (counts[i] / maxC) * 210;
    svg += `<rect x="${left}" y="${y}" width="${cW}" height="11" fill="${AC.shore}" rx="2"/>`;
    svg += `<text x="${left + cW + 5}" y="${y + 9}" font-size="8" fill="${fg}" font-family="${RP_FONT}">${counts[i].toLocaleString()}</text>`;
    const wW = (weights[i] / maxW) * 130;
    svg += `<rect x="${left + 300}" y="${y}" width="${wW}" height="11" fill="${AC.ocean}" rx="2"/>`;
    svg += `<text x="${left + 300 + wW + 5}" y="${y + 9}" font-size="8" fill="${fg}" font-family="${RP_FONT}">${weights[i].toFixed(3)}</text>`;
  });
  svg += `<text x="${left}" y="188" font-size="9" fill="${muted}" font-family="${RP_FONT}">Left: all fit windows (multi-origin). Right: √(n/freq) weights in cross-entropy (mean = 1).</text>`;
  svg += "</svg>";
  return svg;
}

function horizonHeatmap(diag, labels) {
  const rows = diag.fit_horizon_window_tiers;
  if (!rows?.length) return null;
  const cellW = 54;
  const cellH = 24;
  const left = 108;
  const top = 52;
  const w = left + labels.length * cellW + 90;
  const h = top + rows.length * cellH + 44;
  const { fg, grid } = CHART;
  const scalePct =
    Math.max(
      1,
      ...rows.flatMap((row) => row.share_pct),
    ) * 1.05;
  let svg = svgOpen(w, h);
  svg += `<text x="44" y="26" font-size="12" font-weight="700" fill="${fg}" font-family="${RP_FONT}">Tier prevalence by decoder month (fit windows)</text>`;
  labels.forEach((label, c) => {
    svg += `<text x="${left + c * cellW + cellW / 2}" y="${top - 8}" text-anchor="middle" font-size="8" fill="${fg}" font-family="${RP_FONT}">${label.replace(/^T\d\s*/, "")}</text>`;
  });
  rows.forEach((row, r) => {
    const y = top + r * cellH;
    svg += `<text x="${left - 10}" y="${y + 15}" text-anchor="end" font-size="9" fill="${fg}" font-family="${RP_FONT}">+${row.step}m</text>`;
    row.share_pct.forEach((pct, c) => {
      const x = left + c * cellW;
      const tierHex = TIER_COLORS[c];
      const fill = tierHeatFill(tierHex, pct, scalePct);
      const t = Math.min(1, pct / scalePct);
      const textFill = t >= 0.38 ? tierLabelColor(tierHex) : AC.ocean;
      const label = Number(pct).toFixed(pct > 0 && pct < 10 ? 2 : 1);
      svg += `<rect x="${x}" y="${y}" width="${cellW - 2}" height="${cellH - 2}" fill="${fill}" stroke="${grid}" stroke-width="0.75"/>`;
      svg += `<text x="${x + (cellW - 2) / 2}" y="${y + 15}" text-anchor="middle" font-size="9" font-weight="700" fill="${textFill}" font-family="${RP_FONT}">${label}</text>`;
    });
  });
  svg += `<text x="44" y="${h - 10}" font-size="8" fill="${CHART.muted}" font-family="${RP_FONT}">Darker cells = higher share within fit windows. Color follows tier (council palette).</text>`;
  svg += "</svg>";
  return svg;
}

function trainingCurves(history, metrics) {
  if (!history?.length) return null;
  const w = 680;
  const h = 210;
  const pad = { l: 52, r: 20, t: 32, b: 40 };
  const innerW = w - pad.l - pad.r;
  const innerH = h - pad.t - pad.b;
  const { fg, muted, grid, barTrain } = CHART;
  const maxEp = Math.max(...history.map((r) => r.epoch));
  const losses = history.map((r) => r.val_macro_f1_h6);
  const maxF1 = Math.max(...losses, 0.01);
  const minF1 = Math.min(...losses, 0);
  const bestF1 = metrics.best_val_macro_f1_h6 ?? Math.max(...losses);
  let bestEpoch = history[0]?.epoch ?? 1;
  history.forEach((row) => {
    if (row.val_macro_f1_h6 >= bestF1 - 0.0005) bestEpoch = row.epoch;
  });
  const points = history
    .map((row) => {
      const x = pad.l + ((row.epoch - 1) / Math.max(maxEp - 1, 1)) * innerW;
      const y = pad.t + innerH - ((row.val_macro_f1_h6 - minF1) / (maxF1 - minF1 || 1)) * innerH;
      return `${x},${y}`;
    })
    .join(" ");
  return (
    svgOpen(w, h) +
    `<text x="${pad.l}" y="22" font-size="12" font-weight="700" fill="${fg}" font-family="${RP_FONT}">Validation macro-F1 at six months (early stopping, inner seed ${metrics.inner_seed})</text>` +
    `<rect x="${pad.l}" y="${pad.t}" width="${innerW}" height="${innerH}" fill="none" stroke="${grid}"/>` +
    `<polyline fill="none" stroke="${barTrain}" stroke-width="2.25" points="${points}"/>` +
    history
      .map((row) => {
        const x = pad.l + ((row.epoch - 1) / Math.max(maxEp - 1, 1)) * innerW;
        const y = pad.t + innerH - ((row.val_macro_f1_h6 - minF1) / (maxF1 - minF1 || 1)) * innerH;
        const isBest = row.epoch === bestEpoch;
        const r = isBest ? 5 : 3.5;
        const fill = isBest ? AC.leaf : CHART.bg;
        const stroke = isBest ? AC.ocean : barTrain;
        const sw = isBest ? 2 : 1.5;
        return `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;
      })
      .join("") +
    `<text x="${pad.l}" y="${h - 10}" font-size="9" fill="${muted}" font-family="${RP_FONT}">Epoch</text>` +
    `<text x="14" y="${pad.t + innerH / 2}" font-size="9" fill="${muted}" font-family="${RP_FONT}" transform="rotate(-90 14 ${pad.t + innerH / 2})">Macro-F1</text>` +
    `</svg>`
  );
}

function balanceTable(diag) {
  const table = el("table", "report-table");
  const head = el("tr");
  ["Snapshot", "Train pool n", "Test n", "Max |Δ| tier % (pp)"].forEach((c) => head.append(el("th", null, c)));
  table.append(el("thead").appendChild(head).parentNode);
  const body = el("tbody");
  [
    [`Origin (${diag.at_origin.label})`, sum(diag.at_origin.train_pool), sum(diag.at_origin.test), diag.at_origin.max_abs_pp_vs_test],
    [`Six months (${diag.at_h6.label})`, sum(diag.at_h6.train_pool), sum(diag.at_h6.test), diag.at_h6.max_abs_pp_vs_test],
  ].forEach((row) => {
    const tr = el("tr");
    row.forEach((cell, ci) => {
      if (ci === 3 && typeof cell === "number") {
        tr.append(tdNum(cell.toFixed(2), classDeltaPp(cell)));
      } else {
        tr.append(el("td", null, typeof cell === "number" ? cell.toFixed(2) : String(cell)));
      }
    });
    body.append(tr);
  });
  table.append(body);
  return table;
}

function tierDeltaTable(block, labels) {
  const table = el("table", "report-table");
  const head = el("tr");
  ["Tier", "Train pool %", "Test %", "Δ (pp)"].forEach((c) => head.append(el("th", null, c)));
  table.append(el("thead").appendChild(head).parentNode);
  const body = el("tbody");
  labels.forEach((label, i) => {
    const tr = el("tr");
    const delta = block.delta_pp_vs_test[i];
    tr.append(
      tdTier(label, i),
      tdNum(block.share_pct.train_pool[i].toFixed(2)),
      tdNum(block.share_pct.test[i].toFixed(2)),
      tdNum((delta >= 0 ? "+" : "") + delta.toFixed(2), classDeltaPp(delta)),
    );
    body.append(tr);
  });
  table.append(body);
  return table;
}

function sum(arr) {
  return arr.reduce((a, b) => a + b, 0);
}

const ROC_X0 = 30;
const ROC_Y1 = 205;
const ROC_W = 185;
const ROC_H = 195;
const REPORT_CURVE = TIER_COLORS;

function matrixShortLabels(labels) {
  return labels.map((_, i) => TIER_SHORT[i] || labels[i].split("(")[0].trim());
}

function reportMatrixCellStyle(count, max, row, col) {
  if (count === 0) {
    return { background: "#f8fafc", color: "#94a3b8" };
  }
  const share = count / max;
  const isDiag = row === col;
  if (isDiag) {
    const alpha = 0.22 + 0.65 * share;
    return {
      background: `rgba(135, 170, 62, ${alpha})`,
      color: share > 0.45 ? CHART.onDark : AC.ocean,
      fontWeight: "700",
    };
  }
  const alpha = 0.18 + 0.55 * share;
  return {
    background: `rgba(238, 46, 39, ${alpha})`,
    color: share > 0.4 ? CHART.onDark : AC.ocean,
    fontWeight: "700",
  };
}

function reportConfusionMatrix(confusion, labels) {
  const short = matrixShortLabels(labels);
  const panel = el("div", "report-chart-panel");
  const grid = el("div", "report-matrix");
  const max = Math.max(...confusion.flat(), 1);
  grid.append(el("div", "h", ""));
  short.forEach((label) => grid.append(el("div", "h", label)));
  confusion.forEach((row, i) => {
    grid.append(el("div", "lab", short[i]));
    row.forEach((count, j) => {
      const cell = el("div", "cell", String(count));
      cell.classList.add(i === j && count > 0 ? "rp-matrix-hit" : count > 0 ? "rp-matrix-miss" : "rp-matrix-zero");
      const style = reportMatrixCellStyle(count, max, i, j);
      cell.style.background = style.background;
      cell.style.color = style.color;
      if (style.fontWeight) cell.style.fontWeight = style.fontWeight;
      grid.append(cell);
    });
  });
  panel.append(grid);
  panel.append(
    el(
      "p",
      "report-matrix-note",
      "Rows are actual tier; columns are TFT forecast at six months. Green = correct tier; red = misclassified whānau.",
    ),
  );
  return panel;
}

function rocLineD(points) {
  return points
    .map(([fpr, tpr], i) => `${i ? "L" : "M"}${ROC_X0 + fpr * ROC_W} ${ROC_Y1 - tpr * ROC_H}`)
    .join(" ");
}

function fmtAuc(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return Number(value).toFixed(3);
}

function reportRocChart(curves) {
  const w = 240;
  const h = 240;
  const { fg, muted, grid } = CHART;
  let svg = `<svg class="report-roc" viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<rect width="${w}" height="${h}" fill="${CHART.bg}" rx="4"/>`;
  svg += `<path d="M30 10 V205 H215" fill="none" stroke="${grid}" stroke-width="1.2"/>`;
  svg += `<path d="M30 205 L215 10" fill="none" stroke="${muted}" stroke-dasharray="3 3"/>`;
  const active = curves.filter((c) => c.points?.length);
  active.forEach((curve, index) => {
    const color = REPORT_CURVE[index % REPORT_CURVE.length];
    svg += `<path d="${rocLineD(curve.points)}" fill="none" stroke="${color}" stroke-width="2.25"/>`;
  });
  svg += `<text x="120" y="222" text-anchor="middle" font-size="10" fill="${fg}" font-family="${RP_FONT}">False positive rate</text>`;
  svg += `<text x="12" y="18" font-size="10" fill="${fg}" font-family="${RP_FONT}">True positive rate</text>`;
  svg += "</svg>";
  const wrap = el("div", "report-roc-wrap");
  const inner = document.createElement("div");
  inner.innerHTML = svg;
  wrap.append(inner.firstElementChild);
  const legend = el("div", "report-roc-legend");
  active.forEach((curve, index) => {
    const item = document.createElement("span");
    item.textContent = `${curve.name.split("(")[0].trim()} ${fmtAuc(curve.auc)}`;
    item.style.setProperty("--dot", REPORT_CURVE[index % REPORT_CURVE.length]);
    item.style.cssText += `;display:inline-flex;align-items:center;`;
    const dot = document.createElement("i");
    dot.style.cssText = `width:0.55rem;height:0.55rem;border-radius:99px;background:${REPORT_CURVE[index % REPORT_CURVE.length]};margin-right:0.3rem;display:inline-block;`;
    item.prepend(dot);
    legend.append(item);
  });
  wrap.append(legend);
  const panel = el("div", "report-chart-panel");
  panel.append(wrap);
  return panel;
}

function shiftMonth(label, months) {
  const [y, m] = label.split("-").map(Number);
  const idx = (y - 2021) * 12 + (m - 1) + months;
  const ny = 2021 + Math.floor(idx / 12);
  const nm = (idx % 12) + 1;
  return `${ny}-${String(nm).padStart(2, "0")}`;
}

function reportTierCompare(cohort, originLabel, tierNames) {
  const actual = [0, 0, 0, 0, 0];
  const predicted = [0, 0, 0, 0, 0];
  cohort.forEach((row) => {
    actual[row.actual.h6 - 1] += 1;
    predicted[row.predicted.h6 - 1] += 1;
  });
  const max = Math.max(...actual, ...predicted, 1);
  const wrap = el("div", "report-tier-bars");
  TIER_SHORT.forEach((short, index) => {
    const row = el("div", "row");
    const name = tierNames?.[index] || short.replace(/^T\d\s/, "");
    row.append(el("span", null, name));
    [
      ["actual", actual[index]],
      ["pred", predicted[index]],
    ].forEach(([kind, count]) => {
      const meter = el("div", `meter ${kind}`);
      const fill = document.createElement("i");
      fill.style.width = `${(count / max) * 100}%`;
      meter.append(fill);
      meter.title = String(count);
      row.append(meter);
    });
    wrap.append(row);
  });
  const six = shiftMonth(originLabel, 6);
  const key = el("div", "report-chart-key");
  key.append(el("span", "actual", `${six} actual`), el("span", "pred", `${six} forecast`));
  const panel = el("div", "report-chart-panel");
  panel.append(wrap, key);
  return panel;
}

function formatBytes(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  if (v >= 1e6) return `${(v / 1e6).toFixed(2)} MB`;
  if (v >= 1024) return `${(v / 1024).toFixed(1)} kB`;
  return `${v} B`;
}

function computeSummaryTable(fp) {
  const table = el("table", "report-table");
  const head = el("tr");
  ["Phase", "Metric", "Value"].forEach((c) => head.append(el("th", null, c)));
  table.append(el("thead").appendChild(head).parentNode);
  const body = el("tbody");
  const rt = fp.runtime || {};
  const tr = fp.training || {};
  const en = fp.energy_training_estimate || {};
  const py = fp.inference_pytorch || {};
  const js = fp.inference_portal_js || {};
  const rows = [
    ["Training", "Device", `${rt.device_name || rt.device || "—"} (${rt.device || "cpu"})`],
    ["Training", "Wall time", `${tr.wall_seconds ?? "—"} s · ${tr.epochs_ran ?? "—"} epochs`],
    ["Training", "Peak RAM (process)", tr.peak_rss_mb != null ? `${tr.peak_rss_mb} MB` : "—"],
    ["Training", "Fit windows", tr.fit_windows != null ? String(tr.fit_windows) : "—"],
    ["Training", "Learnable parameters", tr.parameters != null ? tr.parameters.toLocaleString() : "—"],
    ["Training", "Weight tensors", tr.weight_mib != null ? `${tr.weight_mib} MiB (float32)` : "—"],
    ["Training", "Est. energy", en.estimated_wh != null ? `~${en.estimated_wh} Wh (${en.estimated_kwh} kWh @ ${en.assumed_avg_watts} W avg.)` : "—"],
    ["Inference (Python)", "Forward pass", py.ms_per_whanau != null ? `${py.ms_per_whanau} ms / whānau (batch ${py.batch_size})` : "—"],
    ["Inference (Portal)", "classify() in browser", js.ms_per_classify != null ? `${js.ms_per_classify} ms / whānau` : js.error ? "see note" : "—"],
    ["Portal bundle", "model.json", formatBytes(fp.bundle_bytes?.["model.json"])],
    ["Portal bundle", "All JSON served", formatBytes(fp.bundle_bytes?.total_json_bytes)],
    ["Artifact", "tft.pt checkpoint", formatBytes(fp.bundle_bytes?.artifacts_tft_pt_bytes)],
  ];
  rows.forEach(([phase, metric, value]) => {
    const row = el("tr");
    row.append(el("td", null, phase), el("td", null, metric), tdNum(value, metric.includes("Est.") ? "rp-flag--mid" : ""));
    body.append(row);
  });
  table.append(body);
  return table;
}

function bundleFootprintBars(fp) {
  const bytes = fp.bundle_bytes || {};
  const items = [
    ["model.json (weights)", bytes["model.json"]],
    ["histories.json", bytes["histories.json"]],
    ["examples.json", bytes["examples.json"]],
    ["metrics.json", bytes["metrics.json"]],
  ].filter(([, v]) => v);
  if (!items.length) return null;
  const max = Math.max(...items.map(([, v]) => v));
  const w = 620;
  const rowH = 26;
  const left = 168;
  const barW = 380;
  const h = 56 + items.length * rowH;
  const { fg, muted, barTrain, barTest } = CHART;
  let svg = svgOpen(w, h);
  svg += `<text x="44" y="26" font-size="12" font-weight="700" fill="${fg}" font-family="${RP_FONT}">Published bundle size on disk (JSON)</text>`;
  items.forEach(([label, size], i) => {
    const y = 48 + i * rowH;
    const bw = Math.round(((size / max) * barW) * 100) / 100;
    const labelX = Math.round((left + bw + 8) * 100) / 100;
    svg += `<text x="${left - 10}" y="${y + 15}" text-anchor="end" font-size="9" fill="${fg}" font-family="${RP_FONT}">${label}</text>`;
    svg += `<rect x="${left}" y="${y}" width="${bw}" height="18" fill="${i === 0 ? barTrain : barTest}" rx="2"/>`;
    svg += `<text x="${labelX}" y="${y + 13}" font-size="9" fill="${fg}" font-family="${RP_FONT}">${formatBytes(size)}</text>`;
  });
  svg += `<text x="44" y="${h - 8}" font-size="8" fill="${muted}" font-family="${RP_FONT}">Browser downloads model.json once; inference is pure JavaScript (no PyTorch, no GPU).</text>`;
  svg += "</svg>";
  return svg;
}

function computeFootprintSection(fp) {
  const wrap = el("div", "report-compute");
  wrap.append(computeSummaryTable(fp));
  const bars = bundleFootprintBars(fp);
  if (bars) appendSvgMarkup(wrap, bars);
  if (fp.energy_note) {
    wrap.append(el("p", "fig-note", fp.energy_note));
  }
  if (fp.inference_portal_js?.error) {
    wrap.append(el("p", "fig-note", "Portal benchmark was not recorded in this bundle; rerun PYTHONPATH=src python -m housing_tft.resources --bundle web/model."));
  }
  return wrap;
}

function appendEvaluationFigures(root, metrics, cohort) {
  const h6 = metrics.test_origin?.h6;
  const perf = metrics.performance_h6;
  if (!h6) return;
  let figNum = 10;

  if (perf?.roc?.length) {
    root.append(
      fig(
        `Figure ${figNum}. ROC at six months (held-out test)`,
        `Macro AUC-ROC ${fmtAuc(perf.auc_macro)}. One curve per tier (one-vs-rest).`,
        reportRocChart(perf.roc),
      ),
    );
    figNum += 1;
  }

  if (h6.confusion?.length) {
    root.append(
      fig(
        `Figure ${figNum}. Confusion matrix at six months`,
        "Same 20 held-out whānau as the dashboard scorecard.",
        reportConfusionMatrix(h6.confusion, h6.labels),
      ),
    );
    figNum += 1;
  }

  if (cohort?.length) {
    root.append(
      fig(
        `Figure ${figNum}. Test whānau — tier counts at six months`,
        "Distribution of actual tiers vs TFT forecast on the held-out set (matches the dashboard cohort chart).",
        reportTierCompare(cohort, metrics.headline_origin.label, h6.labels?.map((l) => l.split("(")[0].trim())),
      ),
    );
  }
}

async function main() {
  const root = document.querySelector("#report-figures");
  const lede = document.querySelector("#report-lede");
  let metrics;
  let cohort = [];
  try {
    const [metricsRes, cohortRes] = await Promise.all([
      fetch("/model/metrics.json"),
      fetch("/model/cohort.json"),
    ]);
    metrics = await metricsRes.json();
    cohort = await cohortRes.json();
  } catch (error) {
    lede.textContent = `Could not load metrics.json: ${error.message}`;
    return;
  }
  const diag = metrics.split_diagnostics;
  if (!diag) {
    lede.textContent = "split_diagnostics is missing. Run: PYTHONPATH=src python -m housing_tft.split_report";
    return;
  }
  const families = diag.families;
  const labels = tierLabels();
  const cfg = metrics.split_config;
  lede.textContent = [
    metrics.panel,
    cfg ? `Train/test ${cfg.n_train}/${families.test} whānau on ${cfg.panel}.` : "",
    `Headline origin ${metrics.headline_origin.label} (time_idx ${metrics.headline_origin.time_idx}).`,
    "Splits are random by whānau id; tier balance is reported post hoc, not stratified.",
  ]
    .filter(Boolean)
    .join(" ");

  root.append(
    fig(
      "Figure 1. Whānau allocation",
      "Held-out test whānau are never used for fitting or early stopping.",
      splitAllocationBar(diag, families, metrics),
    ),
  );

  root.append(
    fig(
      `Figure 2. Tier distribution at origin (${diag.at_origin.label})`,
      "Counts at the forecast origin (one row per whānau).",
      groupedTierBars(diag.at_origin, labels),
    ),
  );

  const originStack = el("div", "report-grid-2");
  originStack.append(
    fig("Figure 3a. Relative tier mix at origin", null, stackedCompare(diag.at_origin, labels)),
    tierDeltaTable(diag.at_origin, labels),
  );
  root.append(fig("Figure 3. Train pool vs test balance at origin", null, originStack));

  root.append(
    fig(
      `Figure 4. Tier distribution at six-month horizon (${diag.at_h6.label})`,
      "Same whānau-level view at the month used for headline macro-F1.",
      groupedTierBars(diag.at_h6, labels),
    ),
  );

  const h6wrap = el("div", "");
  h6wrap.append(balanceTable(diag), tierDeltaTable(diag.at_h6, labels));
  root.append(fig("Figure 5. Balance summary", "Maximum single-tier gap in percentage points between train pool and test.", h6wrap));

  const cw = classWeightChart(diag, labels);
  if (cw) {
    root.append(
      fig(
        "Figure 6. Class imbalance in training windows",
        "Rare tiers receive higher loss weight; this does not enforce split balance.",
        cw,
      ),
    );
  }

  const heat = horizonHeatmap(diag, labels);
  if (heat) {
    root.append(fig("Figure 7. Decoder-month tier shares (fit split)", "Cell values are percent of labels at each forecast step.", heat));
  }

  const curves = trainingCurves(metrics.history, metrics);
  if (curves) {
    root.append(
      fig(
        "Figure 8. Early stopping on validation macro-F1",
        `Best validation macro-F1@h6: ${metrics.best_val_macro_f1_h6?.toFixed(3) ?? "—"} (${metrics.epochs_ran ?? "—"} epochs).`,
        curves,
      ),
    );
  }

  if (metrics.test_origin?.h6) {
    const h6 = metrics.test_origin.h6;
    const supportFig = el("table", "report-table");
    const head = el("tr");
    ["Tier", "Test support @ h6", "Recall", "F1"].forEach((c) => head.append(el("th", null, c)));
    supportFig.append(el("thead").appendChild(head).parentNode);
    const body = el("tbody");
    const perf = metrics.performance_h6?.per_class;
    h6.labels.forEach((label, i) => {
      const tr = el("tr");
      const f1 = perf?.[i]?.f1 ?? h6.f1[i];
      const recall = perf?.[i]?.recall ?? h6.recall[i];
      tr.append(
        tdTier(TIER_SHORT[i] || label, i),
        tdNum(String(h6.support[i]), classSupport(h6.support[i])),
        tdNum(`${(100 * recall).toFixed(1)}%`, classScore01(recall)),
        tdNum(f1.toFixed(3), classScore01(f1)),
      );
      body.append(tr);
    });
    supportFig.append(body);
    root.append(
      fig(
        "Figure 9. TFT performance on held-out test at six months",
        `Accuracy ${(100 * h6.accuracy).toFixed(1)}%; macro-F1 ${h6.macro_f1.toFixed(3)} (n=${families.test} whānau).`,
        supportFig,
      ),
    );
  }

  appendEvaluationFigures(root, metrics, cohort);

  if (metrics.compute_footprint) {
    root.append(
      fig(
        "Figure 13. Compute, memory, and energy footprint",
        "Training on the published 100-whānau panel (seed 42). Energy is an order-of-magnitude estimate from wall time and a typical device power draw—not a metered reading.",
        computeFootprintSection(metrics.compute_footprint),
      ),
    );
  }
}

main();