"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
const { build } = require("./docs/policy");
const model = require("./docs/intent.json");
const oldRank = require("./docs/rank");
const oldModel = require("./docs/model.json");
const route = build(model);
const { word, char, reference, summary } = JSON.parse(
  fs.readFileSync(0, "utf8"),
);
const rows = fs
  .readFileSync("fixtures/holdout.tsv", "utf8")
  .trim()
  .split("\n")
  .map((line) => {
    const [name, query] = line.split("\t");
    const y = model.labels.indexOf(name);
    assert(y >= 0);
    return { name, query, y };
  });
function metrics(predictions) {
  const confusion = Array.from({ length: 7 }, () => Array(7).fill(0));
  const refusals = {};
  let miss = 0,
    errors = 0,
    correct = 0,
    predicted = 0,
    total = 0,
    unsupported = 0;
  for (const [j, { y, name }] of rows.entries()) {
    const p = predictions[j];
    const selected = p >= 0 && p < 6;
    confusion[Math.min(y, 6)][selected ? p : 6]++;
    if (y >= 6) {
      refusals[name] = (refusals[name] || 0) + Number(selected);
      unsupported += Number(selected);
    } else {
      total++;
      if (!selected) miss++;
    }
    if (selected) {
      predicted++;
      if (p === y) correct++;
      else errors++;
    }
  }
  let macro = 0;
  for (let k = 0; k < 6; k++) {
    const truth = confusion[k].reduce((a, b) => a + b);
    const proposed = confusion.reduce((a, row) => a + row[k], 0);
    macro += (2 * confusion[k][k]) / (truth + proposed) / 6;
  }
  const r = (n) => +n.toFixed(4);
  return {
    predicted,
    correct,
    unsupported,
    coverage: r(predicted / rows.length),
    precision: r(correct / Math.max(1, predicted)),
    recall: r(correct / total),
    microF1: r((2 * correct) / (predicted + total)),
    macroF1: r(macro),
    loss: 2 * errors + miss,
    refusals,
    confusion,
  };
}
const outcomes = rows.map(({ query }, j) => {
  const result = route(query);
  for (const { i, p } of result.scores)
    assert(Math.abs(reference[j][i] - p) < 1e-9);
  return result;
});
summary.models = {
  "Earlier character model": metrics(
    rows.map(({ query }) => oldRank(query, oldModel)[0].i),
  ),
  "Word features": metrics(word),
  "Character features": metrics(char),
  "Blended model": metrics(outcomes.map((r) => r.top)),
  "With calibrated cutoff": metrics(outcomes.map((r) => r.selective)),
  "Full browser policy": metrics(outcomes.map((r) => r.action)),
};
summary.sensitivity = {};
for (const cost of Object.keys(model.choices)) {
  summary.sensitivity[cost] = metrics(
    rows.map(({ query }) => route(query, cost).action),
  );
}
summary.errors = rows.flatMap(({ name, query, y }, j) => {
  const { top, action, reason } = outcomes[j];
  if (action === (y >= 6 ? -1 : y)) return [];
  return [
    {
      query,
      expected: name,
      top: model.labels[top],
      proposed: model.labels[action] || "decline",
      reason,
    },
  ];
});
summary.confusion12 = Array.from({ length: 12 }, () => Array(12).fill(0));
rows.forEach(({ y }, j) => summary.confusion12[y][outcomes[j].top]++);
fs.writeFileSync(
  "docs/evaluation.json",
  JSON.stringify(summary, null, 2) + "\n",
);
