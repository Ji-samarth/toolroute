const rank = require("./docs/rank.js");
const model = require("./docs/model.json");
const assert = require("node:assert/strict");
const fs = require("node:fs");

for (const [text, index] of [
  ["Change my shipping address", 2],
  ["Cancel my order", 0],
  ["What is my order status?", 6],
  ["Exchange my order", 1],
  ["Change quantity", 3],
  ["Change payment method", 4],
  ["Return my item", 5]
]) {
  const [top] = rank(text, model);
  assert.equal(top.i,index);
  if (index !== 6) assert(top.p >= model.threshold);
}

let predicted = 0, correct = 0;
for (const row of fs.readFileSync("challenge.tsv","utf8").trim().split("\n")) {
  const [labels, text] = row.split("\t");
  const scores = rank(text, model);
  assert(Math.abs(scores.reduce((total,x)=>total+x.p,0)-1) < 1e-9);
  const {i,p} = scores[0];
  if (i !== 6 && p >= model.threshold) {
    predicted++;
    if (labels.includes(String(i))) correct++;
  }
}
const reference = require("./docs/results.json")["With cutoff"];
assert.equal(predicted, reference.predicted);
assert.equal(correct, reference.correct);
