"use strict";
const assert = require("node:assert/strict");
const { build, proposal, actions } = require("./docs/policy");
const model = require("./docs/intent.json");
const route = build(model);
const cases = [
  ["Cancel my order", 0],
  ["I want to cancel my order", 0],
  ["Please stop my order", 0],
  ["Exchange my order", 1],
  ["Change my shipping address", 2],
  ["Change quantity", 3],
  ["Change payment method", 4],
  ["Return my item", 5],
  ["Where is my order?", -1],
  ["What is my order status?", -1],
  ["Can I see the address on file?", -1],
  ["I already cancelled my order", -1],
  ["I no longer want to cancel my order", -1],
  ["Can you tell me if my order was cancelled?", -1],
  ["Can I return this item?", -1],
  ["What is the cost to change my shipping address?", -1],
  ["Cancel my order tomorrow", -1],
  ["Cancel and reorder", -1],
  ["Book a flight", -1],
  ["I don't want to cancel my order", -1],
  ["Please don't cancel my order", -1],
  ["", -1],
  ["243040", -1],
  ["cancel ".repeat(80), -1],
];
for (const [text, action] of cases) {
  const result = route(text);
  assert.equal(result.action, action, text);
  assert.equal(result.scores.length, 12);
  assert(Math.abs(result.scores.reduce((m, x) => m + x.p, 0) - 1) < 1e-9);
}
for (const [i, [name, key, value]] of actions.entries()) {
  assert.deepEqual(proposal(i, value), {
    order: "DEMO-1",
    tool: name,
    [key]: value,
  });
  assert.equal(proposal(i, "Arbitrary input"), null);
}
for (const i of [null, -1, "0", 8]) assert.equal(proposal(i, "Home"), null);
console.log(
  cases.length,
  "routing regressions plus mock argument checks passed",
);
