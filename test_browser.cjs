"use strict";
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const { actions } = require("./docs/policy");
const base = process.argv[2] || "http://127.0.0.1:8000/";
const probes = [
  ["Cancel my order", 0],
  ["Exchange my order", 1],
  ["Change my shipping address", 2],
  ["Change quantity", 3],
  ["Change payment method", 4],
  ["Return my item", 5],
  ["Please stop my order", 0],
  ["Where is my order?", -1],
  ["What is my order status?", -1],
  ["I already cancelled my order", -1],
  ["Can you tell me if my order was cancelled?", -1],
  ["I no longer want to cancel my order", -1],
  ["Can I return this item?", -1],
  ["What is the cost to change my shipping address?", -1],
  ["Cancel my order tomorrow", -1],
  ["Can I see the address on file?", -1],
  ["Book a flight", -1],
  ["Cancel and reorder", -1],
];
(async () => {
  const b = await chromium.launch({ channel: "chrome" });
  try {
    for (const width of [1360, 375]) {
      const p = await b.newPage({ viewport: { width, height: 960 } });
      p.setDefaultTimeout(15000);
      const errors = [];
      p.on("pageerror", (e) => errors.push(e.message));
      const start = Date.now();
      await p.goto(base);
      await p.waitForSelector(".rank");
      console.log(width, "px cold start", Date.now() - start, "ms");
      assert(
        await p.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      if (process.argv.includes("--screenshots")) {
        await p.screenshot({
          path: "assets/" + (width > 500 ? "desktop" : "mobile") + ".png",
          fullPage: true,
        });
      }
      const requests = [];
      p.on("request", (r) => requests.push(r.url()));
      for (const [text, i] of probes) {
        await p.fill("#q", text);
        await p.click("#route");
        assert.equal(
          await p.innerText("#decision"),
          i < 0 ? "No tool selected" : actions[i][0],
          text,
        );
        assert.equal(await p.isVisible("#confirm"), i >= 0);
        if (i < 0) continue;
        await p.selectOption("#arg", actions[i][3]);
        const shown = JSON.parse(await p.innerText("#preview"));
        assert.equal(shown[actions[i][1]], actions[i][3]);
        await p.click("#confirm");
        assert.deepEqual(JSON.parse(await p.innerText("#result")), {
          status: "Simulated",
          request: shown,
        });
        assert(!(await p.isVisible("#confirm")));
        await p.click("#route");
        await p.click("#reject");
        assert.equal(
          JSON.parse(await p.innerText("#result")).status,
          "Rejected",
        );
      }
      await p.fill("#q", "Cancel my order");
      await p.click("#route");
      await p.locator("#preview").evaluate((e) => {
        e.textContent = "changed";
      });
      await p.click("#confirm");
      assert.equal(JSON.parse(await p.innerText("#result")).status, "Rejected");
      await p.selectOption("#mode", "10");
      assert.match(await p.innerText("#cards"), /28 \/ 28/);
      for (const text of ["", "1234"]) {
        await p.fill("#q", text);
        assert(!(await p.isVisible("#confirm")));
        await p.click("#route");
        assert.match(await p.innerText("#message"), /Enter/);
      }
      assert.deepEqual(requests, []);
      assert.deepEqual(errors, []);
      console.log(
        probes.length,
        "routes + confirmation, rejection, tamper, policy and invalid input passed",
      );
      await p.close();
    }
    const p = await b.newPage();
    await p.route("**/intent.json", (r) => r.abort());
    await p.goto(base);
    await p.waitForSelector("#message:not(:empty)");
    assert(await p.isDisabled("#route"));
    assert(!(await p.isVisible("#confirm")));
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
