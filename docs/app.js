"use strict";
const $ = (id) => document.getElementById(id);
const percent = (value) => (100 * value).toFixed(1) + "%";
let route, stats, selection;

function invalidate() {
  selection = null;
  $("output").hidden = true;
  $("message").textContent = "";
  $("result").hidden = true;
  $("review").hidden = true;
  $("preview").textContent = "";
}

function preview() {
  if (!selection) return;
  const request = Router.proposal(selection.action, $("arg").value);
  $("preview").textContent = request ? JSON.stringify(request, null, 2) : "";
  $("confirm").disabled = !request;
}

function finish(confirmed) {
  if (!selection) return;
  const request = Router.proposal(selection.action, $("arg").value);
  const accepted =
    confirmed === true &&
    request &&
    selection.query === $("q").value &&
    selection.cost === $("mode").value &&
    JSON.stringify(request, null, 2) === $("preview").textContent;
  $("result").textContent = JSON.stringify(
    accepted ? { status: "Simulated", request } : { status: "Rejected" },
    null,
    2,
  );
  selection = null;
  $("review").hidden = true;
  $("state").textContent = accepted ? "Simulated" : "Rejected";
  $("why").textContent =
    "No real order changed. Route a request to start again.";
  $("result").hidden = false;
}

function scoreBars(scores) {
  // Only the static label table and model probabilities appear in this markup.
  return scores
    .map(
      ({ i, p }) =>
        '<div class="rank">' +
        Router.labels[i] +
        '<div class="track"><div style="width:' +
        percent(p) +
        '"></div></div><span>' +
        percent(p) +
        "</span></div>",
    )
    .join("");
}

function run() {
  invalidate();
  if (!route) return;
  const query = $("q").value,
    cost = $("mode").value;
  if (!/[a-z]/i.test(query) || query.length > 240) {
    $("message").textContent = "Enter a short English request with letters.";
    return;
  }
  const start = performance.now();
  const { scores, reason, action, threshold } = route(query, cost);
  const duration = performance.now() - start;
  $("timing").textContent =
    "Model + policy · " +
    (duration < 0.1 ? "<0.1" : duration.toFixed(1)) +
    " ms";
  $("output").hidden = false;
  $("scores").innerHTML = scoreBars(scores.slice(0, 5));
  $("allScores").innerHTML = scoreBars(scores);
  $("state").textContent = reason ? "Declined" : "Needs confirmation";
  $("state").className = reason ? "pause" : "";
  $("decision").textContent = reason
    ? "No tool selected"
    : Router.labels[action];
  $("why").textContent =
    reason ||
    "Cleared the " +
      percent(threshold) +
      " cutoff and policy checks. Choose a fictional argument before confirming.";
  $("review").hidden = Boolean(reason);
  $("clarify").hidden = !reason;
  if (reason) return;
  selection = { action, query, cost };
  const [, field, ...values] = Router.actions[action];
  $("field").textContent = field;
  $("arg").replaceChildren(...values.map((v) => new Option(v, v)));
  preview();
}

function showStats() {
  if (!stats) return;
  const cost = $("mode").value;
  const active = stats.sensitivity[cost];
  const cards = [
    ["Correct proposals", active.correct + " / " + active.predicted],
    ["Missed actions", 72 - active.correct + " / 72"],
    ["Coverage", percent(active.coverage)],
    ["False routes¹", active.unsupported + " / 72"],
  ];
  $("cards").innerHTML = cards
    .map(([label, value]) => "<div><b>" + value + "</b>" + label + "</div>")
    .join("");
  $("stats").replaceChildren();
  const methods = {
    ...stats.models,
    "Cautious policy": stats.sensitivity["10"],
  };
  for (const [name, row] of Object.entries(methods)) {
    const tr = $("stats").insertRow();
    tr.classList.toggle(
      "active",
      name === (cost === "2" ? "Full browser policy" : "Cautious policy"),
    );
    const cells = [
      name === "Full browser policy" ? "Balanced policy" : name,
      ...["precision", "recall", "microF1", "macroF1"].map((k) =>
        row[k].toFixed(3),
      ),
      percent(row.coverage),
      row.unsupported + "/72",
    ];
    for (const value of cells) tr.insertCell().textContent = value;
  }
}

$("arg").onchange = preview;
$("confirm").onclick = () => finish(true);
$("reject").onclick = () => finish(false);
$("q").oninput = invalidate;
$("mode").onchange = () => {
  showStats();
  run();
};
$("form").onsubmit = (event) => {
  event.preventDefault();
  run();
};

async function load() {
  const [model, report] = await Promise.all(
    ["intent", "evaluation"].map(async (name) => {
      const response = await fetch(name + ".json");
      if (!response.ok) throw Error("Missing static file");
      return response.json();
    }),
  );
  route = Router.build(model);
  window.previewRoute = route;
  stats = report;
  showStats();
  for (const row of stats.errors.filter((row) => row.proposed !== "decline")) {
    const li = document.createElement("li");
    li.textContent =
      "“" +
      row.query +
      "” → " +
      row.proposed +
      " (expected " +
      row.expected +
      ")";
    $("mistakes").append(li);
  }
  for (const example of [
    "Change my shipping address",
    "Order status",
    "Cancel my order",
    "I already returned this",
    "Cancel and reorder",
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = example;
    button.onclick = () => {
      $("q").value = example;
      run();
    };
    $("samples").append(button);
  }
  $("route").disabled = false;
  $("route").textContent = "Route request →";
  run();
}
load().catch(() => {
  $("message").textContent =
    "Could not load the model or benchmarks. Reload to retry.";
});
