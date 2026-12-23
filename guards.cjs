const { guardrail } = require("./docs/policy");
const fs = require("node:fs");
process.stdout.write(
  JSON.stringify(
    JSON.parse(fs.readFileSync(0, "utf8")).map((q) => Boolean(guardrail(q))),
  ),
);
