// Node runner for scripts/parity_sampling.py: apply the JS top-k/top-p
// filter to the given logits for each case and print the probabilities.
const fs = require("fs");
const { applyTopKTopP } = require("../web/tinymind.js");

const input = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const results = input.cases.map((c) => {
  const filtered = applyTopKTopP(input.logits.slice(), c.top_k ?? null, c.top_p ?? null);
  const exps = filtered.map((x) => Math.exp(x - Math.max(...filtered)));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / sum);
});
console.log(JSON.stringify({ results }));
