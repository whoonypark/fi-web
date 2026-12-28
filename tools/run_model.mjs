// Used by the Python checks: runs the original JavaScript calculation on typed inputs.
//     node tools/run_model.mjs model.json [imputer.json] < cases.json
import { readFileSync } from "node:fs";
import { fillBlanks } from "../src/impute.js";
import { predict, readInputs } from "../src/model.js";

const json = (file) => JSON.parse(readFileSync(file, "utf8"));
const model = json(process.argv[2]);
const imputer = process.argv[3] ? json(process.argv[3]) : null;
const results = json(0).map((raw) => {
  const { values, errors } = readInputs(model, raw);
  if (errors.length) return { errors };
  const filled = fillBlanks(model, imputer, values);
  // Without an imputer predict() fills the medians itself, exactly as before.
  const { score, above } = predict(model, imputer ? filled.values : values);
  return { score, above, replaced: filled.replaced, filled: model.fields.map((f) => filled.values[f.name]) };
});
process.stdout.write(JSON.stringify(results));
