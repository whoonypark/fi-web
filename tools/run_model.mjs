// Used by verify.py: runs model.js on typed inputs and prints the results as JSON.
import { readFileSync } from "node:fs";
import { predict, readInputs } from "../model.js";

const model = JSON.parse(readFileSync(process.argv[2], "utf8"));
const cases = JSON.parse(readFileSync(0, "utf8"));
const results = cases.map((raw) => {
  const { values, errors } = readInputs(model, raw);
  return errors.length ? { errors } : predict(model, values);
});
process.stdout.write(JSON.stringify(results));
