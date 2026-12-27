// Input checks with a tiny hand-made model, so the expected answers are known.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { predict, readInputs } from "../model.js";

const { fields } = JSON.parse(readFileSync(new URL("./fields.json", import.meta.url), "utf8"));
const model = {
  fields: fields.map((f) => ({ ...f, mean: 0, scale: 1, median: f.min })),
  threshold: 0.5,
  weight_sum: 3,
  trees: [
    { weight: 2, feature: [1, -1, -1], threshold: [50, 0, 0], left: [1, -1, -1], right: [2, -1, -1], vote: [0, -1, 1] },
    { weight: 1, feature: [-1], threshold: [0], left: [-1], right: [-1], vote: [-1] },
  ],
};
const good = {
  en_1day_sum_cc: "1000", age: "60", day_index: "3", avg_liver: "0.5",
  stool_frequency_prev1d: "1", creatinine_max: "1.1", weight_admit: "70", grv_prev1d: "0",
};
const errorsFor = (change) => readInputs(model, { ...good, ...change }).errors.map((e) => e.name);

test("the eight required fields are enough", () => {
  assert.deepEqual(errorsFor({}), []);
});

test("each required field is reported when blank", () => {
  for (const name of Object.keys(good)) {
    assert.deepEqual(errorsFor({ [name]: "" }), [name]);
    assert.deepEqual(errorsFor({ [name]: "   " }), [name]);
  }
  assert.equal(readInputs(model, {}).errors.length, 8);
});

test("text that is not a plain number is refused, also in optional fields", () => {
  for (const text of ["abc", "1,000", "12 mL", "0x10", "1.2.3", "--5", "NaN", "Infinity", "1e999", "<b>1</b>"]) {
    assert.deepEqual(errorsFor({ en_1day_sum_cc: text }), ["en_1day_sum_cc"], text);
    assert.deepEqual(errorsFor({ platelet_avg: text }), ["platelet_avg"], text);
  }
});

test("range limits are inclusive and anything beyond is refused, for every field", () => {
  for (const field of fields) {
    assert.deepEqual(errorsFor({ [field.name]: String(field.min) }), []);
    assert.deepEqual(errorsFor({ [field.name]: String(field.max) }), []);
    assert.deepEqual(errorsFor({ [field.name]: String(field.min - 0.01) }), [field.name]);
    assert.deepEqual(errorsFor({ [field.name]: String(field.max + 0.01) }), [field.name]);
  }
  assert.deepEqual(errorsFor({ age: "17" }), ["age"]);
  assert.deepEqual(errorsFor({ avg_liver: "4.1" }), ["avg_liver"]);
});

test("whole-number fields refuse decimals; the liver score accepts them", () => {
  assert.deepEqual(errorsFor({ day_index: "2.5" }), ["day_index"]);
  assert.deepEqual(errorsFor({ mild_liver_disease: "0.5" }), ["mild_liver_disease"]);
  assert.deepEqual(errorsFor({ avg_liver: "2.75" }), []);
});

test("day 14 is accepted; day 15 is reported as outside the range of the model", () => {
  assert.deepEqual(errorsFor({ day_index: "14" }), []);
  const { errors } = readInputs(model, { ...good, day_index: "15" });
  assert.equal(errors.length, 1);
  assert.match(errors[0].message, /^Outside the range of the model/);
});

test("a blank is never read as zero", () => {
  assert.deepEqual(errorsFor({ grv_prev1d: "", stool_frequency_prev1d: "" }).sort(), ["grv_prev1d", "stool_frequency_prev1d"]);
  assert.equal(readInputs(model, good).values.emesis_amount_prev1d, null);
});

test("every problem is reported at once", () => {
  assert.deepEqual(errorsFor({ age: "", grv_prev1d: "-1", uo_24hr: "x" }).sort(), ["age", "grv_prev1d", "uo_24hr"]);
});

test("a zero is a value, a blank uses the median", () => {
  const { values } = readInputs(model, { ...good, emesis_amount_prev1d: "0" });
  const { medianUsed } = predict(model, values);
  assert.equal(medianUsed.length, 12);
  assert.ok(!medianUsed.includes("emesis_amount_prev1d") && !medianUsed.includes("grv_prev1d"));
});

test("hand-calculated score", () => {
  // age 60 > 50: votes +2 and -1, margin 1/3. age 50 is not above the split: margin -1.
  const older = predict(model, readInputs(model, good).values);
  assert.ok(Math.abs(older.score - 1 / (1 + Math.exp(-2 / 3))) < 1e-15 && older.above);
  const split = predict(model, readInputs(model, { ...good, age: "50" }).values);
  assert.ok(Math.abs(split.score - 1 / (1 + Math.exp(2))) < 1e-15 && !split.above);
});
