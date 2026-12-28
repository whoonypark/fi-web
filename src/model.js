// Input checks, and the original hand-written AdaBoost calculation. The page now runs
// the ONNX model instead (score.js); predict() stays as an independent check for the tests.

const NUMBER = /^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?$/i;

// A score this close to the threshold counts as equal to it. The last digit of
// exp() can differ between Python and browsers; real score gaps are far larger.
export const TIE = 1e-12;

function checkField(field, text) {
  if (text === "") {
    return field.required ? { error: "Required." } : { value: null };
  }
  if (!NUMBER.test(text)) {
    return { error: "Enter a number, using a point for decimals and no other symbols." };
  }
  const value = Number(text);
  if (value > field.max && field.aboveMax) return { error: field.aboveMax };
  if (value < field.min || value > field.max) {
    return { error: `Must be between ${field.min} and ${field.max}.` };
  }
  if ((field.integer || field.choices) && !Number.isInteger(value)) {
    return { error: "Must be a whole number." };
  }
  return { value };
}

// raw: { variable name: text typed by the user }. Blank optional values become null.
export function readInputs(model, raw) {
  const values = {};
  const errors = [];
  for (const field of model.fields) {
    const { value, error } = checkField(field, String(raw[field.name] ?? "").trim());
    if (error) errors.push({ name: field.name, label: field.label, message: error });
    else values[field.name] = value;
  }
  return { values, errors };
}

function treeVote(tree, row) {
  let node = 0;
  while (tree.feature[node] >= 0) {
    node = row[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
  }
  return tree.vote[node];
}

// Blank -> median -> standardize -> AdaBoost -> threshold.
export function predict(model, values) {
  const medianUsed = [];
  const row = model.fields.map((field) => {
    let value = values[field.name];
    if (value === null || value === undefined) {
      value = field.median;
      medianUsed.push(field.name);
    }
    // scikit-learn trees compare 32-bit inputs with 64-bit thresholds.
    return Math.fround((value - field.mean) / field.scale);
  });

  let sum = 0;
  for (const tree of model.trees) sum += treeVote(tree, row) * tree.weight;
  const margin = sum / model.weight_sum;
  // AdaBoostClassifier.predict_proba for two classes: softmax([-margin, margin]).
  const score = margin >= 0 ? 1 / (1 + Math.exp(-2 * margin)) : Math.exp(2 * margin) / (1 + Math.exp(2 * margin));
  return { score, above: score >= model.threshold - TIE, medianUsed };
}
