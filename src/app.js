import { imputer, model, onnx, wasmGzip } from "embedded";
import { fillBlanks } from "./impute.js";
import { readInputs } from "./model.js";
import { loadScorer } from "./score.js";

const $ = (id) => document.getElementById(id);
const form = $("form");
let score;
let currentRun = 0;

const TEXT = imputer
  ? {
      replaced: (n) => `Replaced with MICE-style estimates (${n})`,
      none: "No values were replaced",
      note: "Each estimate was calculated from the other values by decision trees made for this page. This is not the imputation used in the study, so results with replaced values can differ from the study model.",
    }
  : {
      replaced: (n) => `Replaced with the median (${n})`,
      none: "No values were replaced with the median",
      note: "The study filled in missing values with a different method, so results with replaced values can differ from the study model.",
    };

function add(parent, tag, text, properties = {}) {
  const node = Object.assign(document.createElement(tag), properties);
  if (text) node.textContent = text;
  parent.append(node);
  return node;
}

function withUnit(value, field) {
  const rounded = String(Number(value.toPrecision(4)));
  if (field.choices) {
    // An estimate can fall between the choices, for example 0.13.
    return field.choices.find((c) => c.value === value)?.label
      ?? `${rounded} (${field.choices.map((c) => `${c.value} = ${c.label}`).join(", ")})`;
  }
  // A unit that starts with a digit is a score range such as "0-4".
  return field.unit && !/^\d/.test(field.unit) ? `${rounded} ${field.unit}` : rounded;
}

function addField(field) {
  const wrap = add($(field.required ? "required" : "optional"), "div", "", { className: "field" });
  const label = add(wrap, "label", field.label, { htmlFor: field.name });
  if (field.unit) add(label, "span", ` (${field.unit})`, { className: "unit" });

  let input;
  if (field.choices) {
    input = add(wrap, "select", "", { id: field.name, name: field.name });
    add(input, "option", "Unknown", { value: "" });
    for (const choice of field.choices) add(input, "option", choice.label, { value: String(choice.value) });
  } else {
    // Plain text on purpose: a number box hands back "" for bad text, which would look like a blank.
    input = add(wrap, "input", "", { id: field.name, name: field.name, type: "text", inputMode: field.integer ? "numeric" : "decimal" });
  }
  input.autocomplete = "off";
  input.required = field.required;
  if (field.help) add(wrap, "p", field.help, { className: "help", id: `${field.name}-help` });
  add(wrap, "p", "", { className: "error", id: `${field.name}-error`, hidden: true });
  input.setAttribute("aria-describedby", `${field.help ? `${field.name}-help ` : ""}${field.name}-error`);
}

function showFieldError(name, message) {
  const line = $(`${name}-error`);
  line.textContent = message;
  line.hidden = !message;
  $(name).setAttribute("aria-invalid", String(Boolean(message)));
}

function clearOutput() {
  currentRun += 1; // A calculation still running must not show its result.
  $("status").hidden = true;
  $("problems").hidden = true;
  $("result").hidden = true;
}

function reveal(id) {
  $(id).hidden = false;
  $(id).focus({ preventScroll: true });
  // Unlike focus(), this keeps the top of the box clear of the fixed notices.
  $(id).scrollIntoView({ block: "start" });
}

function showProblems(errors) {
  $("problems-title").textContent = `Not calculated. Check ${errors.length} ${errors.length === 1 ? "field" : "fields"}.`;
  $("problem-list").replaceChildren();
  for (const error of errors) {
    const link = add(add($("problem-list"), "li"), "a", `${error.label}: ${error.message}`, { href: `#${error.name}` });
    link.addEventListener("click", (event) => {
      event.preventDefault();
      $(error.name).focus();
    });
  }
  if (errors.some((e) => !model.fields.find((f) => f.name === e.name).required)) $("optional-section").open = true;
  reveal("problems");
}

function showResult({ score, above }, { values, replaced: names }) {
  $("result").classList.toggle("above", above);
  $("decision").textContent = above ? "Above high-risk threshold" : "Below high-risk threshold";
  $("score").textContent = `Model score ${score.toFixed(4)}, threshold ${model.threshold.toFixed(4)}`;
  $("score").dataset.score = score; // All digits, for the browser tests.
  const replaced = model.fields.filter((f) => names.includes(f.name)).sort((a, b) => a.order - b.order);
  $("replaced-title").textContent = replaced.length ? TEXT.replaced(replaced.length) : TEXT.none;
  $("replaced-list").replaceChildren();
  for (const field of replaced) {
    add($("replaced-list"), "li", `${field.label}: ${withUnit(values[field.name], field)}`).dataset.value = values[field.name];
  }
  $("replaced-note").textContent = TEXT.note;
  $("replaced-note").hidden = replaced.length === 0;
  reveal("result");
}

function showFailure(message) {
  $("status").textContent = message;
  $("status").hidden = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearOutput();
  const run = currentRun;
  const { values, errors } = readInputs(model, Object.fromEntries(new FormData(form)));
  for (const field of model.fields) showFieldError(field.name, errors.find((e) => e.name === field.name)?.message ?? "");
  if (errors.length) {
    showProblems(errors.sort((a, b) => fieldOrder(a) - fieldOrder(b)));
    return;
  }
  try {
    const filled = fillBlanks(model, imputer, values);
    const result = await score(filled.values);
    if (run === currentRun) showResult(result, filled);
  } catch (error) {
    console.error(error);
    if (run === currentRun) showFailure("The calculation failed, so there is no result. Reload the page to try again.");
  }
});

const fieldOrder = (error) => model.fields.find((f) => f.name === error.name).order;

// An old result must not stay next to changed inputs.
form.addEventListener("input", (event) => {
  clearOutput();
  showFieldError(event.target.name, "");
});

form.addEventListener("reset", () => {
  clearOutput();
  for (const field of model.fields) showFieldError(field.name, "");
});

async function start() {
  if (model.format !== "fi-web-model-1" || typeof model.demo !== "boolean") throw new Error("Unknown model format");
  if (model.demo) {
    document.title = `DEMO - ${document.title}`;
    $("demo-banner").hidden = false;
    $("demo-result").hidden = false;
  }
  const wasm = await new Response(new Blob([wasmGzip]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  score = await loadScorer(model, onnx, wasm);
  [...model.fields].sort((a, b) => a.order - b.order).forEach(addField);
  $("optional-count").textContent = model.fields.filter((f) => !f.required).length;
  if (imputer) $("blank-help").textContent = "Leave a field blank if the value is unknown. A blank is replaced with a MICE-style estimate calculated from the other values. If the true value is zero, enter 0.";
  $("status").hidden = true;
  form.hidden = false;
}

start().catch((error) => {
  console.error(error);
  showFailure("The model file could not be loaded, so nothing can be calculated. Reload the page to try again.");
});
