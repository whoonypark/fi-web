import { MODEL_FILE } from "./config.js";
import { predict, readInputs } from "./model.js";

const $ = (id) => document.getElementById(id);
const form = $("form");
let model;

function add(parent, tag, text, properties = {}) {
  const node = Object.assign(document.createElement(tag), properties);
  if (text) node.textContent = text;
  parent.append(node);
  return node;
}

function withUnit(value, field) {
  if (field.choices) return field.choices.find((c) => c.value === value)?.label ?? String(value);
  const rounded = String(Number(value.toPrecision(4)));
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

function showResult({ score, above, medianUsed }) {
  $("result").classList.toggle("above", above);
  $("decision").textContent = above ? "Above high-risk threshold" : "Below high-risk threshold";
  $("score").textContent = `Model score ${score.toFixed(4)}, threshold ${model.threshold.toFixed(4)}`;
  const replaced = model.fields.filter((f) => medianUsed.includes(f.name)).sort((a, b) => a.order - b.order);
  $("median-title").textContent = replaced.length
    ? `Replaced with the median (${replaced.length})`
    : "No values were replaced with the median";
  $("median-list").replaceChildren();
  for (const field of replaced) add($("median-list"), "li", `${field.label}: ${withUnit(field.median, field)}`);
  $("median-note").hidden = replaced.length === 0;
  reveal("result");
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  clearOutput();
  const { values, errors } = readInputs(model, Object.fromEntries(new FormData(form)));
  for (const field of model.fields) showFieldError(field.name, errors.find((e) => e.name === field.name)?.message ?? "");
  if (errors.length) showProblems(errors.sort((a, b) => fieldOrder(a) - fieldOrder(b)));
  else showResult(predict(model, values));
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
  const response = await fetch(MODEL_FILE, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${MODEL_FILE}: ${response.status}`);
  const loaded = await response.json();
  if (loaded.format !== "fi-web-model-1" || typeof loaded.demo !== "boolean") throw new Error("Unknown model format");
  model = loaded;
  if (model.demo) {
    document.title = `DEMO - ${document.title}`;
    $("demo-banner").hidden = false;
    $("demo-result").hidden = false;
  }
  [...model.fields].sort((a, b) => a.order - b.order).forEach(addField);
  $("optional-count").textContent = model.fields.filter((f) => !f.required).length;
  $("status").hidden = true;
  form.hidden = false;
}

start().catch((error) => {
  console.error(error);
  $("status").textContent = "The model file could not be loaded, so nothing can be calculated. Reload the page to try again.";
});
