// Put the page, the ONNX model, ONNX Runtime Web and the imputer into one HTML file that
// opens with a double click and never uses the network.
//
//     node tools/build_html.mjs demo     -> index.html (practice model, for GitHub Pages)
//     node tools/build_html.mjs study    -> private/share/ (real model, never committed)
//
// Base64 only turns the files into text. Anyone who has the HTML file can take the model out.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { constants, gzipSync } from "node:zlib";
import { build as bundle } from "esbuild";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const ORT = join(ROOT, "node_modules", "onnxruntime-web");
const read = (...path) => readFileSync(join(ROOT, ...path), "utf8");
const today = () => new Date().toLocaleDateString("sv-SE"); // YYYY-MM-DD, local time

function check(condition, message) {
  if (!condition) throw new Error(`STOPPED: ${message}`);
}

function swap(text, old, replacement) {
  check(text.split(old).length === 2, `expected exactly one: ${old.slice(0, 60)}`);
  return text.replace(old, () => replacement);
}

export function loadParts(target) {
  const demo = target === "demo";
  const name = demo ? ".demo" : "";
  const method = JSON.parse(read("config.json"))[target];
  check(["median", "mice"].includes(method), `config.json: ${target} must be "median" or "mice"`);
  const model = JSON.parse(read(`model${name}.json`));
  const onnx = readFileSync(join(ROOT, `model${name}.onnx`));
  check(model.demo === demo, `model${name}.json is not the ${target} model`);
  check(onnx.includes(model.checkpoint_sha256), "the ONNX file and the JSON file come from different checkpoints");

  let imputer = null;
  if (method === "mice") {
    check(existsSync(join(ROOT, `imputer${name}.json`)), `config.json asks for "mice", but imputer${name}.json is missing`);
    imputer = JSON.parse(read(`imputer${name}.json`));
    const optional = model.fields.filter((f) => !f.required).map((f) => f.name);
    const steps = Array.from({ length: imputer.iterations }, () => imputer.order).flat();
    check(imputer.format === "fi-web-imputer-1" && imputer.demo === demo, `imputer${name}.json is not a ${target} imputer`);
    check(imputer.features.join() === model.fields.map((f) => f.name).join(), "the imputer uses another variable order");
    check([...imputer.order].sort().join() === optional.sort().join(), "the imputer does not cover the optional inputs");
    check(imputer.models.map((m) => m.variable).join() === steps.join(), "the imputer models are not in the filling order");
  }
  return { target, model, onnx, imputer };
}

// The page needs the fields and the threshold; the trees are in the ONNX file.
function pageModel({ trees, weight_sum, ...rest }) {
  return rest;
}

export async function buildPage({ target, model, onnx, imputer }) {
  const wasm = readFileSync(join(ORT, "dist", "ort-wasm-simd-threaded.wasm"));
  const files = {
    model: ["json", JSON.stringify(pageModel(model))],
    imputer: ["json", JSON.stringify(imputer && { features: imputer.features, models: imputer.models })],
    onnx: ["binary", onnx],
    wasmGzip: ["binary", gzipSync(wasm, { level: constants.Z_BEST_COMPRESSION })],
  };
  const embedded = {
    name: "embedded",
    setup(plugin) {
      plugin.onResolve({ filter: /^embedded(\/\w+)?$/ }, ({ path }) => ({ path, namespace: "embedded" }));
      plugin.onLoad({ filter: /.*/, namespace: "embedded" }, ({ path }) => {
        if (path === "embedded") {
          return { contents: Object.keys(files).map((f) => `export { default as ${f} } from "embedded/${f}";`).join("\n") };
        }
        const [loader, contents] = files[path.split("/")[1]];
        return { loader, contents };
      });
    },
  };
  const output = await bundle({
    entryPoints: [join(ROOT, "src", "app.js")], bundle: true, write: false, minify: true, format: "esm",
    platform: "browser", target: "es2022", legalComments: "inline", logLevel: "warning", plugins: [embedded],
  });
  const script = output.outputFiles[0].text;
  check(!/<\/script|<!--/i.test(script), "the script contains text that would end it early");
  const style = `\n${read("src", "style.css")}`;
  const hash = (text) => `'sha256-${createHash("sha256").update(text).digest("base64")}'`;

  let page = read("src", "index.html");
  if (target === "study") {
    const version = `Test copy ${today()}, checkpoint ${model.checkpoint_sha256.slice(0, 8)}`;
    page = swap(page, "<title>", "<title>CONFIDENTIAL TEST - ");
    page = swap(page, '<p class="demo" id="demo-banner" hidden>DEMO MODEL - results are not real</p>',
      '<p class="demo" id="demo-banner" hidden></p>\n    <p class="demo">STUDY MODEL - confidential test copy, do not forward</p>');
    page = swap(page, "  </main>\n", `    <p>${version}</p>\n  </main>\n`);
  }
  // Only this exact script and style may run, and WebAssembly may be compiled. No connection of any kind is allowed.
  page = swap(page, 'content="CSP"', `content="default-src 'none'; script-src ${hash(script)} 'wasm-unsafe-eval'; `
    + `style-src ${hash(style)}; img-src data:; form-action 'none'; base-uri 'none'"`);
  page = swap(page, "<style></style>", `<style>${style}</style>`);
  page = swap(page, '<script type="module"></script>', `<script type="module">${script}</script>`);
  const licenses = ["This file contains ONNX Runtime Web. Its license and the notices for the software inside it follow.",
    read("licenses", "onnxruntime-LICENSE.txt"), read("licenses", "onnxruntime-ThirdPartyNotices.txt")].join("\n\n");
  check(!/--!?>/.test(licenses), "a license text would end the comment early");
  return `${page.trimEnd()}\n<!--\n${licenses}\n-->\n`;
}

async function main() {
  const target = process.argv[2];
  check(process.argv.length === 3 && ["demo", "study"].includes(target), "use: node tools/build_html.mjs demo|study");
  const parts = loadParts(target);
  const page = await buildPage(parts);
  const output = target === "demo" ? "index.html" : join("private", "share", `FI_calculator_study_model_${today()}.html`);
  mkdirSync(dirname(join(ROOT, output)), { recursive: true });
  writeFileSync(join(ROOT, output), page);
  console.log(`Wrote ${output}: ${(Buffer.byteLength(page) / 1e6).toFixed(1)} MB, blanks filled with ${parts.imputer ? "mice" : "median"}`);
  if (target === "study") console.log("This file contains the real model. Do not commit, push or forward it before it has been approved.");
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
