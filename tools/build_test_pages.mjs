// Used by verify_browser.py: pages that differ from the finished file in one known way.
//     node tools/build_test_pages.mjs demo|study OUTPUT_FOLDER < {"name": threshold, ...}
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { buildPage, loadParts } from "./build_html.mjs";

const [target, folder] = process.argv.slice(2);
const thresholds = JSON.parse(readFileSync(0, "utf8"));
const parts = loadParts(target);
const save = async (name, changed) => writeFileSync(join(folder, `${name}.html`), await buildPage({ ...parts, ...changed }));

await save("same", {});
await save("broken-model", { onnx: parts.onnx.subarray(0, parts.onnx.length >> 1) });
for (const [name, threshold] of Object.entries(thresholds)) await save(name, { model: { ...parts.model, threshold } });
