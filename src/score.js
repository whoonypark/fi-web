// AdaBoost score with ONNX Runtime Web: WebAssembly on the CPU, one thread, no worker.
import * as ort from "onnxruntime-web/wasm";
import { TIE } from "./model.js";

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

// wasm and onnx are the file contents, so nothing has to be requested.
export async function loadScorer(model, onnx, wasm) {
  ort.env.wasm.wasmBinary = wasm;
  const session = await ort.InferenceSession.create(onnx, { executionProviders: ["wasm"] });

  return async function score(values) {
    // Standardize in 64-bit, then round to 32-bit once, as scikit-learn does.
    const row = Float32Array.from(model.fields, (f) => (values[f.name] - f.mean) / f.scale);
    const output = await session.run({ x: new ort.Tensor("float32", row, [1, row.length]) });
    const result = output.score.data[0];
    if (!(result >= 0 && result <= 1)) throw new Error(`Invalid score: ${result}`);
    return { score: result, above: result >= model.threshold - TIE };
  };
}
