"""Check the exported files against scikit-learn, without a browser:

    python tools/verify.py build/demo      (practice model: model.demo.json, .onnx, imputer.demo.json)
    python tools/verify.py private/real    (real model: model.json, model.onnx and, if present, imputer.json)

Python answers come from the original checkpoint, not from the exported files.
All inputs are random numbers. Exit code 1 means at least one check failed.
verify_browser.py checks the finished HTML file in Chrome and WebKit.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from export_model import ROOT, build, load_source
from impute import fill_blanks

LIMIT = 1e-9
ONNX_LIMIT = 1e-6
TIE = 1e-12  # As in src/model.js: a score this close to the threshold counts as equal to it.
RANDOM_CASES = 1000
SEED = 7
failures = 0


def report(name, passed, detail):
    global failures
    failures += not passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def text(value):
    return "" if np.isnan(value) else repr(float(value))


def as_typed(features, rows):
    return [dict(zip(features, map(text, row))) for row in rows]


def run_js(model_file, features, rows, imputer_file=None):
    cases = as_typed(features, rows)
    files = [str(f) for f in (model_file, imputer_file) if f]
    done = subprocess.run(["node", str(ROOT / "tools" / "run_model.mjs"), *files],
                          input=json.dumps(cases), capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"STOPPED: the JavaScript run failed\n{done.stderr}")
    return json.loads(done.stdout)


def python_scores(source, rows):
    pre = source["preprocessing"]
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = np.array(pre["mean"]), np.array(pre["scale"])
    scaler.n_features_in_ = len(pre["mean"])
    filled = np.where(np.isnan(rows), np.array(pre["median"]), rows)
    return source["estimator"].predict_proba(scaler.transform(filled))[:, 1]


def random_rows(rng, fields, count):
    """Half spread over the accepted range, half near the model's centre; every other row rounded."""
    low, high, mean, scale = (np.array([f[k] for f in fields], dtype=float) for k in ("min", "max", "mean", "scale"))
    rows = np.where(rng.random((count, 1)) < 0.5, rng.uniform(low, high, (count, len(fields))),
                    np.clip(rng.normal(mean, 1.5 * scale, (count, len(fields))), low, high))
    rows[::2] = np.clip(np.round(rows[::2], 1), low, high)
    whole = [i for i, f in enumerate(fields) if f.get("integer") or f.get("choices")]
    rows[:, whole] = np.round(rows[:, whole])
    return rows


def split_rows(rng, fields, trees, count):
    """Inputs placed on, or one step beside, a tree split: the 32-bit rounding cases.

    Whole-number variables get one of the two whole numbers around the split."""
    rows = random_rows(rng, fields, count)
    for row in rows:
        tree = trees[rng.integers(len(trees))]
        nodes = [n for n, f in enumerate(tree["feature"]) if f >= 0]
        if not nodes:
            continue
        node = nodes[rng.integers(len(nodes))]
        i = tree["feature"][node]
        value = tree["threshold"][node] * fields[i]["scale"] + fields[i]["mean"]
        if fields[i].get("integer") or fields[i].get("choices"):
            value = [np.floor(value), np.ceil(value)][rng.integers(2)]
        else:
            value = [value, np.nextafter(value, -np.inf), np.nextafter(value, np.inf)][rng.integers(3)]
        if fields[i]["min"] <= value <= fields[i]["max"]:
            row[i] = value
    return rows


def with_blanks(rng, fields, rows):
    """In turn: every field filled, all optional fields blank, some optional fields blank."""
    optional = np.array([not f["required"] for f in fields])
    kind = np.arange(len(rows)) % 3
    blank = np.where(kind[:, None] == 0, False, np.where(kind[:, None] == 1, True, rng.random(rows.shape) < 0.5)) & optional
    return np.where(blank, np.nan, rows), kind


def compare(name, source, model_file, features, rows):
    expected = python_scores(source, rows)
    actual = run_js(model_file, features, rows)
    rejected = sum("errors" in r for r in actual)
    if rejected:
        report(name, False, f"{rejected} of {len(rows)} valid inputs were rejected")
        return expected
    difference = np.abs(np.array([r["score"] for r in actual]) - expected)
    above = np.array([r["above"] for r in actual])
    wrong = above != (expected >= source["threshold"])
    blanks = all(set(r["replaced"]) == {f for f, v in zip(features, row) if np.isnan(v)} for r, row in zip(actual, rows))
    report(name, difference.max() <= LIMIT and not wrong.any() and blanks,
           f"{len(rows)} inputs, largest difference {difference.max():.2e} (limit {LIMIT:.0e}), "
           f"decisions equal {np.sum(~wrong)}/{len(rows)}, above threshold {int(above.sum())}, "
           f"list of replaced fields {'correct' if blanks else 'WRONG'}")
    for i in np.flatnonzero(wrong)[:5]:
        print(f"       input {i}: Python {expected[i]!r}, JavaScript {actual[i]['score']!r}, threshold {source['threshold']!r}")
    return expected


def check_onnx(source, trees, fields, rng):
    """The ONNX file on the CPU against predict_proba, also on both sides of every split."""
    import onnxruntime
    from export_onnx import build_onnx

    path = ROOT / ("model.demo.onnx" if source["demo"] else "model.onnx")
    current = path.is_file() and path.read_bytes() == build_onnx(source).SerializeToString()
    report("ONNX file is up to date", current, "compared with a fresh export")
    if not path.is_file():
        return
    session = onnxruntime.InferenceSession(str(path))
    pre = source["preprocessing"]
    scale = lambda rows: ((rows - np.array(pre["mean"])) / np.array(pre["scale"])).astype(np.float32)
    x = scale(random_rows(rng, fields, 10_000))
    edges = []
    for tree in trees:
        for i, split in zip(tree["feature"], tree["threshold"]):
            if i >= 0:
                near = np.float32(split)
                for value in (near, np.nextafter(near, np.float32(-np.inf)), np.nextafter(near, np.float32(np.inf))):
                    edges.append((i, value))
    beside = scale(random_rows(rng, fields, len(edges)))
    beside[np.arange(len(edges)), [i for i, _ in edges]] = [value for _, value in edges]
    for name, inputs in (("ONNX, random inputs", x), ("ONNX, both sides of every split", beside)):
        expected = source["estimator"].predict_proba(inputs)[:, 1]
        actual = session.run(None, {"x": inputs})[0][:, 0]
        largest = np.abs(actual - expected).max()
        wrong = (actual >= source["threshold"] - TIE) != (expected >= source["threshold"])
        # With each score as the threshold, that score itself must count as above.
        ties = actual >= expected - TIE
        report(name, largest <= ONNX_LIMIT and not wrong.any() and ties.all(),
               f"{len(inputs)} inputs, largest difference {largest:.2e} (limit {ONNX_LIMIT:.0e}), decisions equal "
               f"{np.sum(~wrong)}/{len(inputs)}, equal to the threshold {ties.sum()}/{len(inputs)} above")


def check_imputer(source, model_file, fields, features, rng):
    path = ROOT / ("imputer.demo.json" if source["demo"] else "imputer.json")
    if not path.is_file():
        print(f"[----] imputer: not checked, there is no {path.name}")
        return
    imputer = json.loads(path.read_text(encoding="utf-8"))
    rows, _ = with_blanks(rng, fields, random_rows(rng, fields, RANDOM_CASES))
    filled = fill_blanks(rows, source["preprocessing"]["median"], features, imputer)
    results = run_js(model_file, features, rows, path)
    largest = np.abs(np.array([r["filled"] for r in results]) - filled).max()
    report("imputer, Python against JavaScript", largest <= LIMIT,
           f"{RANDOM_CASES} inputs, {int(np.isnan(rows).sum())} blanks, largest difference {largest:.2e} (limit {LIMIT:.0e})")
    typed = ~np.isnan(rows)
    report("typed values are kept", bool((np.array([r["filled"] for r in results])[typed] == rows[typed]).all()),
           f"{int(typed.sum())} values")
    expected = python_scores(source, filled)
    largest = np.abs(np.array([r["score"] for r in results]) - expected).max()
    equal = sum(r["above"] == (e >= source["threshold"]) for r, e in zip(results, expected))
    report("score after the imputer", largest <= LIMIT and equal == len(rows),
           f"largest difference {largest:.2e} (limit {LIMIT:.0e}), decisions equal {equal}/{len(rows)}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    source = load_source(sys.argv[1])
    model_file = ROOT / ("model.demo.json" if source["demo"] else "model.json")
    exported = json.loads(model_file.read_text(encoding="utf-8")) if model_file.is_file() else None
    print(f"Model file: {model_file.name} ({'practice' if source['demo'] else 'REAL'} model)")
    report("model file is up to date", exported == json.loads(json.dumps(build(source))), "compared with a fresh export")
    if exported is None:
        raise SystemExit("STOPPED: run export_model.py first")

    fields, features = exported["fields"], source["features"]
    rng = np.random.default_rng(SEED)

    # 1,000 random inputs: all filled, all optional blank, and some optional blank.
    rows, kind = with_blanks(rng, fields, random_rows(rng, fields, RANDOM_CASES))
    scores = compare("random inputs, all kinds", source, model_file, features, rows)
    for number, name in enumerate(("  of which every field filled", "  of which optional fields all blank", "  of which optional fields partly blank")):
        compare(name, source, model_file, features, rows[kind == number])
    compare("inputs on tree splits (32-bit rounding)", source, model_file, features,
            split_rows(rng, fields, exported["trees"], 1000))

    # A score exactly equal to the threshold must count as above, as in Python.
    ties = 0
    picks = rng.choice(RANDOM_CASES, 5, replace=False)
    with tempfile.TemporaryDirectory() as folder:
        for i in picks:
            tied_model = Path(folder) / f"tie-{i}.json"
            tied_model.write_text(json.dumps({**exported, "threshold": float(scores[i])}), encoding="utf-8")
            ties += run_js(tied_model, features, rows[[i]])[0]["above"]
    report("score equal to the threshold", ties == len(picks), f"{ties}/{len(picks)} counted as above")

    check_onnx(source, exported["trees"], fields, rng)
    check_imputer(source, model_file, fields, features, rng)

    done = subprocess.run(["node", "--test", "--test-reporter=tap", str(ROOT / "tools" / "inputs.test.mjs")],
                          env=None, capture_output=True, text=True, encoding="utf-8")
    counts = [line[2:] for line in done.stdout.splitlines() if line.startswith(("# pass", "# fail"))]
    report("input and imputer rules", done.returncode == 0, ", ".join(counts))
    if done.returncode:
        print(done.stdout + done.stderr)

    print("\nALL CHECKS PASSED" if not failures else f"\n{failures} CHECK(S) FAILED")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
