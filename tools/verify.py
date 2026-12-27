"""Check that the web calculation matches scikit-learn. One command, any model:

    python tools/verify.py build/demo      (practice model, model.demo.json)
    python tools/verify.py private/real    (real model, model.json)

Python answers come from the original checkpoint, not from the exported JSON.
All inputs are random numbers. Exit code 1 means at least one check failed.
"""
import json
import subprocess
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

from export_model import ROOT, build, load_source

LIMIT = 1e-9
RANDOM_CASES = 1000
SEED = 7
failures = 0


def report(name, passed, detail):
    global failures
    failures += not passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def text(value):
    return "" if np.isnan(value) else repr(float(value))


def run_js(model_file, features, rows):
    cases = [dict(zip(features, map(text, row))) for row in rows]
    done = subprocess.run(["node", str(ROOT / "tools" / "run_model.mjs"), str(model_file)],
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
    """Inputs placed on, or one step beside, a tree split: the 32-bit rounding cases."""
    rows = random_rows(rng, fields, count)
    for row in rows:
        tree = trees[rng.integers(len(trees))]
        nodes = [n for n, f in enumerate(tree["feature"]) if f >= 0]
        if not nodes:
            continue
        node = nodes[rng.integers(len(nodes))]
        i = tree["feature"][node]
        if fields[i].get("integer") or fields[i].get("choices"):
            continue
        value = tree["threshold"][node] * fields[i]["scale"] + fields[i]["mean"]
        value = [value, np.nextafter(value, -np.inf), np.nextafter(value, np.inf)][rng.integers(3)]
        if fields[i]["min"] <= value <= fields[i]["max"]:
            row[i] = value
    return rows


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
    blanks = all(set(r["medianUsed"]) == {f for f, v in zip(features, row) if np.isnan(v)} for r, row in zip(actual, rows))
    report(name, difference.max() <= LIMIT and not wrong.any() and blanks,
           f"{len(rows)} inputs, largest difference {difference.max():.2e} (limit {LIMIT:.0e}), "
           f"decisions equal {np.sum(~wrong)}/{len(rows)}, above threshold {int(above.sum())}, "
           f"median list {'correct' if blanks else 'WRONG'}")
    for i in np.flatnonzero(wrong)[:5]:
        print(f"       input {i}: Python {expected[i]!r}, JavaScript {actual[i]['score']!r}, threshold {source['threshold']!r}")
    return expected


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
    optional = np.array([not f["required"] for f in fields])
    rng = np.random.default_rng(SEED)

    # 1,000 random inputs: all filled, all optional blank, and some optional blank.
    rows = random_rows(rng, fields, RANDOM_CASES)
    kind = np.arange(RANDOM_CASES) % 3
    blank = np.where(kind[:, None] == 0, False, np.where(kind[:, None] == 1, True, rng.random(rows.shape) < 0.5)) & optional
    rows[blank] = np.nan
    scores = compare("random inputs, all kinds", source, model_file, features, rows)
    for number, name in enumerate(("  of which every field filled", "  of which optional fields all blank", "  of which optional fields partly blank")):
        compare(name, source, model_file, features, rows[kind == number])
    compare("inputs on tree splits (32-bit rounding)", source, model_file, features,
            split_rows(rng, fields, exported["trees"], 1000))

    # A score exactly equal to the threshold must count as above, as in Python.
    tied_model = ROOT / "build" / "tie-check.json"
    tied_model.parent.mkdir(exist_ok=True)
    ties = 0
    picks = rng.choice(RANDOM_CASES, 5, replace=False)
    for i in picks:
        tied_model.write_text(json.dumps({**exported, "threshold": float(scores[i])}), encoding="utf-8")
        ties += run_js(tied_model, features, rows[[i]])[0]["above"]
    tied_model.unlink()
    report("score equal to the threshold", ties == len(picks), f"{ties}/{len(picks)} counted as above")

    done = subprocess.run(["node", "--test", "--test-reporter=tap", str(ROOT / "tools" / "inputs.test.mjs")],
                          env=None, capture_output=True, text=True, encoding="utf-8")
    counts = [line[2:] for line in done.stdout.splitlines() if line.startswith(("# pass", "# fail"))]
    report("wrong inputs are refused", done.returncode == 0, ", ".join(counts))
    if done.returncode:
        print(done.stdout + done.stderr)

    print("\nALL CHECKS PASSED" if not failures else f"\n{failures} CHECK(S) FAILED")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
