"""Convert a trained AdaBoost run into the JSON file the web page reads.

    python tools/export_model.py build/demo      -> model.demo.json
    python tools/export_model.py private/real    -> model.json

The source folder holds results.json, identity.json, preprocessing.json and the
selected checkpoint (cycle_0X.joblib with cycle_0X.json). The practice model is
marked "demo": true in its results.json, and that alone decides the output name.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "fi-web-model-1"


def require(condition, message):
    if not condition:
        raise SystemExit(f"STOPPED: {message}")


def read_json(path):
    require(path.is_file(), f"missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_source(folder):
    """Load one run after checking that its files belong together."""
    folder = Path(folder)
    results = read_json(folder / "results.json")
    identity = read_json(folder / "identity.json")
    preprocessing = read_json(folder / "preprocessing.json")

    require(results.get("status") == "complete", "the run is not complete")
    require(results.get("target") == "fi", "this run does not predict FI")
    require(results["fingerprint"] == identity["fingerprint"], "results.json and identity.json are from different runs")
    selected = results["ensembles"]["single_model"]
    require(selected["family"] == "adaboost", "the selected model is not AdaBoost")

    trained_with = identity["identity"]["dependencies"].get("scikit-learn")
    require(trained_with == sklearn.__version__,
            f"the model was trained with scikit-learn {trained_with}, but {sklearn.__version__} is installed")

    features = identity["identity"]["prepared"]["features"]
    require(preprocessing["features"] == features, "preprocessing.json has a different variable order from the run")
    for key in ("mean", "scale", "median"):
        values = np.asarray(preprocessing[key], dtype=float)
        require(values.shape == (len(features),) and np.isfinite(values).all(), f"preprocessing.json: '{key}' is invalid")
    require(min(preprocessing["scale"]) > 0, "preprocessing.json: every scale must be positive")

    checkpoint = folder / f"cycle_{selected['cycle']:02d}.joblib"
    marker = read_json(checkpoint.with_suffix(".json"))
    require(checkpoint.is_file(), f"missing file: {checkpoint}")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    require(marker["complete"] is True and marker["sha256"] == digest, "the checkpoint does not match its .json marker")
    # joblib files can run code when opened, so this happens only after the checksum matches.
    saved = joblib.load(checkpoint)
    require(saved["fingerprint"] == results["fingerprint"], "the checkpoint is from a different run")
    require(saved["record"]["family"] == "adaboost" and saved["record"]["cycle"] == selected["cycle"],
            "the checkpoint is not the selected cycle")
    require(saved["record"]["threshold"] == selected["threshold"], "the checkpoint and results.json thresholds differ")
    return {"demo": results.get("demo") is True, "features": features, "preprocessing": preprocessing,
            "estimator": saved["estimator"], "threshold": float(selected["threshold"]), "sha256": digest}


def adaboost_of(estimator, feature_count):
    """Return the AdaBoost step of the saved pipeline, or stop if the maths would differ."""
    model = estimator[-1] if hasattr(estimator, "steps") else estimator
    require(not hasattr(estimator, "steps") or len(estimator.steps) == 2 and
            type(estimator.steps[0][1]).__name__ == "FunctionSampler", "unexpected step before AdaBoost")
    require(type(model) is AdaBoostClassifier and model.algorithm in ("deprecated", "SAMME"), "not a SAMME AdaBoost model")
    require(list(model.classes_) == [0, 1], "the model classes are not 0 and 1")
    require(model.n_features_in_ == feature_count, "the model has a different number of variables")
    require(all(type(t) is DecisionTreeClassifier and list(t.classes_) == [0, 1] for t in model.estimators_),
            "the model contains something other than two-class decision trees")
    return model


def export_tree(estimator, weight):
    tree = estimator.tree_
    leaf = tree.children_left < 0
    # Same as DecisionTreeClassifier.predict: the larger class wins and a tie goes to class 0.
    votes = np.where(tree.value[:, 0].argmax(axis=1) == 1, 1, -1)
    return {"weight": float(weight), "feature": np.where(leaf, -1, tree.feature).tolist(),
            "threshold": np.where(leaf, 0.0, tree.threshold).tolist(), "left": tree.children_left.tolist(),
            "right": tree.children_right.tolist(), "vote": np.where(leaf, votes, 0).tolist()}


def build(source):
    definitions = {f["name"]: {**f, "order": i} for i, f in enumerate(read_json(ROOT / "tools" / "fields.json")["fields"])}
    require(set(definitions) == set(source["features"]) and len(source["features"]) == len(definitions),
            "fields.json and the model do not use the same variables")
    pre = source["preprocessing"]
    fields = []
    for i, name in enumerate(source["features"]):
        field = {key: value for key, value in definitions[name].items() if key != "confirm"}
        require(field["min"] <= pre["median"][i] <= field["max"],
                f"the median of {name} ({pre['median'][i]}) is outside the range in fields.json; check the unit")
        fields.append({**field, "mean": pre["mean"][i], "scale": pre["scale"][i], "median": pre["median"][i]})
    model = adaboost_of(source["estimator"], len(fields))
    return {"format": FORMAT, "demo": source["demo"], "sklearn": sklearn.__version__,
            "checkpoint_sha256": source["sha256"], "threshold": source["threshold"], "fields": fields,
            "weight_sum": float(model.estimator_weights_.sum()),
            "trees": [export_tree(t, w) for t, w in zip(model.estimators_, model.estimator_weights_)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder with the run files")
    source = load_source(parser.parse_args().source)
    result = build(source)
    output = ROOT / ("model.demo.json" if source["demo"] else "model.json")
    output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {output.name}: {len(result['trees'])} trees, {len(result['fields'])} variables, "
          f"threshold {result['threshold']:.6f}, {output.stat().st_size / 1024:.0f} KB")
    if not source["demo"]:
        print("\nStill to confirm before publishing (tools/fields.json):")
        for field in read_json(ROOT / "tools" / "fields.json")["fields"]:
            if "confirm" in field:
                print(f"  - {field['name']}: {field['confirm']}")


if __name__ == "__main__":
    main()
