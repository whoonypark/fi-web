"""Convert a trained AdaBoost checkpoint into the JSON file the web page reads.

    python tools/export_model.py build/demo      -> model.demo.json
    python tools/export_model.py private/real    -> model.json

The source folder holds the selected checkpoint (cycle_0X.joblib) and
fi_train_scaler_stats.json with the training means, scales and medians. The
practice model has "demo": true there, and that alone decides the output name.
"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import AdaBoostClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "fi-web-model-1"
STATS_FILE = "fi_train_scaler_stats.json"
# Input order of the study models (FEATURES in fi/config.py). The checkpoint itself holds no names.
FEATURE_ORDER = [
    "en_1day_sum_cc", "day_index", "stool_frequency_prev1d", "iv_1day_sum_cc_prev1d", "grv_prev1d",
    "icu_day_index", "heart_rate_avg", "age", "avg_lung", "avg_a_po2", "avg_gcs_min", "mild_liver_disease",
    "rate_norepinephrine", "avg_cardio", "avg_liver", "platelet_avg", "bilirubin_max", "creatinine_max",
    "weight_admit", "uo_24hr", "emesis_amount_prev1d",
]


def require(condition, message):
    if not condition:
        raise SystemExit(f"STOPPED: {message}")


def read_json(path):
    require(path.is_file(), f"missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_source(folder):
    """Load the checkpoint and the training statistics, and check that they belong together."""
    folder = Path(folder)
    checkpoints = sorted(folder.glob("cycle_*.joblib"))
    require(len(checkpoints) == 1, f"expected one cycle_0X.joblib in {folder}, found {len(checkpoints)}")
    checkpoint = checkpoints[0]
    stats = read_json(folder / STATS_FILE)
    features = stats["feature_order"]
    require(features == FEATURE_ORDER, f"{STATS_FILE}: the variable order differs from the study")
    preprocessing = {"mean": stats["mean_"], "scale": stats["scale_"], "median": stats["median_original_units"]}
    for key, column in preprocessing.items():
        values = np.asarray(column, dtype=float)
        require(values.shape == (len(features),) and np.isfinite(values).all(), f"{STATS_FILE}: the {key} values are invalid")
    require(min(preprocessing["scale"]) > 0, f"{STATS_FILE}: every scale must be positive")

    # joblib files can run code when opened: use only files whose origin you know.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            saved = joblib.load(checkpoint)
        except InconsistentVersionWarning as error:
            raise SystemExit(f"STOPPED: {error}")
    record = saved["record"]
    require(record["family"] == "adaboost", "the checkpoint is not AdaBoost")
    require(checkpoint.stem == f"cycle_{record['cycle']:02d}", "the checkpoint name and its cycle differ")
    check_training_rows(adaboost_of(saved["estimator"], len(features)), stats)
    return {"demo": stats.get("demo") is True, "features": features, "preprocessing": preprocessing,
            "estimator": saved["estimator"], "threshold": float(record["threshold"]),
            "train_rows": (stats["n_train_patient_days"], stats["n_train_fi_positive"]),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


def check_training_rows(model, stats):
    """The first tree still knows how many rows, and how many FI rows, it was trained on."""
    first = model.estimators_[0]
    rows = int(first.tree_.n_node_samples[0])
    share = first.tree_.value[0, 0, 1] / first.tree_.value[0, 0].sum()
    weight = first.class_weight[1] / first.class_weight[0]
    positives = share * rows / (weight + share - share * weight)
    require(rows == stats["n_train_patient_days"] and abs(positives - stats["n_train_fi_positive"]) < 1e-3,
            f"the checkpoint was trained on {rows} rows with {positives:.2f} FI, which differs from {STATS_FILE}")


def check_whole_number_splits(model, fields):
    """Whole-number variables must split halfway between whole numbers (2.5 days) in original units.

    A wrong mean, scale or variable order breaks this.
    """
    for i, field in enumerate(fields):
        if not (field.get("integer") or field.get("choices")):
            continue
        splits = np.concatenate([t.tree_.threshold[t.tree_.feature == i] for t in model.estimators_])
        doubled = 2 * (splits * field["scale"] + field["mean"])
        require(np.abs(doubled - np.round(doubled)).max(initial=0) < 1e-4,
                f"the mean and scale of {field['name']} do not fit the checkpoint")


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
        field = definitions[name]
        require(field["min"] <= pre["median"][i] <= field["max"],
                f"the median of {name} ({pre['median'][i]}) is outside the range in fields.json; check the unit")
        fields.append({**field, "mean": pre["mean"][i], "scale": pre["scale"][i], "median": pre["median"][i]})
    model = adaboost_of(source["estimator"], len(fields))
    check_whole_number_splits(model, fields)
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
        print("This is the real model. Do not commit or push it before it has been approved (see README.md).")


if __name__ == "__main__":
    main()
