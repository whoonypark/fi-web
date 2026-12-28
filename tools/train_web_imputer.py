"""Fit the MICE-style imputer of the web page.

    python tools/train_web_imputer.py --demo                                     -> imputer.demo.json
    python tools/train_web_imputer.py --fi-repo DIR --data-dir DIR --model-dir DIR -> imputer.json

The second form reads patient data and is run by a person ON THE RESEARCH SERVER. It uses
the Train rows only, and only the 21 variables of the page before imputation, in original
units. No FI result, identifier or other variable goes in.

The result holds tree splits, leaf values, the filling order and the settings. It holds no
patient rows, no lists of observed values, no minimum or maximum, no paths and no names.
The study imputer is not reused: it needs variables the page does not have, and its mean
matching copies values of real patients.
"""
import argparse
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

from export_model import FEATURE_ORDER, ROOT, load_source, require
from impute import FIELDS, FORMAT, estimate

# Settings of the final study run, read from its launcher and from fi/preparation.py.
VERSIONS = {"miceforest": "6.0.3", "lightgbm": "4.5.0"}
ITERATIONS = 1
N_ESTIMATORS = 50
SEED = 42
STUDY_THREADS = 50
# Changed on purpose for the page.
MEAN_MATCH_CANDIDATES = 0
MIN_DATA_IN_LEAF = 20
OPTIONAL = [name for name in FEATURE_ORDER if not FIELDS[name]["required"]]


def differences(device, threads):
    result = [
        "Input: only the 21 variables of the page. The study used every shared numeric column except FI outcome and future-context columns.",
        "mean_match_candidates 0 instead of 5: a tree estimate is used, never a value copied from a patient.",
        f"min_data_in_leaf {MIN_DATA_IN_LEAF} instead of 1 (the miceforest default the study used).",
        "Every optional input has a model, also when Train has no missing value for it.",
        "On the page a blank starts at the training median, not at a random observed value, and the result is kept inside the accepted range.",
    ]
    if device != "cuda":
        result.append("LightGBM ran on the CPU instead of CUDA.")
    if threads != STUDY_THREADS:
        result.append(f"{threads} threads instead of {STUDY_THREADS}.")
    return result


def fit(x, device, threads):
    import miceforest as mf

    for package, wanted in VERSIONS.items():
        require(version(package) == wanted, f"{package} {wanted} is needed, found {version(package)}")
    require(list(x.columns) == FEATURE_ORDER and (x.dtypes == float).all(), "the input must be the 21 variables as numbers")
    x = x.reset_index(drop=True)
    # As in the study, other variables with missing values are imputed during training too.
    # They are required on the page, so their models are not saved.
    modeled = [name for name in FEATURE_ORDER if name in OPTIONAL or x[name].isna().any()]
    kernel = mf.ImputationKernel(x, variable_schema=modeled, mean_match_candidates=MEAN_MATCH_CANDIDATES, random_state=SEED)
    place = {"device_type": "cuda", "gpu_device_id": 0, "num_gpu": 1} if device == "cuda" else {"device_type": "cpu"}
    kernel.mice(iterations=ITERATIONS, n_estimators=N_ESTIMATORS, min_data_in_leaf=MIN_DATA_IN_LEAF,
                num_threads=threads, verbose=False, **place)
    missing = [(name, i) for i in range(1, ITERATIONS + 1) for name in OPTIONAL if (name, i, 0) not in kernel.models]
    require(not missing, f"no model was made for: {missing}")
    return kernel


def export_tree(root, columns):
    """One LightGBM tree as arrays. Counts are only checked here, not saved."""
    tree = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}
    counts = []

    def add(node):
        index = len(tree["feature"])
        split = "split_feature" in node
        if split:
            require(node["decision_type"] == "<=" and node["missing_type"] == "None", "unexpected kind of split")
        else:
            counts.append(node.get("leaf_count"))
        tree["feature"].append(FEATURE_ORDER.index(columns[node["split_feature"]]) if split else -1)
        tree["threshold"].append(float(node["threshold"]) if split else 0.0)
        tree["value"].append(0.0 if split else float(node["leaf_value"]))
        tree["left"].append(-1)
        tree["right"].append(-1)
        if split:
            tree["left"][index] = add(node["left_child"])
            tree["right"][index] = add(node["right_child"])
        return index

    add(root)
    return tree, counts


def export(kernel, demo, device, threads):
    order = [name for name in kernel.model_training_order if name in OPTIONAL]
    require(sorted(order) == sorted(OPTIONAL), "the filling order does not hold the 13 optional inputs")
    models, smallest = [], None
    for iteration in range(1, ITERATIONS + 1):
        for name in order:
            dump = kernel.get_model(name, 0, iteration).dump_model()
            require(dump["average_output"] and dump["num_tree_per_iteration"] == 1, "not a random forest regression")
            trees = []
            for info in dump["tree_info"]:
                require(info["num_cat"] == 0, "unexpected categorical split")
                tree, counts = export_tree(info["tree_structure"], dump["feature_names"])
                if len(counts) > 1:  # A tree without a split averages all of its rows.
                    require(all(isinstance(c, int) for c in counts), f"{name}: LightGBM gave no leaf counts; use --device cpu")
                    smallest = min(counts + ([] if smallest is None else [smallest]))
                trees.append(tree)
            require(trees, f"{name}: the model has no trees")
            models.append({"iteration": iteration, "variable": name, "trees": trees})
    require(smallest is None or smallest >= MIN_DATA_IN_LEAF, f"a leaf holds only {smallest} patient-days")
    print(f"Smallest leaf: {smallest} patient-days (at least {MIN_DATA_IN_LEAF} needed)")
    settings = {"iterations": ITERATIONS, "n_estimators": N_ESTIMATORS, "mean_match_candidates": MEAN_MATCH_CANDIDATES,
                "min_data_in_leaf": MIN_DATA_IN_LEAF, "seed": SEED, "device": device, "threads": threads,
                "python": platform.python_version(),
                **{p: version(p) for p in ("miceforest", "lightgbm", "numpy", "pandas")}}
    return {"format": FORMAT, "demo": demo, "features": FEATURE_ORDER, "iterations": ITERATIONS, "order": order,
            "settings": settings, "differences_from_study": differences(device, threads), "models": models}


def check_against_lightgbm(result, kernel):
    """The saved trees must give the same numbers as the LightGBM models they came from."""
    x = kernel.complete_data(dataset=0)[FEATURE_ORDER]
    largest = 0.0
    for model in result["models"]:
        booster = kernel.get_model(model["variable"], 0, model["iteration"])
        largest = max(largest, np.abs(booster.predict(x[booster.feature_name()]) - estimate(model, x.to_numpy())).max())
    require(largest <= 1e-9, f"the saved trees differ from LightGBM by {largest:.2e}")
    print(f"Saved trees against LightGBM: largest difference {largest:.2e} over {len(x)} rows and {len(result['models'])} models")


def made_up_rows(rows=1000):
    """Random numbers that rise and fall together a little, so that there is something to estimate."""
    from train_demo_model import INTEGERS, RANGES

    rng = np.random.default_rng(20261228)
    low, high = np.array([RANGES[name] for name in FEATURE_ORDER], dtype=float).T
    x = low + (0.5 * rng.random((rows, 1)) + 0.5 * rng.random((rows, len(low)))) * (high - low)
    x = pd.DataFrame(x, columns=FEATURE_ORDER)
    x[list(INTEGERS)] = x[list(INTEGERS)].round()
    # As in the real Train data, some variables have no missing value.
    gaps = [name for name in FEATURE_ORDER if name not in ("rate_norepinephrine", "age", "day_index", "en_1day_sum_cc")]
    x[gaps] = x[gaps].mask(rng.random((rows, len(gaps))) < 0.1)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="use made-up random numbers")
    parser.add_argument("--fi-repo", help="research repository (the folder that contains fi/)")
    parser.add_argument("--data-dir", help="folder with the four processed CSV files of the final run")
    parser.add_argument("--model-dir", help="folder with cycle_03.joblib and fi_train_scaler_stats.json")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="default: cuda as in the study, cpu for --demo")
    parser.add_argument("--threads", type=int, help=f"default: {STUDY_THREADS} as in the study, 4 for --demo")
    args = parser.parse_args()
    device = args.device or ("cpu" if args.demo else "cuda")
    threads = args.threads or (4 if args.demo else STUDY_THREADS)

    if args.demo:
        x = made_up_rows()
    else:
        require(args.fi_repo and args.data_dir and args.model_dir, "--fi-repo, --data-dir and --model-dir are needed")
        from study_data import load_partitions
        source = load_source(args.model_dir)
        require(not source["demo"], "--model-dir holds the practice model")
        x = load_partitions(args.fi_repo, args.data_dir, source)["Train"][0]
    never_missing = [name for name in OPTIONAL if not x[name].isna().any()]
    print(f"Optional inputs without missing values in Train: {', '.join(never_missing) or 'none'}")

    kernel = fit(x, device, threads)
    result = export(kernel, args.demo, device, threads)
    check_against_lightgbm(result, kernel)
    output = ROOT / ("imputer.demo.json" if args.demo else "imputer.json")
    output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {output.name}: {len(OPTIONAL)} models, {sum(len(m['trees']) for m in result['models'])} trees, "
          f"{output.stat().st_size / 1024:.0f} KB\nFilling order: {', '.join(result['order'])}")
    if not args.demo:
        print("This was fitted on study data. Do not commit or push it before it has been approved.")


if __name__ == "__main__":
    main()
