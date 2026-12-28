"""Compare "median" and "mice" for blank optional inputs, ON THE RESEARCH SERVER.

    python tools/compare_imputers.py --fi-repo DIR --data-dir DIR --model-dir DIR --imputer imputer.json

Uses Validation and Holdout. MIMIC-IV Test is not used, because a method must not be chosen
on it. Prints totals only, never patient rows. Both methods get exactly the same blanks and
go through the same scaler, AdaBoost model and threshold as the page.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from export_model import FEATURE_ORDER, load_source, read_json, require
from impute import FIELDS, FORMAT, fill_blanks
from study_data import load_partitions
from verify import python_scores

SEED = 42
OPTIONAL = np.array([not FIELDS[name]["required"] for name in FEATURE_ORDER])


def make_blanks(rows, kind, rng):
    """All 13 optional inputs blank, or a random half (6 or 7) in each row. Values that were never measured stay blank."""
    if kind == "all 13 blank":
        chosen = np.ones((len(rows), OPTIONAL.sum()), dtype=bool)
    else:
        rank = rng.random((len(rows), OPTIONAL.sum())).argsort(axis=1).argsort(axis=1)
        chosen = rank < 6 + rng.integers(2, size=(len(rows), 1))
    result = rows.copy()
    result[:, OPTIONAL] = np.where(chosen, np.nan, rows[:, OPTIONAL])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fi-repo", required=True, help="research repository (the folder that contains fi/)")
    parser.add_argument("--data-dir", required=True, help="folder with the four processed CSV files of the final run")
    parser.add_argument("--model-dir", required=True, help="folder with cycle_03.joblib and fi_train_scaler_stats.json")
    parser.add_argument("--imputer", required=True, help="imputer.json made by train_web_imputer.py")
    args = parser.parse_args()
    source = load_source(args.model_dir)
    imputer = read_json(Path(args.imputer))
    require(imputer["format"] == FORMAT and imputer["features"] == FEATURE_ORDER, "unknown imputer file")
    require(imputer["demo"] == source["demo"], "the imputer and the model are not both study files")
    parts = load_partitions(args.fi_repo, args.data_dir, source)
    del parts["Train"]

    print(f"Threshold {source['threshold']:.6f}. It was chosen on Validation, so Validation results are optimistic.\n")
    print("| Data | Optional inputs | Method | Rows | FI | Blank per row | AUPRC | AUROC | Sensitivity | Precision |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    left_out = []
    for name, (x, y) in parts.items():
        rows = x.to_numpy()
        # The page does not calculate without the eight required inputs.
        usable = ~np.isnan(rows[:, ~OPTIONAL]).any(axis=1)
        left_out.append(f"{name}: {int((~usable).sum())} of {len(y)} rows")
        rows, y = rows[usable], y[usable]
        rng = np.random.default_rng(SEED)
        for kind in ("all 13 blank", "half blank"):
            blanked = make_blanks(rows, kind, rng)
            for method, chosen in (("median", None), ("mice", imputer)):
                filled = fill_blanks(blanked, source["preprocessing"]["median"], FEATURE_ORDER, chosen)
                score = python_scores(source, filled)
                above = score >= source["threshold"]
                print(f"| {name} | {kind} | {method} | {len(y)} | {int(y.sum())} | {np.isnan(blanked).sum(axis=1).mean():.1f} "
                      f"| {average_precision_score(y, score):.4f} | {roc_auc_score(y, score):.4f} "
                      f"| {recall_score(y, above):.4f} | {precision_score(y, above, zero_division=0):.4f} |")
    print("\nLeft out because a required input was missing: " + "; ".join(left_out))
    print(f"Settings of the imputer: {json.dumps(imputer['settings'])}")


if __name__ == "__main__":
    main()
