"""Python version of src/impute.js, used to check the page and to compare methods on the server."""
import numpy as np

from export_model import ROOT, read_json

FIELDS = {f["name"]: f for f in read_json(ROOT / "tools" / "fields.json")["fields"]}
FORMAT = "fi-web-imputer-1"


def tree_values(tree, x):
    """Value of one tree for every row of x (original units, no blanks)."""
    feature, threshold, left, right = (np.asarray(tree[k]) for k in ("feature", "threshold", "left", "right"))
    node = np.zeros(len(x), dtype=int)
    active = np.flatnonzero(feature[node] >= 0)
    while len(active):
        at = node[active]
        node[active] = np.where(x[active, feature[at]] <= threshold[at], left[at], right[at])
        active = active[feature[node[active]] >= 0]
    return np.asarray(tree["value"], dtype=float)[node]


def estimate(model, x):
    total = np.zeros(len(x))
    for tree in model["trees"]:
        total += tree_values(tree, x)
    return total / len(model["trees"])


def fill_blanks(rows, median, features, imputer=None):
    """Blank -> median -> (with an imputer) tree estimates in training order -> accepted range."""
    blank = np.isnan(rows)
    x = np.where(blank, np.asarray(median, dtype=float), rows)
    if imputer is None:
        return x
    for model in imputer["models"]:
        i = features.index(model["variable"])
        at = np.flatnonzero(blank[:, i])
        if len(at):
            x[at, i] = estimate(model, x[at])
    low, high = (np.array([FIELDS[name][key] for name in features], dtype=float) for key in ("min", "max"))
    return np.where(blank, np.clip(x, low, high), x)
