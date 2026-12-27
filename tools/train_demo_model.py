"""Train a small PRACTICE model on made-up random numbers.

Nothing here comes from patients or from the paper. The ranges and the rule that
creates the labels are arbitrary. The output folder has the same files as a real
research run, so export_model.py and verify.py treat both the same way.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = Path(__file__).resolve().parents[1] / "build" / "demo"
SEED = 20260101

# Model input order (fi/config.py) with an arbitrary range for the made-up values.
RANGES = {
    "en_1day_sum_cc": (0, 2000), "day_index": (0, 14), "stool_frequency_prev1d": (0, 8),
    "iv_1day_sum_cc_prev1d": (0, 5000), "grv_prev1d": (0, 600), "icu_day_index": (0, 30),
    "heart_rate_avg": (50, 140), "age": (18, 95), "avg_lung": (0, 4), "avg_a_po2": (50, 200),
    "avg_gcs_min": (3, 15), "mild_liver_disease": (0, 1), "rate_norepinephrine": (0, 0.5),
    "avg_cardio": (0, 4), "avg_liver": (0, 4), "platelet_avg": (20, 500),
    "bilirubin_max": (0.2, 15), "creatinine_max": (0.3, 8), "weight_admit": (40, 130),
    "uo_24hr": (0, 4000), "emesis_amount_prev1d": (0, 500),
}
INTEGERS = {"day_index", "stool_frequency_prev1d", "icu_day_index", "mild_liver_disease"}
FEATURES = list(RANGES)


def made_up_data(rng, rows):
    unit = rng.random((rows, len(FEATURES)))
    low, high = np.array(list(RANGES.values()), dtype=float).T
    x = low + unit * (high - low)
    for name in INTEGERS:
        x[:, FEATURES.index(name)] = np.round(x[:, FEATURES.index(name)])
    # Arbitrary rule, only so that the trees have something to learn.
    at = lambda name: unit[:, FEATURES.index(name)]
    logit = 3 * (2.5 * at("grv_prev1d") - 2 * at("en_1day_sum_cc") + 1.5 * at("avg_liver")
             + at("emesis_amount_prev1d") + at("creatinine_max") - at("day_index") - 1.8)
    y = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)
    x[rng.random(x.shape) < 0.1] = np.nan
    return x, y


def main():
    rng = np.random.default_rng(SEED)
    x_train, y_train = made_up_data(rng, 3000)
    x_valid, y_valid = made_up_data(rng, 1000)
    median = np.nanmedian(x_train, axis=0)
    fill = lambda x: np.where(np.isnan(x), median, x)
    scaler = StandardScaler().fit(fill(x_train))

    tree = DecisionTreeClassifier(criterion="gini", max_depth=2, min_samples_split=20, min_samples_leaf=20,
                                  max_features=0.5, class_weight={0: 1, 1: 1.5}, random_state=SEED)
    model = Pipeline([("sampler", FunctionSampler(validate=False)),
                      ("clf", AdaBoostClassifier(estimator=tree, n_estimators=60, learning_rate=0.1, random_state=SEED))])
    model.fit(scaler.transform(fill(x_train)), y_train)

    # Same threshold rule as the research code: best F1 over the 1-99% validation quantiles.
    score = model.predict_proba(scaler.transform(fill(x_valid)))[:, 1]
    candidates = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 99)))
    threshold = float(max(candidates, key=lambda t: f1_score(y_valid, score >= t, zero_division=0)))

    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / "cycle_01.joblib"
    record = {"family": "adaboost", "cycle": 1, "threshold": threshold}
    joblib.dump({"fingerprint": "demo", "record": record, "estimator": model}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    files = {
        "cycle_01.json": {"fingerprint": "demo", "sha256": digest, "complete": True},
        "results.json": {"demo": True, "status": "complete", "run_id": "demo", "fingerprint": "demo", "target": "fi",
                         "ensembles": {"single_model": {"family": "adaboost", "cycle": 1, "threshold": threshold}}},
        "identity.json": {"fingerprint": "demo", "identity": {
            "prepared": {"features": FEATURES}, "dependencies": {"scikit-learn": sklearn.__version__}}},
        "preprocessing.json": {"features": FEATURES, "mean": scaler.mean_.tolist(),
                               "scale": scaler.scale_.tolist(), "median": median.tolist()},
    }
    for name, value in files.items():
        (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(f"Practice model saved to {OUT}: {len(model[-1].estimators_)} trees, threshold {threshold:.6f}")


if __name__ == "__main__":
    main()
