"""Loads the study cohort ON THE RESEARCH SERVER. It contains patient data: never print or save rows."""
import sys
from pathlib import Path

import numpy as np

from export_model import FEATURE_ORDER, require

SEED = 42


def load_partitions(fi_repo, data_dir, source):
    """Train, Validation and Holdout as {name: (21 variables before imputation, FI labels)}.

    The research code itself reads and splits the cohort, so the rows are those of the study.
    MIMIC-IV Test is read by that code but is dropped here at once.
    """
    sys.path.insert(0, str(Path(fi_repo).resolve()))
    from fi.config import FEATURES, PrepareConfig
    from fi.helpers import _split_main_cohort
    from fi.preparation import _numeric, build_cohorts

    require(list(FEATURES) == FEATURE_ORDER, "the variable order of the research code differs")
    main = build_cohorts(PrepareConfig(data_dir=Path(data_dir), seed=SEED, target="fi"))[0]
    _, train, validation, holdout, _ = _split_main_cohort(main, seed=SEED, target="fi")
    parts = {name: (_numeric(frame)[FEATURE_ORDER], frame["fi"].to_numpy(dtype=int))
             for name, frame in (("Train", train), ("Validation", validation), ("Holdout", holdout))}
    check_train(*parts["Train"], source)
    return parts


def check_train(x, y, source):
    """These must be the rows the AdaBoost model was trained on."""
    rows, positives = source["train_rows"]
    require((len(y), int(y.sum())) == (rows, positives),
            f"Train has {len(y)} rows with {int(y.sum())} FI; the model was trained on {rows} with {positives}")
    # A variable without missing values was never imputed, so its mean and spread must be the saved ones.
    complete = [i for i, name in enumerate(FEATURE_ORDER) if not x[name].isna().any()]
    require(len(complete) > 0, "no variable is complete in Train, so the rows cannot be checked")
    values = x.to_numpy()[:, complete]
    pre = source["preprocessing"]
    for label, found, saved in (("mean", values.mean(axis=0), pre["mean"]), ("scale", values.std(axis=0), pre["scale"])):
        require(np.allclose(found, np.array(saved)[complete], rtol=1e-9, atol=1e-12),
                f"the {label} of a complete variable differs from the saved training statistics")
    print(f"Train rows match the model: {rows} rows, {positives} FI, {len(complete)} complete variables checked")
