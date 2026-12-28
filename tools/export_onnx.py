"""Convert the AdaBoost checkpoint into the ONNX file the web page runs.

    python tools/export_onnx.py build/demo      -> model.demo.onnx
    python tools/export_onnx.py private/real    -> model.onnx

Input "x": 21 standardized values as float32, in FEATURE_ORDER. The page does the
standardizing itself, in 64-bit, exactly as before. Output "score": float64.

skl2onnx was tried first. It adds the weighted votes in 32-bit, so a score equal to the
threshold came out below it in more than half of the cases. This graph is therefore built
by hand: ONNX trees give each tree's vote (+1 or -1, exact in 32-bit) and the weighted
sum is done in 64-bit, as in scikit-learn.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from export_model import ROOT, adaboost_of, load_source, require

OPSETS = {"": 17, "ai.onnx.ml": 3}


def float32_at_most(values):
    """Largest float32 that does not exceed each 64-bit value.

    Inputs are float32, so "x <= split" then gives the same answer as with the 64-bit
    split. Plain rounding can move a split up and past an input.
    """
    values = np.asarray(values, dtype=np.float64)
    rounded = values.astype(np.float32)
    lowered = np.where(rounded.astype(np.float64) > values, np.nextafter(rounded, np.float32(-np.inf)), rounded)
    require(np.isfinite(lowered).all() and (lowered.astype(np.float64) <= values).all(), "a split does not fit in float32")
    return lowered.astype(np.float32)


def tree_attributes(trees):
    """All trees as one TreeEnsembleRegressor with one output column per tree."""
    a = {key: [] for key in ("nodes_treeids", "nodes_nodeids", "nodes_featureids", "nodes_values", "nodes_modes",
                             "nodes_truenodeids", "nodes_falsenodeids", "target_treeids", "target_nodeids",
                             "target_ids", "target_weights")}
    for number, estimator in enumerate(trees):
        tree = estimator.tree_
        leaf = tree.children_left < 0
        count = tree.node_count
        a["nodes_treeids"] += [number] * count
        a["nodes_nodeids"] += range(count)
        a["nodes_featureids"] += np.where(leaf, 0, tree.feature).tolist()
        a["nodes_values"] += float32_at_most(np.where(leaf, 0.0, tree.threshold)).tolist()
        a["nodes_modes"] += np.where(leaf, "LEAF", "BRANCH_LEQ").tolist()
        a["nodes_truenodeids"] += np.where(leaf, 0, tree.children_left).tolist()
        a["nodes_falsenodeids"] += np.where(leaf, 0, tree.children_right).tolist()
        # Same as DecisionTreeClassifier.predict: the larger class wins and a tie goes to class 0.
        votes = np.where(tree.value[:, 0].argmax(axis=1) == 1, 1.0, -1.0)
        leaves = np.flatnonzero(leaf)
        a["target_treeids"] += [number] * len(leaves)
        a["target_nodeids"] += leaves.tolist()
        a["target_ids"] += [number] * len(leaves)
        a["target_weights"] += votes[leaves].tolist()
    return a


def build_onnx(source):
    features = len(source["features"])
    model = adaboost_of(source["estimator"], features)
    trees = model.estimators_
    # predict_proba for two classes is softmax([-m, m]), the same as sigmoid(2 * m).
    # Boosting can stop early; scikit-learn then leaves zero weights after the last tree.
    require(not model.estimator_weights_[len(trees):].any(), "there are more nonzero weights than trees")
    weights = 2.0 * model.estimator_weights_[:len(trees)] / model.estimator_weights_.sum()
    nodes = [
        helper.make_node("TreeEnsembleRegressor", ["x"], ["votes"], domain="ai.onnx.ml", n_targets=len(trees),
                         aggregate_function="SUM", post_transform="NONE", **tree_attributes(trees)),
        helper.make_node("Cast", ["votes"], ["votes64"], to=TensorProto.DOUBLE),
        helper.make_node("MatMul", ["votes64", "weights"], ["margin2"]),
        helper.make_node("Sigmoid", ["margin2"], ["score"]),
    ]
    graph = helper.make_graph(
        nodes, "adaboost",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, features])],
        [helper.make_tensor_value_info("score", TensorProto.DOUBLE, [None, 1])],
        [numpy_helper.from_array(weights.reshape(-1, 1).astype(np.float64), "weights")])
    result = helper.make_model(graph, producer_name="fi-web",
                               opset_imports=[helper.make_opsetid(d, v) for d, v in OPSETS.items()])
    result.ir_version = 8
    # The build step uses this to refuse an ONNX file and a JSON file from different checkpoints.
    helper.set_model_props(result, {"checkpoint_sha256": source["sha256"], "demo": str(source["demo"]).lower()})
    onnx.checker.check_model(result, full_check=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder with the run files")
    source = load_source(parser.parse_args().source)
    output = ROOT / ("model.demo.onnx" if source["demo"] else "model.onnx")
    output.write_bytes(build_onnx(source).SerializeToString())
    print(f"Wrote {output.name}: {len(source['estimator'][-1].estimators_)} trees, {output.stat().st_size / 1024:.0f} KB")
    if not source["demo"]:
        print("This is the real model. Do not commit or push it before it has been approved (see README.md).")


if __name__ == "__main__":
    main()
