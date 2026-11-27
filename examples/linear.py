"""Measure ONNX quantization on multinomial logistic regression."""

import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from sklearn.linear_model import LogisticRegression

from edgebench import bench, model, variants


def export(classifier: LogisticRegression) -> onnx.ModelProto:
    # Training divides each pixel by 16. Fold that scaling into the raw-input weights.
    weights = np.asarray(classifier.coef_.T / 16, dtype=np.float32)
    bias = np.asarray(classifier.intercept_, dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["features", "weights"], ["scores"]),
            helper.make_node("Add", ["scores", "bias"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        ],
        "digits-logistic",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 64])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["batch", 10])],
        initializer=[
            numpy_helper.from_array(weights, "weights"),
            numpy_helper.from_array(bias, "bias"),
        ],
    )
    graph_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    graph_model.ir_version = 8
    onnx.checker.check_model(graph_model)
    return graph_model


def main() -> None:
    data = model.load_dataset()
    classifier = LogisticRegression(max_iter=300).fit(data.x_train / 16, data.y_train)
    print(platform.system(), platform.machine(), platform.python_version())
    for package in ("numpy", "scikit-learn", "onnx", "onnxruntime"):
        print(package, version(package))
    with TemporaryDirectory() as folder:
        paths = variants.write_variants(export(classifier), data.x_train, Path(folder))
        reference = variants.ort_predict(paths["fp32"])(data.x_test)
        np.testing.assert_allclose(
            reference, classifier.predict_proba(data.x_test / 16), atol=1e-6, rtol=1e-5
        )
        rows = []
        for name, path in paths.items():
            predict = variants.ort_predict(path)
            row = bench.measure(name, predict, path, data.x_test, data.y_test, reference, 300)
            changes = np.count_nonzero(predict(data.x_test).argmax(1) != reference.argmax(1))
            print(f"{name}: {path.stat().st_size} bytes, {changes}/{len(reference)} disagreements")
            rows.append(row)
        print(bench.to_markdown(rows))


if __name__ == "__main__":
    main()
