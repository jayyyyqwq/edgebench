"""Train an MLP on scikit-learn digits and express it as an ONNX graph and as plain NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

F32 = NDArray[np.float32]
Labels = NDArray[np.int64]


@dataclass(frozen=True)
class Dataset:
    x_train: F32
    x_test: F32
    y_train: Labels
    y_test: Labels


def load_dataset(seed: int = 0) -> Dataset:
    x, y = load_digits(return_X_y=True)
    xtr, xte, ytr, yte = train_test_split(
        x.astype(np.float32), y.astype(np.int64), test_size=0.3, random_state=seed, stratify=y
    )
    return Dataset(xtr, xte, ytr, yte)


def train(data: Dataset, hidden: tuple[int, ...], seed: int = 0) -> Pipeline:
    if not hidden or any(h < 1 for h in hidden):
        raise ValueError("hidden must be a non-empty tuple of positive sizes")
    mlp = MLPClassifier(hidden, max_iter=300, random_state=seed)
    return Pipeline([("scale", StandardScaler()), ("mlp", mlp)]).fit(data.x_train, data.y_train)


def to_onnx(pipe: Pipeline) -> onnx.ModelProto:
    """Scaler, ReLU layers (MatMul + Add) and softmax: input `features`, output `probabilities`."""
    scaler: StandardScaler = pipe.named_steps["scale"]
    mlp: MLPClassifier = pipe.named_steps["mlp"]
    inits = [
        numpy_helper.from_array(np.asarray(scaler.mean_, np.float32), "mean"),
        numpy_helper.from_array(np.asarray(1.0 / scaler.scale_, np.float32), "inv_scale"),
    ]
    nodes = [
        helper.make_node("Sub", ["features", "mean"], ["centred"]),
        helper.make_node("Mul", ["centred", "inv_scale"], ["x0"]),
    ]
    current, last = "x0", len(mlp.coefs_) - 1
    for i, (w, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_, strict=True)):
        inits += [
            numpy_helper.from_array(np.asarray(w, np.float32), f"w{i}"),
            numpy_helper.from_array(np.asarray(b, np.float32), f"b{i}"),
        ]
        nodes += [
            helper.make_node("MatMul", [current, f"w{i}"], [f"mm{i}"]),
            helper.make_node("Add", [f"mm{i}", f"b{i}"], [f"z{i}"]),
        ]
        if i == last:
            nodes.append(helper.make_node("Softmax", [f"z{i}"], ["probabilities"], axis=1))
        else:
            nodes.append(helper.make_node("Relu", [f"z{i}"], [f"a{i}"]))
            current = f"a{i}"
    n_in, n_out = mlp.coefs_[0].shape[0], mlp.coefs_[-1].shape[1]
    graph = helper.make_graph(
        nodes,
        "digits-mlp",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", n_in])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["batch", n_out])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def numpy_forward(pipe: Pipeline, x: F32) -> F32:
    """The same network in plain NumPy: the reference every runtime must agree with."""
    scaler: StandardScaler = pipe.named_steps["scale"]
    mlp: MLPClassifier = pipe.named_steps["mlp"]
    a = (x - scaler.mean_.astype(np.float32)) / scaler.scale_.astype(np.float32)
    last = len(mlp.coefs_) - 1
    for i, (w, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_, strict=True)):
        a = a @ w.astype(np.float32) + b.astype(np.float32)
        if i < last:
            a = np.maximum(a, 0.0)
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
