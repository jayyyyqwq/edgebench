"""Build the model variants: fp32, int8 with dynamic quantisation, int8 with static quantisation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

from edgebench.model import F32

Predict = Callable[[F32], F32]


class _Calibration(CalibrationDataReader):
    """Feeds a few hundred training rows so static quantisation can choose activation ranges."""

    def __init__(self, x: F32, batch: int = 32) -> None:
        self._batches = iter([{"features": x[i : i + batch]} for i in range(0, len(x), batch)])

    def get_next(self) -> dict[str, F32] | None:
        return next(self._batches, None)


def session(path: Path) -> ort.InferenceSession:
    """One thread, so differences between variants come from the model, not from parallelism."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def ort_predict(path: Path) -> Predict:
    sess = session(path)
    return lambda x: sess.run(["probabilities"], {"features": x})[0]


def write_variants(model: onnx.ModelProto, calibration: F32, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32 = out_dir / "model-fp32.onnx"
    onnx.save(model, fp32)
    dynamic = out_dir / "model-int8-dynamic.onnx"
    quantize_dynamic(str(fp32), str(dynamic), weight_type=QuantType.QInt8)
    static = out_dir / "model-int8-static.onnx"
    quantize_static(
        str(fp32),
        str(static),
        _Calibration(np.ascontiguousarray(calibration[:256])),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    return {"fp32": fp32, "int8-dynamic": dynamic, "int8-static": static}
