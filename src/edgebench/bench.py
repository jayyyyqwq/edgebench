"""Measure size, latency and accuracy for each variant."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from edgebench.model import F32, Labels
from edgebench.variants import Predict


@dataclass(frozen=True)
class Row:
    variant: str
    size_kb: float | None
    accuracy: float
    agreement: float  # fraction of test rows where the predicted class equals fp32's
    max_prob_diff: float  # largest absolute probability gap to fp32
    p50_ms_b1: float
    p99_ms_b1: float
    rows_per_s_b64: float


def latencies_ms(predict: Predict, batch: F32, iters: int, warmup: int = 20) -> np.ndarray:
    if iters < 10:
        raise ValueError("iters must be at least 10")
    for _ in range(warmup):
        predict(batch)
    out = np.empty(iters)
    for i in range(iters):
        start = time.perf_counter_ns()
        predict(batch)
        out[i] = (time.perf_counter_ns() - start) / 1e6
    return out


def measure(
    name: str,
    predict: Predict,
    path: Path | None,
    x_test: F32,
    y_test: Labels,
    reference: F32,
    iters: int,
) -> Row:
    probs = predict(x_test)
    one = np.ascontiguousarray(x_test[:1])
    big = np.ascontiguousarray(np.resize(x_test, (64, x_test.shape[1])))
    lat1 = latencies_ms(predict, one, iters)
    lat64 = latencies_ms(predict, big, max(iters // 5, 10))
    return Row(
        variant=name,
        size_kb=None if path is None else path.stat().st_size / 1024,
        accuracy=float((probs.argmax(1) == y_test).mean()),
        agreement=float((probs.argmax(1) == reference.argmax(1)).mean()),
        max_prob_diff=float(np.abs(probs - reference).max()),
        p50_ms_b1=float(np.percentile(lat1, 50)),
        p99_ms_b1=float(np.percentile(lat1, 99)),
        rows_per_s_b64=float(64 / (np.median(lat64) / 1000)),
    )


def to_markdown(rows: list[Row]) -> str:
    head = (
        "| variant | size (KB) | accuracy | agrees with fp32 | max prob diff "
        "| p50 batch 1 (ms) | p99 batch 1 (ms) | rows/s batch 64 |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        size = "-" if r.size_kb is None else f"{r.size_kb:,.0f}"
        lines.append(
            f"| {r.variant} | {size} | {r.accuracy:.3%} | {r.agreement:.3%} "
            f"| {r.max_prob_diff:.4f} | {r.p50_ms_b1:.3f} "
            f"| {r.p99_ms_b1:.3f} | {r.rows_per_s_b64:,.0f} |"
        )
    return head + "\n".join(lines) + "\n"


def to_dicts(rows: list[Row]) -> list[dict[str, object]]:
    return [asdict(r) for r in rows]
