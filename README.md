# EdgeBench

A CPU benchmark for comparing full-precision and quantized ONNX models.

On the bundled digits benchmark, static INT8 reduced the ONNX file from 1,177 KB to 299 KB and increased batch-64 throughput by 1.82×. Test accuracy was 98.148% for both models.

## Quickstart

Train the bundled digits model and compare accuracy, model size, and inference latency across three formats.

```sh
uv sync --locked
uv run --locked edgebench run
```

Run `bash run.sh` for checks followed by the demo.

Quantising a model is easy. Knowing what it cost you is the part people skip. edgebench trains a network, exports it to ONNX, builds int8 versions (dynamic and static quantisation) and puts size, latency and accuracy side by side, with a plain NumPy forward pass as the correctness reference.

```mermaid
flowchart LR
    D[scikit-learn digits] --> T[Train MLP]
    T --> N[NumPy forward pass: reference]
    T --> F[ONNX fp32]
    F --> Q1[int8 dynamic]
    F --> Q2[int8 static: calibrated on train rows]
    N --> B{Benchmark}
    F --> B
    Q1 --> B
    Q2 --> B
    B --> R[size, p50/p99, rows/s, accuracy, agreement]
```

[Timing and prediction agreement](src/edgebench/bench.py) · [ONNX equivalence checks](tests/test_edgebench.py)

## Demo output

![CPU inference size, accuracy, latency, and throughput by ONNX format](docs/images/demo.png)

## Result

MLP 64-512-512-10 on scikit-learn digits, one CPU thread, Windows laptop. Timings are from one run of the quickstart command.

| variant | size (KB) | accuracy | agrees with fp32 | max prob diff | p50 batch 1 (ms) | p99 batch 1 (ms) | rows/s batch 64 |
|---|---|---|---|---|---|---|---|
| numpy | - | 98.148% | 100.000% | 0.0000 | 0.249 | 0.386 | 80,241 |
| fp32 | 1,177 | 98.148% | 100.000% | 0.0000 | 0.036 | 0.059 | 155,718 |
| int8-dynamic | 300 | 98.148% | 99.630% | 0.3426 | 0.027 | 0.035 | 268,119 |
| int8-static | 299 | 98.148% | 99.630% | 0.4234 | 0.031 | 0.038 | 283,061 |

- The static INT8 model is 75% smaller. At batch size 1, its median latency improved by 0.005 ms in this run.
- Each INT8 variant disagrees with FP32 on 2 of the 540 held-out rows. Prediction agreement captures changes that aggregate accuracy hides.
- The NumPy reference checks the FP32 ONNX export on the same inputs.

## Logistic regression on the same digits

Does INT8 still improve throughput when the classifier has just one matrix multiplication? The [linear benchmark](examples/linear.py) fits multinomial logistic regression on the same split and checks FP32 ONNX probabilities against scikit-learn before timing inference.

| ONNX format | File bytes | Accuracy | Predictions changed vs FP32 (540 rows) | Median batch-1 latency | Batch-64 rows/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2,847 | 97.037% | 0 | 0.014 ms | 3,413,333 |
| Dynamic INT8 | 1,615 | 96.852% | 1 | 0.016 ms | 2,298,025 |
| Static INT8 | 2,844 | 96.852% | 1 | 0.022 ms | 1,916,168 |

FP32 had the highest throughput in this run. Static quantization saved just three bytes in the small graph. Both quantized formats changed one prediction each. The larger MLP and the linear model illustrate why a deployment benchmark needs the actual model and workload.

Reproduce with `uv run --locked python examples/linear.py`. This run used Windows x86-64, Python 3.12.10, NumPy 2.5.4, scikit-learn 1.9.1, ONNX 1.23.2 and ONNX Runtime 1.31.1. Each CPU session used one intra-op and one inter-op thread. Each batch size had 20 warm-up calls, followed by 300 timed calls at batch 1 or 60 at batch 64. Throughput uses the median duration of a repeated 64-row input. These measurements cover inference on this machine and exclude model loading.

## Run it

```bash
uv run edgebench run --hidden 1024,1024 --iters 500 --out results
```

`--out` keeps the `.onnx` files and a `results.json`.

## How it is measured

- A single intra-op thread for every ONNX session, so a gap comes from the model and not from parallelism.
- 20 warm-up calls, then timed calls with `perf_counter_ns`; p50 and p99 over those calls at batch 1, throughput from the median call at batch 64.
- Agreement and maximum probability gap are measured against the NumPy reference on the whole test set.
- Static quantisation calibrates activation ranges on 256 training rows, in QDQ format.

## Layout

```
src/edgebench/model.py     dataset, MLP, ONNX export, NumPy reference
src/edgebench/variants.py  dynamic and static quantisation, ONNX Runtime sessions
src/edgebench/bench.py     timing, accuracy and agreement, markdown table
src/edgebench/cli.py       `edgebench run`
```

## Testing

```bash
uv run pytest
```

Checks that the ONNX graph matches scikit-learn and NumPy, that quantised models are smaller and still agree on over 97% of rows, and that the measurement helper reports consistent numbers.

## Limits

- CPU only, one thread. GPU, NPU and mobile runtimes behave differently.
- Digits is easy: 98% accuracy leaves little room to lose. A harder task would show a larger quantisation cost.
- Only MatMul layers are quantised; this is a dense network, not a convolutional one.
- Latency numbers come from a desktop OS with a shared scheduler. Treat sub-0.05 ms differences as noise.
- The Dockerfile was written but not run.

## Licence

MIT.
