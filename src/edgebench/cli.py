"""Command line: `edgebench run`."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from edgebench import bench, model, variants


def run(hidden: tuple[int, ...], iters: int, out_dir: Path | None) -> list[bench.Row]:
    data = model.load_dataset()
    pipe = model.train(data, hidden)
    reference = model.numpy_forward(pipe, data.x_test)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        paths = variants.write_variants(model.to_onnx(pipe), data.x_train, Path(out_dir or tmp))
        rows = [
            bench.measure(
                "numpy",
                lambda x: model.numpy_forward(pipe, x),
                None,
                data.x_test,
                data.y_test,
                reference,
                iters,
            )
        ]
        for name, path in paths.items():
            rows.append(
                bench.measure(
                    name,
                    variants.ort_predict(path),
                    path,
                    data.x_test,
                    data.y_test,
                    reference,
                    iters,
                )
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="edgebench", description="fp32 vs int8 ONNX inference.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train, quantise and benchmark")
    r.add_argument("--hidden", default="512,512", help="hidden layer sizes, comma separated")
    r.add_argument("--iters", type=int, default=300, help="timed calls per measurement")
    r.add_argument("--out", help="directory to keep the .onnx files and results.json")
    args = p.parse_args(argv)
    try:
        hidden = tuple(int(h) for h in args.hidden.split(","))
        out = Path(args.out) if args.out else None
        rows = run(hidden, args.iters, out)
    except (ValueError, OSError) as exc:
        print(f"edgebench: {exc}", file=sys.stderr)
        return 1
    print(f"\nMLP {hidden}, scikit-learn digits, one CPU thread\n")
    print(bench.to_markdown(rows))
    if out:
        (out / "results.json").write_text(
            json.dumps(bench.to_dicts(rows), indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
