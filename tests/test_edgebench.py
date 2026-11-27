from pathlib import Path

import numpy as np
import onnx
import pytest

from edgebench import bench, cli, model, variants


@pytest.fixture(scope="module")
def trained():
    data = model.load_dataset()
    return data, model.train(data, (64, 32))


def test_onnx_matches_sklearn_and_numpy(trained, tmp_path: Path) -> None:
    data, pipe = trained
    path = tmp_path / "m.onnx"
    onnx.save(model.to_onnx(pipe), path)
    expected = pipe.predict_proba(data.x_test)
    np.testing.assert_allclose(model.numpy_forward(pipe, data.x_test), expected, atol=1e-4)
    np.testing.assert_allclose(variants.ort_predict(path)(data.x_test), expected, atol=1e-4)


def test_quantised_variants_are_smaller_and_close(trained, tmp_path: Path) -> None:
    data, pipe = trained
    paths = variants.write_variants(model.to_onnx(pipe), data.x_train, tmp_path)
    assert set(paths) == {"fp32", "int8-dynamic", "int8-static"}
    fp32_size = paths["fp32"].stat().st_size
    assert paths["int8-dynamic"].stat().st_size < fp32_size * 0.5
    reference = model.numpy_forward(pipe, data.x_test)
    for name in ("int8-dynamic", "int8-static"):
        probs = variants.ort_predict(paths[name])(data.x_test)
        assert (probs.argmax(1) == reference.argmax(1)).mean() > 0.97, name


def test_measure_reports_consistent_numbers(trained) -> None:
    data, pipe = trained
    ref = model.numpy_forward(pipe, data.x_test)
    row = bench.measure(
        "numpy", lambda x: model.numpy_forward(pipe, x), None, data.x_test, data.y_test, ref, 10
    )
    assert row.agreement == 1.0 and row.max_prob_diff == 0.0
    assert row.p50_ms_b1 <= row.p99_ms_b1 and row.rows_per_s_b64 > 0
    assert "| numpy |" in bench.to_markdown([row])


def test_invalid_inputs_are_refused(trained) -> None:
    data, _ = trained
    with pytest.raises(ValueError):
        model.train(data, ())
    with pytest.raises(ValueError):
        bench.latencies_ms(lambda x: x, data.x_test[:1], iters=2)
    assert cli.main(["run", "--hidden", "abc"]) == 1
