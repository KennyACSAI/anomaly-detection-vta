import importlib.util
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper, version_converter
from onnx.reference import ReferenceEvaluator

from compare import collect_outputs, create_session, errors
from tiny_model import INPUT_NAME, INPUT_SHAPE, write_tiny_models
from vtaq import move_quantize_to_contrib, power_of_two_requantize, requantize_qlinearconv
from vtaq.graph import default_opset
from vtaq.requantize import MAX_ALU_SHIFT, SHIFT_OPSET

VTAR_UTILS = Path(os.environ.get("VTAR_UTILS", r"C:\vtar\repo\python\vtar\utils.py"))
PADS = (1, 1, 1, 1)
X_SHAPE = (1, 3, 9, 9)
CASES = [(False, False), (True, False), (True, True)]


def qlinearconv_case(seed, per_channel, left_shift=False):
    rng = np.random.default_rng(seed)
    channels = 6
    if per_channel:
        w_scale = rng.uniform(0.002, 0.02, channels).astype(np.float32)
        if left_shift:
            w_scale[0] = 4.0
        w_zero_point = np.zeros(channels, np.int8)
    else:
        w_scale = np.array(0.01, np.float32)
        w_zero_point = np.array(0, np.int8)
    constants = {
        "x_scale": np.array(0.05, np.float32),
        "x_zero_point": np.array(-5, np.int8),
        "w": rng.integers(-127, 128, (channels, 3, 3, 3)).astype(np.int8),
        "w_scale": w_scale,
        "w_zero_point": w_zero_point,
        "y_scale": np.array(0.08, np.float32),
        "y_zero_point": np.array(7, np.int8),
        "bias": rng.integers(-2000, 2000, channels).astype(np.int32),
    }
    node = helper.make_node("QLinearConv", ["x", *constants], ["y"], name="conv", pads=list(PADS))
    graph = helper.make_graph(
        [node],
        "case",
        [helper.make_tensor_value_info("x", TensorProto.INT8, X_SHAPE)],
        [helper.make_tensor_value_info("y", TensorProto.INT8, (1, 6, 9, 9))],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    x = rng.integers(-128, 128, X_SHAPE).astype(np.int8)
    return model, constants, x


def integer_conv(x, w, x_zero_point, w_zero_point):
    padding = ((0, 0), (0, 0), (PADS[0], PADS[2]), (PADS[1], PADS[3]))
    padded = np.pad(x.astype(np.int64) - int(x_zero_point), padding)
    kernel = w.astype(np.int64) - np.asarray(w_zero_point, np.int64).reshape(-1, 1, 1, 1)
    _, _, height, width = padded.shape
    _, _, kernel_height, kernel_width = kernel.shape
    out = np.zeros((x.shape[0], kernel.shape[0], height - kernel_height + 1, width - kernel_width + 1), np.int64)
    for i in range(out.shape[2]):
        for j in range(out.shape[3]):
            patch = padded[:, :, i:i + kernel_height, j:j + kernel_width]
            out[:, :, i, j] = np.einsum("nchw,mchw->nm", patch, kernel)
    return out


def vtar_reference(constants, x):
    n, w, bias = power_of_two_requantize(
        constants["x_scale"],
        constants["w_scale"],
        constants["y_scale"],
        constants["w"],
        constants["w_zero_point"],
        constants["bias"],
    )
    n = np.maximum(n, -2 * MAX_ALU_SHIFT).astype(np.int64)
    shift = -n.reshape(1, -1, 1, 1) if n.ndim else -n
    accumulator = integer_conv(x, w, constants["x_zero_point"], constants["w_zero_point"])
    accumulator = accumulator + bias.reshape(1, -1, 1, 1)
    accumulator = accumulator + np.where(shift > 0, np.left_shift(1, np.maximum(shift - 1, 0)), 0)
    right = accumulator >> np.maximum(shift, 0)
    left = accumulator << np.maximum(-shift, 0)
    accumulator = np.where(shift >= 0, right, left)
    return np.clip(accumulator + int(constants["y_zero_point"]), -128, 127).astype(np.int8)


def run_onnxruntime(model, feed):
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, feed)[0]


@pytest.mark.skipif(not VTAR_UTILS.exists(), reason="vtar utils.py not found")
@pytest.mark.parametrize("per_channel", [False, True])
def test_port_matches_vtar_re_quantize(per_channel):
    spec = importlib.util.spec_from_file_location("vtar_utils", VTAR_UTILS)
    vtar_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vtar_utils)
    for seed in range(50):
        _, c, _ = qlinearconv_case(seed, per_channel)
        arguments = (c["x_scale"], c["w_scale"], c["y_scale"], c["w"], c["w_zero_point"], c["bias"])
        for ours, theirs in zip(power_of_two_requantize(*arguments), vtar_utils.re_quantize(*arguments)):
            assert ours.dtype == theirs.dtype
            np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("per_channel,left_shift", CASES)
def test_rewrite_matches_vtar_semantics(per_channel, left_shift):
    model, constants, x = qlinearconv_case(0, per_channel, left_shift)
    rewritten, replaced = requantize_qlinearconv(model)
    onnx.checker.check_model(rewritten)
    assert replaced == ["conv"]
    assert default_opset(rewritten) == SHIFT_OPSET
    op_types = {node.op_type for node in rewritten.graph.node}
    assert "BitShift" in op_types
    assert not op_types & {"QLinearConv", "Mod", "Div", "Mul"}
    result = ReferenceEvaluator(rewritten).run(None, {"x": x})[0]
    np.testing.assert_array_equal(result, vtar_reference(constants, x))


@pytest.mark.parametrize("per_channel,left_shift", CASES)
def test_onnxruntime_matches_reference_evaluator(per_channel, left_shift):
    model, _, x = qlinearconv_case(1, per_channel, left_shift)
    rewritten, _ = requantize_qlinearconv(model)
    expected = ReferenceEvaluator(rewritten).run(None, {"x": x})[0]
    np.testing.assert_array_equal(run_onnxruntime(rewritten, {"x": x}), expected)


def test_node_selection():
    model, _, _ = qlinearconv_case(2, True)
    _, replaced = requantize_qlinearconv(model, ["conv"])
    assert replaced == ["conv"]
    with pytest.raises(ValueError):
        requantize_qlinearconv(model, ["missing"])


@pytest.mark.parametrize("per_channel", [False, True])
def test_quantized_tiny_model(tmp_path, per_channel):
    quantized_path = tmp_path / "qop.onnx"
    write_tiny_models(tmp_path / "float.onnx", quantized_path, per_channel)
    model = onnx.load(str(quantized_path))
    count = sum(node.op_type == "QLinearConv" for node in model.graph.node)
    rewritten, replaced = requantize_qlinearconv(model)
    assert count == len(replaced) == 2
    runnable = move_quantize_to_contrib(rewritten)
    onnx.checker.check_model(runnable)
    feed = {INPUT_NAME: np.random.default_rng(3).standard_normal(INPUT_SHAPE).astype(np.float32)}
    expected = run_onnxruntime(model, feed)
    actual = run_onnxruntime(runnable, feed)
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("per_channel", [False, True])
def test_contrib_quantize_matches_onnx_quantize(tmp_path, per_channel):
    quantized_path = tmp_path / "qop.onnx"
    write_tiny_models(tmp_path / "float.onnx", quantized_path, per_channel)
    model = onnx.load(str(quantized_path))
    converted = version_converter.convert_version(model, SHIFT_OPSET)
    moved = move_quantize_to_contrib(converted)
    assert {node.domain for node in moved.graph.node if "QuantizeLinear" in node.op_type} == {"com.microsoft"}
    feed = {INPUT_NAME: np.random.default_rng(4).standard_normal(INPUT_SHAPE).astype(np.float32)}
    np.testing.assert_array_equal(run_onnxruntime(moved, feed), run_onnxruntime(model, feed))


def test_compare_reports_mse(tmp_path):
    float_path = tmp_path / "float.onnx"
    quantized_path = tmp_path / "qop.onnx"
    write_tiny_models(float_path, quantized_path, True)
    rewritten, _ = requantize_qlinearconv(onnx.load(str(quantized_path)))
    sessions = {
        "float": create_session(onnx.load(str(float_path))),
        "qlinearconv": create_session(onnx.load(str(quantized_path))),
        "rewritten": create_session(move_quantize_to_contrib(rewritten)),
    }
    report = errors(collect_outputs(sessions, 4, 1))["output"]
    assert report["float mean square"] > 0
    for pair in ("float vs qlinearconv", "float vs rewritten", "qlinearconv vs rewritten"):
        mse, largest = report[pair]
        assert np.isfinite(mse) and 0 <= mse <= largest**2
