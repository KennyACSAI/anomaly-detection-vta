import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

INPUT_NAME = "input"
INPUT_SHAPE = (1, 3, 32, 32)


class RandomImages(CalibrationDataReader):
    def __init__(self, count, seed):
        rng = np.random.default_rng(seed)
        batches = [{INPUT_NAME: rng.standard_normal(INPUT_SHAPE).astype(np.float32)} for _ in range(count)]
        self.batches = iter(batches)

    def get_next(self):
        return next(self.batches, None)


def build_float_model(seed=0):
    rng = np.random.default_rng(seed)
    weights = [
        numpy_helper.from_array((rng.standard_normal((8, 3, 3, 3)) * 0.3).astype(np.float32), "conv1_w"),
        numpy_helper.from_array((rng.standard_normal(8) * 0.1).astype(np.float32), "conv1_b"),
        numpy_helper.from_array((rng.standard_normal((16, 8, 3, 3)) * 0.2).astype(np.float32), "conv2_w"),
        numpy_helper.from_array((rng.standard_normal(16) * 0.1).astype(np.float32), "conv2_b"),
    ]
    nodes = [
        helper.make_node("Conv", [INPUT_NAME, "conv1_w", "conv1_b"], ["conv1"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv1"], ["relu1"], name="relu1"),
        helper.make_node(
            "Conv", ["relu1", "conv2_w", "conv2_b"], ["output"], name="conv2", pads=[1, 1, 1, 1], strides=[2, 2]
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_conv",
        [helper.make_tensor_value_info(INPUT_NAME, TensorProto.FLOAT, INPUT_SHAPE)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, (1, 16, 16, 16))],
        weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def write_tiny_models(float_path, quantized_path, per_channel=False, seed=0):
    onnx.save(build_float_model(seed), str(float_path))
    quantize_static(
        str(float_path),
        str(quantized_path),
        RandomImages(16, seed),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="tiny_conv")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    float_path = f"{args.prefix}_float.onnx"
    quantized_path = f"{args.prefix}_qop.onnx"
    write_tiny_models(float_path, quantized_path, args.per_channel, args.seed)
    print(f"wrote {float_path} and {quantized_path}")


if __name__ == "__main__":
    main()
