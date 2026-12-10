import argparse

import numpy as np
import onnx
import onnxruntime as ort

from vtaq import make_conv_integer_ort_compatible

NUMPY_TYPES = {"tensor(float)": np.float32, "tensor(int8)": np.int8, "tensor(uint8)": np.uint8}


def create_session(model):
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


def random_feed(session, rng):
    feed = {}
    for item in session.get_inputs():
        shape = [dim if isinstance(dim, int) else 1 for dim in item.shape]
        dtype = NUMPY_TYPES[item.type]
        if dtype == np.float32:
            feed[item.name] = rng.standard_normal(shape).astype(dtype)
        else:
            info = np.iinfo(dtype)
            feed[item.name] = rng.integers(info.min, info.max + 1, shape).astype(dtype)
    return feed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original")
    parser.add_argument("rewritten")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    original = create_session(onnx.load(args.original))
    rewritten = create_session(make_conv_integer_ort_compatible(onnx.load(args.rewritten)))
    rng = np.random.default_rng(args.seed)
    names = [item.name for item in original.get_outputs()]
    differences = {name: [] for name in names}
    for _ in range(args.samples):
        feed = random_feed(original, rng)
        for name, expected, actual in zip(names, original.run(names, feed), rewritten.run(names, feed)):
            difference = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
            differences[name].append(difference.ravel())
    for name, values in differences.items():
        values = np.concatenate(values)
        print(f"{name}  max {values.max():.6g}  mean {values.mean():.6g}  equal {np.mean(values == 0):.1%}")


if __name__ == "__main__":
    main()
