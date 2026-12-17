import argparse

import numpy as np
import onnx
import onnxruntime as ort

from vtaq import move_quantize_to_contrib

NUMPY_TYPES = {"tensor(float)": np.float32, "tensor(int8)": np.int8, "tensor(uint8)": np.uint8}
PAIRS = [("float", "qlinearconv"), ("float", "rewritten"), ("qlinearconv", "rewritten")]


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


def collect_outputs(sessions, samples, seed):
    rng = np.random.default_rng(seed)
    names = [item.name for item in sessions["float"].get_outputs()]
    outputs = {key: {name: [] for name in names} for key in sessions}
    for _ in range(samples):
        feed = random_feed(sessions["float"], rng)
        for key, session in sessions.items():
            for name, value in zip(names, session.run(names, feed)):
                outputs[key][name].append(value.astype(np.float64))
    return {key: {name: np.stack(values) for name, values in by_name.items()} for key, by_name in outputs.items()}


def errors(outputs):
    report = {}
    for name in outputs["float"]:
        report[name] = {"float mean square": float(np.mean(outputs["float"][name] ** 2))}
        for first, second in PAIRS:
            difference = outputs[first][name] - outputs[second][name]
            report[name][f"{first} vs {second}"] = (float(np.mean(difference**2)), float(np.abs(difference).max()))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("float")
    parser.add_argument("quantized")
    parser.add_argument("rewritten")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    sessions = {
        "float": create_session(onnx.load(args.float)),
        "qlinearconv": create_session(onnx.load(args.quantized)),
        "rewritten": create_session(move_quantize_to_contrib(onnx.load(args.rewritten))),
    }
    for name, values in errors(collect_outputs(sessions, args.samples, args.seed)).items():
        print(f"{name}  float mean square {values.pop('float mean square'):.6g}")
        for pair, (mse, largest) in values.items():
            print(f"  {pair}  mse {mse:.6g}  max {largest:.6g}")


if __name__ == "__main__":
    main()
