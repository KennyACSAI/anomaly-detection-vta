import argparse

import onnx

from vtaq import make_conv_integer_ort_compatible, requantize_qlinearconv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--node", action="append")
    parser.add_argument("--ort", action="store_true")
    args = parser.parse_args()
    model, replaced = requantize_qlinearconv(onnx.load(args.input), args.node)
    if args.ort:
        model = make_conv_integer_ort_compatible(model)
    onnx.checker.check_model(model)
    onnx.save(model, args.output)
    print(f"replaced {len(replaced)} qlinearconv nodes {' '.join(replaced)}")


if __name__ == "__main__":
    main()
