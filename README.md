# anomaly-detection-vta
anomaly detection on the versatile tensor accelerator

vtaq rewrites qoperator onnx models so that requantization is only a shift like on the vta

every qlinearconv becomes convinteger then add bias then a rounding right shift then add the output zero point then clip and cast

the multiplier x_scale * w_scale / y_scale is turned into an exact power of two by shrinking the weights and the bias in the same way as ReQuantizeMutator and re_quantize in vtar

onnx has no signed shift before opset 28 so the floor shift is written as mod then sub then exact div

compare.py still moves int8 tensors to uint8 by adding 128 to the values and to the zero points which keeps the int32 result the same, onnxruntime 1.23 needed this and 1.32 runs int8 convinteger directly

## setup

onnxruntime is a submodule in 3rdparty pinned at the tag v1.32.0 and build_onnxruntime.py builds it from source and installs the wheel into the virtual environment that runs the script

```
git submodule update --init 3rdparty/onnxruntime
python -m venv .venv
.venv/bin/python -m pip install -r requirements-build.txt -r requirements.txt
.venv/bin/python build_onnxruntime.py
```

on windows use .venv\Scripts\python and have visual studio 2022 with the c++ workload installed

the wheel is written to build/onnxruntime/Release/dist or on windows to build/onnxruntime/Release/Release/dist, --parallel sets the number of jobs and --install-only reinstalls the last wheel without building

## usage

```
python tiny_model.py --per-channel
python rewrite.py tiny_conv_qop.onnx tiny_conv_vta.onnx
python compare.py tiny_conv_qop.onnx tiny_conv_vta.onnx
python -m pytest
```
