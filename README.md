# anomaly-detection-vta
anomaly detection on the versatile tensor accelerator

vtaq rewrites qoperator onnx models so that requantization is only a shift like on the vta

every qlinearconv becomes int8 convinteger then add bias then a rounding shift then add the output zero point then clip and cast

the multiplier x_scale * w_scale / y_scale is turned into an exact power of two 2^n by shrinking the weights and the bias in the same way as ReQuantizeMutator and re_quantize in vtar

the shift goes both ways like the vta alu, left by n when n >= 0 and right by -n otherwise, written as neg then two bitshift then greaterorequal then where, signed bitshift needs opset 28 so the rewrite converts the model to opset 28 first

onnxruntime 1.32 has no cpu kernel for quantizelinear and dequantizelinear at opset 28, so compare.py and rewrite.py --ort move these two nodes to the com.microsoft domain where onnxruntime runs the same operators

compare.py feeds the three models standard normal inputs, the distribution tiny_model.py calibrates with but drawn with another seed, and prints the mse of float vs qlinearconv, float vs rewritten and qlinearconv vs rewritten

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
python compare.py tiny_conv_float.onnx tiny_conv_qop.onnx tiny_conv_vta.onnx
python -m pytest
```
