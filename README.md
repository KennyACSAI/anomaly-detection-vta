# anomaly-detection-vta
anomaly detection on the versatile tensor accelerator

vtaq rewrites qoperator onnx models so that requantization is only a shift like on the vta

every qlinearconv becomes convinteger then add bias then a rounding right shift then add the output zero point then clip and cast

the multiplier x_scale * w_scale / y_scale is turned into an exact power of two by shrinking the weights and the bias in the same way as ReQuantizeMutator and re_quantize in vtar

onnx has no signed shift before opset 28 so the floor shift is written as mod then sub then exact div

onnxruntime runs convinteger only for uint8 inputs so compare.py first moves int8 tensors to uint8 by adding 128 to the values and to the zero points which keeps the int32 result the same

```
pip install -r requirements.txt
python tiny_model.py --per-channel
python rewrite.py tiny_conv_qop.onnx tiny_conv_vta.onnx
python compare.py tiny_conv_qop.onnx tiny_conv_vta.onnx
python -m pytest
```
