from onnx import helper

from .graph import copy_model

CONTRIB_DOMAIN = "com.microsoft"
CONTRIB_OPS = ("QuantizeLinear", "DequantizeLinear")


def move_quantize_to_contrib(model):
    result = copy_model(model)
    moved = 0
    for node in result.graph.node:
        if node.op_type not in CONTRIB_OPS or node.domain not in ("", "ai.onnx"):
            continue
        extra = [attribute.name for attribute in node.attribute if attribute.name != "axis"]
        if extra:
            raise ValueError(f"{node.name or node.output[0]} has attributes {extra} that {CONTRIB_DOMAIN} does not support")
        node.domain = CONTRIB_DOMAIN
        moved += 1
    if moved and all(opset.domain != CONTRIB_DOMAIN for opset in result.opset_import):
        result.opset_import.append(helper.make_opsetid(CONTRIB_DOMAIN, 1))
    return result
