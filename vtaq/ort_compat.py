import numpy as np
import onnx
from onnx import TensorProto, helper, shape_inference

from .graph import (
    NameGenerator,
    add_initializer,
    constant_array,
    copy_model,
    initializer_map,
    rebuild_nodes,
    remove_unused_initializers,
)


def element_types(model):
    graph = shape_inference.infer_shapes(model).graph
    types = {}
    for item in list(graph.input) + list(graph.output) + list(graph.value_info):
        types[item.name] = item.type.tensor_type.elem_type
    for tensor in graph.initializer:
        types[tensor.name] = tensor.data_type
    return types


def as_uint8(array):
    return (np.asarray(array).astype(np.int16) + 128).astype(np.uint8)


def make_conv_integer_ort_compatible(model):
    result = copy_model(model)
    graph = result.graph
    initializers = initializer_map(graph)
    names = NameGenerator(result)
    types = element_types(result)
    converted = {}
    new_nodes = []
    for node in graph.node:
        if node.op_type != "ConvInteger":
            new_nodes.append(node)
            continue
        inputs = list(node.input) + [""] * (4 - len(node.input))
        x, w, x_zero_point, w_zero_point = inputs[:4]
        w_array = constant_array(initializers, w)
        if w_array.dtype == np.int8:
            w_zero = constant_array(initializers, w_zero_point) if w_zero_point else np.zeros((), np.int8)
            inputs[1] = add_initializer(graph, names, f"{w}_uint8", as_uint8(w_array))
            inputs[3] = add_initializer(graph, names, f"{w_zero_point or w}_zero_point_uint8", as_uint8(w_zero))
        x_type = types.get(x)
        if x_type is None and x_zero_point in initializers:
            x_type = initializers[x_zero_point].data_type
        if x_type == TensorProto.INT8:
            x_zero = constant_array(initializers, x_zero_point) if x_zero_point else np.zeros((), np.int8)
            if x not in converted:
                widened = names.new(f"{x}_int32")
                shifted = names.new(f"{x}_plus_128")
                narrowed = names.new(f"{x}_uint8")
                offset = add_initializer(graph, names, f"{x}_offset", np.array(128, np.int32))
                new_nodes.append(
                    helper.make_node("Cast", [x], [widened], name=names.new(f"{widened}_node"), to=TensorProto.INT32)
                )
                new_nodes.append(helper.make_node("Add", [widened, offset], [shifted], name=names.new(f"{shifted}_node")))
                new_nodes.append(
                    helper.make_node(
                        "Cast", [shifted], [narrowed], name=names.new(f"{narrowed}_node"), to=TensorProto.UINT8
                    )
                )
                converted[x] = narrowed
            inputs[0] = converted[x]
            inputs[2] = add_initializer(graph, names, f"{x_zero_point or x}_zero_point_uint8", as_uint8(x_zero))
        replacement = onnx.NodeProto()
        replacement.CopyFrom(node)
        del replacement.input[:]
        replacement.input.extend(inputs)
        new_nodes.append(replacement)
    rebuild_nodes(graph, new_nodes)
    remove_unused_initializers(graph)
    return result
