import numpy as np
from onnx import helper

from .graph import (
    NameGenerator,
    add_initializer,
    constant_array,
    copy_model,
    default_opset,
    initializer_map,
    rebuild_nodes,
    remove_unused_initializers,
)

MAX_ALU_SHIFT = 15
MIN_OPSET = 12


def power_of_two_requantize(x_scale, w_scale, y_scale, w, w_zero_point, bias):
    multiplier = w_scale * x_scale / y_scale
    n = np.ceil(np.log2(multiplier))
    power = np.exp2(n)
    new_w_scale = power / multiplier * w_scale
    shrink = w_scale / new_w_scale
    axis_shape = (-1,) + (1,) * (w.ndim - 1)
    zero_point = np.asarray(w_zero_point)
    shrink_w = shrink.reshape(axis_shape) if shrink.ndim == 1 else shrink
    zero_point_w = zero_point.reshape(axis_shape) if zero_point.ndim == 1 else zero_point
    centered = w.astype(np.int16) - zero_point_w.astype(np.int16)
    w_info = np.iinfo(w.dtype)
    new_w = np.clip(np.round(shrink_w * centered + zero_point_w), w_info.min, w_info.max).astype(w.dtype)
    new_bias = None
    if bias is not None:
        new_bias = np.clip(np.round(shrink * bias), -2**31, 2**31 - 1).astype(np.int32)
    return n.astype(np.int32), new_w, new_bias


def shift_constants(n):
    right = np.maximum(-n, 0)
    left = np.maximum(n, 0)
    half = np.where(right > 0, np.left_shift(1, np.maximum(right - 1, 0)), 0).astype(np.int32)
    divisor = np.left_shift(1, right).astype(np.int32)
    factor = np.left_shift(1, left).astype(np.int32)
    return half, divisor, factor


def scalar_if_uniform(array):
    flat = np.asarray(array).reshape(-1)
    if flat.size and np.all(flat == flat[0]):
        return np.asarray(flat[0])
    return np.asarray(array)


def requantized_conv_nodes(graph, initializers, names, node):
    x, x_scale, x_zero_point, w, w_scale, w_zero_point, y_scale, y_zero_point = node.input[:8]
    bias = node.input[8] if len(node.input) > 8 and node.input[8] else None
    w_zero = constant_array(initializers, w_zero_point)
    y_zero = constant_array(initializers, y_zero_point)
    n, new_w, new_bias = power_of_two_requantize(
        constant_array(initializers, x_scale),
        constant_array(initializers, w_scale),
        constant_array(initializers, y_scale),
        constant_array(initializers, w),
        w_zero,
        None if bias is None else constant_array(initializers, bias),
    )
    n = np.maximum(n, -2 * MAX_ALU_SHIFT)
    if (n > MAX_ALU_SHIFT + 1).any():
        raise ValueError(f"{node.name} needs a left shift bigger than {MAX_ALU_SHIFT + 1}")
    half, divisor, factor = shift_constants(n)
    channel_shape = (1, -1, 1, 1) if n.ndim == 1 else ()
    base = node.name or node.output[0]
    nodes = []

    def add_node(op_type, suffix, inputs, **attributes):
        output = names.new(f"{base}_{suffix}")
        nodes.append(helper.make_node(op_type, inputs, [output], name=names.new(f"{output}_node"), **attributes))
        return output

    def constant(suffix, value):
        return add_initializer(graph, names, f"{base}_{suffix}", value)

    conv_inputs = [x, constant("w", new_w), x_zero_point, constant("w_zero_point", scalar_if_uniform(w_zero))]
    current = add_node("ConvInteger", "accumulator", conv_inputs)
    nodes[-1].attribute.extend(node.attribute)
    if new_bias is not None:
        current = add_node("Add", "with_bias", [current, constant("bias", new_bias.reshape(1, -1, 1, 1))])
    if half.any():
        current = add_node("Add", "rounded", [current, constant("half", half.reshape(channel_shape))])
    if (divisor > 1).any():
        divisor_name = constant("divisor", divisor.reshape(channel_shape))
        remainder = add_node("Mod", "remainder", [current, divisor_name], fmod=0)
        exact = add_node("Sub", "without_remainder", [current, remainder])
        current = add_node("Div", "right_shifted", [exact, divisor_name])
    if (factor > 1).any():
        current = add_node("Mul", "left_shifted", [current, constant("factor", factor.reshape(channel_shape))])
    if (y_zero != 0).any():
        current = add_node("Add", "with_zero_point", [current, constant("y_zero_point", y_zero.astype(np.int32))])
    y_info = np.iinfo(y_zero.dtype)
    low = constant("min", np.array(y_info.min, np.int32))
    high = constant("max", np.array(y_info.max, np.int32))
    current = add_node("Clip", "clipped", [current, low, high])
    nodes.append(
        helper.make_node(
            "Cast",
            [current],
            [node.output[0]],
            name=names.new(f"{base}_cast"),
            to=helper.np_dtype_to_tensor_dtype(y_zero.dtype),
        )
    )
    return nodes


def requantize_qlinearconv(model, node_names=None):
    if default_opset(model) < MIN_OPSET:
        raise ValueError(f"opset {MIN_OPSET} or newer is needed")
    result = copy_model(model)
    graph = result.graph
    initializers = initializer_map(graph)
    names = NameGenerator(result)
    wanted = None if node_names is None else set(node_names)
    new_nodes = []
    replaced = []
    for node in graph.node:
        selected = wanted is None or node.name in wanted or node.output[0] in wanted
        if node.op_type == "QLinearConv" and node.domain in ("", "ai.onnx") and selected:
            new_nodes.extend(requantized_conv_nodes(graph, initializers, names, node))
            replaced.append(node.name or node.output[0])
        else:
            new_nodes.append(node)
    if wanted is not None and len(replaced) < len(wanted):
        raise ValueError(f"QLinearConv nodes not found among {sorted(wanted)}")
    rebuild_nodes(graph, new_nodes)
    remove_unused_initializers(graph)
    return result, replaced
