import numpy as np
import onnx
from onnx import numpy_helper


class NameGenerator:
    def __init__(self, model):
        graph = model.graph
        self.used = set()
        for node in graph.node:
            self.used.add(node.name)
            self.used.update(node.input)
            self.used.update(node.output)
        for collection in (graph.input, graph.output, graph.value_info, graph.initializer):
            self.used.update(item.name for item in collection)

    def new(self, base):
        name = base
        index = 1
        while name in self.used:
            name = f"{base}_{index}"
            index += 1
        self.used.add(name)
        return name


def initializer_map(graph):
    return {tensor.name: tensor for tensor in graph.initializer}


def constant_array(initializers, name):
    if name not in initializers:
        raise ValueError(f"{name} must be an initializer")
    return numpy_helper.to_array(initializers[name])


def add_initializer(graph, names, base, array):
    name = names.new(base)
    graph.initializer.append(numpy_helper.from_array(np.asarray(array), name))
    return name


def rebuild_nodes(graph, nodes):
    copies = []
    for node in nodes:
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        copies.append(copy)
    del graph.node[:]
    graph.node.extend(copies)


def remove_unused_initializers(graph):
    used = {name for node in graph.node for name in node.input}
    used.update(output.name for output in graph.output)
    kept = []
    for tensor in graph.initializer:
        if tensor.name in used:
            copy = onnx.TensorProto()
            copy.CopyFrom(tensor)
            kept.append(copy)
    del graph.initializer[:]
    graph.initializer.extend(kept)


def default_opset(model):
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            return opset.version
    raise ValueError("the model has no default opset")


def copy_model(model):
    result = onnx.ModelProto()
    result.CopyFrom(model)
    return result
