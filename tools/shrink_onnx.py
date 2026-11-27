"""Store ONNX weights as float16 (half the file size). A Cast node turns each
weight back into float32 when the model loads, so the maths stays float32.
Usage: python shrink_onnx.py in.onnx out.onnx"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

m = onnx.load(sys.argv[1])
g = m.graph
new_inits, casts = [], []
for t in g.initializer:
    if t.data_type == TensorProto.FLOAT and np.prod(t.dims) >= 1024:
        a = numpy_helper.to_array(t).astype(np.float16)
        h = numpy_helper.from_array(a, t.name + "__f16")
        new_inits.append(h)
        casts.append(helper.make_node("Cast", [h.name], [t.name], to=TensorProto.FLOAT))
    else:
        new_inits.append(t)
del g.initializer[:]
g.initializer.extend(new_inits)
nodes = list(g.node)
del g.node[:]
g.node.extend(casts + nodes)
onnx.save(m, sys.argv[2])
print("wrote", sys.argv[2])
