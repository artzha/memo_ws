"""Is TensorRT's NVFP4 linear on Thor correct? One quantized linear cut from the Edge-LLM ONNX, built with TensorRT,
against the same math in numpy (FP4 activations x FP4 weights, dequantized) and against FP16 x FP16.

    python3 fp4_layer_test.py <onnx_nvfp4/llm/model.onnx> <work dir>
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
src, work = Path(sys.argv[1]), Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)

model = onnx.load(src, load_external_data=False)
nodes = {o: n for n in model.graph.node for o in n.output}
by_input = {}
for n in model.graph.node:
    for i in n.input:
        by_input.setdefault(i, []).append(n)
quant = next(n for n in model.graph.node if n.op_type == "TRT_FP4DynamicQuantize")
x_name = quant.input[0]


def downstream_matmul(name):  # follow the activation through its two DequantizeLinear to the MatMul
    frontier = [name]
    while frontier:
        t = frontier.pop()
        for n in by_input.get(t, []):
            if n.op_type == "MatMul":
                return n
            frontier += list(n.output)


mm = downstream_matmul(quant.output[0])
print("layer:", quant.input[1].replace(".input_scale", ""), "| x:", x_name, "| matmul:", mm.name)
onnx.utils.extract_model(str(src), str(work / "layer.onnx"), [x_name], [mm.output[0]])
layer = onnx.load(work / "layer.onnx")
init = {i.name: numpy_helper.to_array(i) for i in layer.graph.initializer}
for n in layer.graph.node:
    print(f"  {n.op_type:24s} {list(n.input)} -> {list(n.output)}")
for k, v in init.items():
    print(f"  init {k}: {v.dtype} {v.shape}")
np.savez(work / "init.npz", **{k.replace("/", "_"): v for k, v in init.items()})
