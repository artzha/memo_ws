"""Build the cut NVFP4 linear (layer.onnx) with TensorRT and compare it to numpy references.

    python3 fp4_layer_run.py <work dir from fp4_layer_test.py>
"""
import sys
from pathlib import Path

import ml_dtypes  # noqa: F401  (float8/float4 numpy dtypes from onnx)
import numpy as np
import onnx
import tensorrt as trt
import torch
from onnx import numpy_helper

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
work = Path(sys.argv[1])
model = onnx.load(work / "layer.onnx")
init = {i.name: i for i in model.graph.initializer}
w_init = next(i for n, i in init.items() if n.endswith(".weight"))
ws = numpy_helper.to_array(next(i for n, i in init.items() if n.endswith(".weight_scale"))).astype(np.float32)
ws2 = float(numpy_helper.to_array(next(i for n, i in init.items() if n.endswith(".weight_scale_2"))))
g = float(numpy_helper.to_array(next(i for n, i in init.items() if n.endswith(".input_scale"))))
n_out, k = w_init.dims

# Weights: ONNX FLOAT4E2M1 packs element 2i in the low nibble.
raw = np.frombuffer(w_init.raw_data, np.uint8).reshape(n_out, k // 2)
codes = np.stack([raw & 15, raw >> 4], -1).reshape(n_out, k)
wv = E2M1[codes & 7] * np.where(codes & 8, -1, 1)
w_deq = (wv.reshape(n_out, k // 16, 16) * ws[..., None] * ws2).reshape(n_out, k)


def quant_act(x):  # Edge-LLM / ModelOpt NVFP4 activation recipe with the static global scale g
    xb = x.reshape(x.shape[0], k // 16, 16)
    s = np.minimum(np.abs(xb).max(-1) / 6.0 / g, 448.0)
    s = torch.tensor(s).to(torch.float8_e4m3fn).float().numpy()
    d = np.where(s == 0, 1.0, s * g)[..., None]
    q = np.clip(xb / d, -6, 6)
    idx = np.searchsorted(np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0]), np.abs(q), side="left")
    return (E2M1[idx] * np.sign(q) * d).reshape(x.shape)


rng = np.random.default_rng(0)
m = 64
x = (rng.standard_normal((m, k)) * (g * 2688 / 4)).astype(np.float16)  # amax ~ the calibrated range

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
parser = trt.OnnxParser(network, logger)
assert parser.parse((work / "layer.onnx").read_bytes()), [parser.get_error(i) for i in range(parser.num_errors)]
inp = network.get_input(0)
print("input", inp.name, inp.dtype, inp.shape)
profile = builder.create_optimization_profile()
shape = (1, m, k) if len(inp.shape) == 3 else (m, k)
profile.set_shape(inp.name, shape, shape, shape)
config = builder.create_builder_config()
config.add_optimization_profile(profile)
engine = trt.Runtime(logger).deserialize_cuda_engine(builder.build_serialized_network(network, config))
ctx = engine.create_execution_context()
ctx.set_input_shape(inp.name, shape)
out_name = network.get_output(0).name
xt = torch.tensor(x.reshape(shape), device="cuda")
yt = torch.empty(tuple(ctx.get_tensor_shape(out_name)), dtype=torch.float16 if network.get_output(0).dtype == trt.float16
                 else torch.float32, device="cuda")
ctx.set_tensor_address(inp.name, xt.data_ptr())
ctx.set_tensor_address(out_name, yt.data_ptr())
ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
y = yt.float().cpu().numpy().reshape(m, n_out)

x32 = x.astype(np.float32)
ref_fp4 = quant_act(x32) @ w_deq.T            # what NVFP4 should compute
ref_w4a16 = x32 @ w_deq.T                     # FP4 weights, unquantized activations
cos = lambda a, b: float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))  # noqa: E731
print(f"TRT vs NVFP4 reference:   cosine {cos(y, ref_fp4):.4f}")
print(f"TRT vs W4A16 reference:   cosine {cos(y, ref_w4a16):.4f}")
print(f"NVFP4 ref vs W4A16 ref:   cosine {cos(ref_fp4, ref_w4a16):.4f}")
print(f"|TRT| / |ref|:            {np.linalg.norm(y) / np.linalg.norm(ref_fp4):.3f}")
