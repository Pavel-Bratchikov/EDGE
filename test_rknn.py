import numpy as np
from rknnlite.api import RKNNLite

model_path = "t1-256x10.rknn"

rknn = RKNNLite(verbose=True)

print("Loading RKNN model...")
ret = rknn.load_rknn(model_path)
print("load_rknn:", ret)

if ret != 0:
    raise RuntimeError("Failed to load RKNN model")

print("Initializing NPU runtime...")
ret = rknn.init_runtime()
print("init_runtime:", ret)

if ret != 0:
    raise RuntimeError("Failed to initialize NPU runtime")

print("Running inference...")
inputs = np.zeros((1, 112, 8, 8), dtype=np.float32)
outputs = rknn.inference(inputs=[inputs])

print("Inference successful!")
for i, out in enumerate(outputs):
    print(f"Output {i}: shape={out.shape}, dtype={out.dtype}")

rknn.release()
