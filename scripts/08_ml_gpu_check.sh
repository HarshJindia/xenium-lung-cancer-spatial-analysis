#!/bin/bash -l
set -e

module load pytorch/2.8.0

nvidia-smi

python - <<'PY'
import torch
import importlib.util
import sys

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available(), "GPU not available"

print("GPU:", torch.cuda.get_device_name(0))

for p in [
    "torchvision", "xgboost", "sklearn",
    "scanpy", "anndata", "tifffile",
    "numpy", "pandas", "mlflow"
]:
    print(p, ":", "Installed" if importlib.util.find_spec(p)
          else "Not installed")

x = torch.randn(1024, 1024, device="cuda")
y = x @ x.T

print("GPU computation successful:", y.shape)
print("===== COMPLETED =====")
PY
