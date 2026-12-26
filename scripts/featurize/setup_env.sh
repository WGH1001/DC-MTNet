#!/usr/bin/env bash
# Featurize Linux Cloud Environment Setup & Strict Verification (CUDA, pycocotools, fvcore)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

echo "============================================================"
echo "[DC-MTNet] Setting up Featurize Linux GPU environment"
echo "Repo root: ${REPO_ROOT}"
echo "============================================================"

python3 -m pip install --upgrade pip wheel setuptools
python3 -m pip install -r "${REPO_ROOT}/requirements.txt"

echo "[DC-MTNet] Verifying CUDA, PyTorch, official pycocotools, and fvcore..."
python3 - <<'PY'
import sys
import torch
from metrics.det_metrics import DetectionMeter
from models.mtl_net import DCMTNet
from utils.profiler import profile_model_efficiency

print(f"Python      : {sys.version.split()[0]}")
print(f"PyTorch     : {torch.__version__}")
print(f"CUDA avail  : {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "ERROR: CUDA GPU is not available on this cloud instance!"
print(f"GPU device  : {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

# Strictly enforce official pycocotools on Linux cloud
import pycocotools
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
meter = DetectionMeter(num_classes=2)
meter.update(
    [{"boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0]]), "scores": torch.tensor([0.95]), "labels": torch.tensor([0])}],
    [torch.tensor([[10.0, 10.0, 40.0, 40.0]])],
    [torch.tensor([0])],
    [(128, 128)],
)
det_res = meter.compute()
assert det_res["backend"] == "pycocotools", f"Expected pycocotools backend, got {det_res['backend']}"
print(f"pycocotools : OK (backend={det_res['backend']}, smoke mAP50={det_res['mAP50']:.4f})")

# Strictly enforce fvcore FLOPs benchmark on Linux cloud
import fvcore
model = DCMTNet(backbone_name="mobilenet_v3_large", pretrained=False, tasks=["cls", "seg", "det"], adapter_rank=16)
prof = profile_model_efficiency(model, input_hw=(128, 128), device=torch.device("cuda"), warmup=1, iters=3)
assert prof["flops_backend"] == "fvcore" and prof["flops_g"] is not None, f"fvcore check failed: {prof}"
print(f"fvcore      : OK (smoke FLOPs={prof['flops_g']:.3f} G, FPS={prof['fps']:.1f})")

# Verify Albumentations 2.x JointMultiTaskTransform with 0 boxes, 1 box (label=0), and multi-box
import numpy as np
import albumentations as A
from data.datasets import JointMultiTaskTransform

tf = JointMultiTaskTransform(input_size=(256, 256), is_train=True, use_albumentations=True)
assert tf._albu is not None, "Expected Albumentations backend to be active!"
tf.set_seed(42)
img_dummy = np.zeros((200, 200, 3), dtype=np.uint8)
mask_dummy = np.zeros((200, 200), dtype=np.uint8)
mask_dummy[20:80, 20:80] = 1
for case_name, b_arr, l_arr in [
    ("0-box", np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)),
    ("1-box-label0", np.array([[20.0, 20.0, 80.0, 80.0]], dtype=np.float32), np.array([0], dtype=np.int64)),
    ("multi-box", np.array([[10.0, 10.0, 60.0, 60.0], [100.0, 100.0, 180.0, 180.0]], dtype=np.float32), np.array([0, 2], dtype=np.int64)),
]:
    oi, om, ob, ol = tf(img_dummy, mask_dummy, b_arr, l_arr)
    assert oi.shape == (256, 256, 3) and om.shape == (256, 256), f"{case_name} shape mismatch"
    assert ob.shape == (len(b_arr), 4) and ol.shape == (len(l_arr),), f"{case_name} box/label mismatch: {ob.shape}, {ol.shape}"
print(f"albumentations: OK (version={A.__version__}, 0-box / 1-box label=0 / multi-box verified)")
PY

echo "[DC-MTNet] Running 1-epoch synthetic CLI dry-run smoke check..."
TMP_OUT="/tmp/dc_mtnet_env_smoke"
rm -rf "${TMP_OUT}"
python3 train.py --config configs/experiments/e1_neu_seg_dc_mtnet.yaml --dry-run --output-dir "${TMP_OUT}"
rm -rf "${TMP_OUT}"

echo "[DC-MTNet] Environment setup & verification PASSED."
