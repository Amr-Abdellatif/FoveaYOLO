"""Minimal CLI inference demo for FoveaYOLO on native-HD aerial imagery.

Runs Pass 1 (640x640 global scan) -> zero-parameter self-guided integral router ->
Pass 2 (static packed batch of K native-HD crops) -> boundary-safe cross-view NMS,
and saves an annotated image highlighting newly rescued small targets in red.

Example:
    python scripts/demo_infer.py --weights path/to/best.pt --source sample.jpg --out out.jpg --k 2 --crop-imgsz 640
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foveayolo.core import FoveaPolicy, infer_single_image_fovea  # noqa: E402


def box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Trained YOLO/FoveaYOLO .pt checkpoint")
    parser.add_argument("--source", type=Path, required=True, help="Input HD image path")
    parser.add_argument("--out", type=Path, default=Path("fovea_output.jpg"), help="Annotated output image path")
    parser.add_argument("--k", type=int, default=2, choices=[1, 2], help="Fixed foveated crop budget K")
    parser.add_argument("--crop-imgsz", type=int, default=640, help="Crop resolution (480, 512, or 640)")
    parser.add_argument("--conf", type=float, default=0.25, help="Display confidence threshold")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    half = device.type == "cuda"
    yolo = YOLO(str(args.weights))
    nn_model = yolo.model.fuse().to(device).eval()
    if half:
        nn_model.half()

    img_bgr = cv2.imread(str(args.source))
    assert img_bgr is not None, f"Could not read image: {args.source}"

    global_pol = FoveaPolicy(name="global_640", mode="global", global_imgsz=640)
    fovea_pol = FoveaPolicy(
        name=f"fovea_self_k{args.k}_{args.crop_imgsz}",
        mode="fovea_self",
        global_imgsz=640,
        crop_imgsz=args.crop_imgsz,
        num_crops=args.k,
        crop_frac=0.50 if args.k == 1 else 0.45,
    )

    det_global, _ = infer_single_image_fovea(nn_model, img_bgr, global_pol, device, half=half, conf_thres=args.conf)
    det_fused, windows = infer_single_image_fovea(nn_model, img_bgr, fovea_pol, device, half=half, conf_thres=args.conf)

    g_np = det_global.cpu().numpy() if len(det_global) else np.zeros((0, 6), dtype=np.float32)
    f_np = det_fused.cpu().numpy() if len(det_fused) else np.zeros((0, 6), dtype=np.float32)
    iou = box_iou_np(f_np[:, :4], g_np[:, :4]) if len(f_np) and len(g_np) else np.zeros((len(f_np), 0))

    canvas = img_bgr.copy()
    for idx, (x1, y1, x2, y2) in enumerate(windows, 1):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 215, 255), 2)
        cv2.putText(canvas, f"W{idx}", (x1 + 6, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)

    rescued = 0
    for i, row in enumerate(f_np):
        x1, y1, x2, y2 = [int(round(v)) for v in row[:4]]
        is_new = (iou.shape[1] == 0) or (iou[i].max() < 0.45)
        color = (30, 40, 235) if is_new else (225, 130, 30)  # Red = newly rescued, Blue = Pass-1 global
        rescued += int(is_new)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if is_new else 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), canvas)
    print(f"Pass-1 Global: {len(g_np)} | FoveaYOLO Fused: {len(f_np)} (+{rescued} rescued tiny targets) | Windows: {windows}")
    print(f"Saved annotated visualization -> {args.out}")


if __name__ == "__main__":
    main()
