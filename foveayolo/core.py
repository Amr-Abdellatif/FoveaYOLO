"""Fixed-Budget Single-Backbone Native-HD Foveated Zoom (Big Swing A) core engine.

Implements:
1. Fast Global Pass (640x640) returning detections + tiny-object density activity map.
2. Zero-param Self-Guided Fovea Router (top-K fixed-budget non-overlapping native-HD crops
   selected directly from Pass-1 low-confidence small-box detections — NO second backbone).
3. Oracle Fovea Router (upper bound selecting the K crops covering maximum tiny ground truths).
4. Uniform Grid Slicing (SAHI baseline for matched latency/accuracy comparison).
5. Packed Single-Batch Crop Inference + Boundary-Safe Cross-View NMS Fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes
try:
    from ultralytics.utils.ops import non_max_suppression
except ImportError:
    from ultralytics.utils.nms import non_max_suppression


@dataclass(frozen=True)
class FoveaPolicy:
    name: str
    mode: str                 # "global", "dense_hd", "sahi", "fovea_self", "fovea_oracle"
    global_imgsz: int = 640
    crop_imgsz: int = 640     # input size of each fovea crop fed to detector
    num_crops: int = 0        # fixed budget K
    crop_frac: float = 0.45   # native crop window size as fraction of max(H, W) or (H, W)
    grid_rows: int = 2        # only for SAHI uniform grid
    grid_cols: int = 2
    grid_overlap: float = 0.2
    border_margin_px: float = 4.0  # drop truncated boxes touching internal crop borders
    small_thresh_px: float = 48.0  # boxes smaller than this drive self-guided density
    merge_iou: float = 0.55        # cross-view NMS IoU threshold
    max_det: int = 300


def preprocess_letterbox_batch(
    images_bgr: List[np.ndarray], imgsz: int, device: torch.device, half: bool = True
) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    """Letterbox a list of BGR images to square (imgsz, imgsz) and stack into a single GPU batch."""
    lb = LetterBox((imgsz, imgsz), auto=False, stride=32)
    tensors = []
    orig_shapes = []
    for im in images_bgr:
        orig_shapes.append(im.shape[:2])
        resized = lb(image=im)
        rgb = resized[:, :, ::-1].transpose(2, 0, 1)  # HWC BGR -> CHW RGB
        tensors.append(np.ascontiguousarray(rgb))
    batch_np = np.stack(tensors, axis=0)
    batch_t = torch.from_numpy(batch_np).to(device, non_blocking=True)
    batch_t = batch_t.half() if half else batch_t.float()
    batch_t /= 255.0
    return batch_t, orig_shapes


@torch.no_grad()
def run_detector_batch(
    nn_model: torch.nn.Module,
    images_bgr: List[np.ndarray],
    imgsz: int,
    device: torch.device,
    half: bool = True,
    conf_thres: float = 0.001,
    iou_thres: float = 0.70,
    max_det: int = 300,
) -> List[torch.Tensor]:
    """Run raw PyTorch Ultralytics nn_model directly on a batch of BGR crops (minimal Python overhead)."""
    batch_t, orig_shapes = preprocess_letterbox_batch(images_bgr, imgsz, device, half=half)
    preds = nn_model(batch_t)
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    dets = non_max_suppression(
        preds,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        agnostic=False,
        max_det=max_det,
    )
    results = []
    for det, orig_hw in zip(dets, orig_shapes):
        if len(det):
            det = det.clone()
            det[:, :4] = scale_boxes((imgsz, imgsz), det[:, :4], orig_hw)
        results.append(det)
    return results


def select_topk_windows_from_grid(
    score_grid: np.ndarray,
    img_w: int,
    img_h: int,
    win_w: int,
    win_h: int,
    k: int,
    suppress_iou: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """Select K fixed-size native-HD windows (x1, y1, x2, y2) maximizing integral score with spatial suppression."""
    if k <= 0:
        return []
    gh, gw = score_grid.shape
    cell_w = img_w / gw
    cell_h = img_h / gh

    kw = max(1, min(gw, int(round(win_w / cell_w))))
    kh = max(1, min(gh, int(round(win_h / cell_h))))

    # 2D integral image for O(1) window sum across all candidate top-left cells
    integ = cv2.integral(score_grid.astype(np.float32))  # (gh+1, gw+1)
    y_max = gh - kh + 1
    x_max = gw - kw + 1
    win_scores = (
        integ[kh : kh + y_max, kw : kw + x_max]
        - integ[0:y_max, kw : kw + x_max]
        - integ[kh : kh + y_max, 0:x_max]
        + integ[0:y_max, 0:x_max]
    )

    selected: List[Tuple[int, int, int, int]] = []
    # Flatten and sort candidate cells by score descending
    flat_order = np.argsort(-win_scores.ravel())
    for flat_idx in flat_order:
        if len(selected) >= k:
            break
        gy, gx = divmod(int(flat_idx), x_max)
        x1 = int(round(gx * cell_w))
        y1 = int(round(gy * cell_h))
        x2 = min(img_w, x1 + win_w)
        y2 = min(img_h, y1 + win_h)
        x1 = max(0, x2 - win_w)
        y1 = max(0, y2 - win_h)

        # Suppress heavily overlapping windows so K crops cover distinct dense pockets
        too_close = False
        for sx1, sy1, sx2, sy2 in selected:
            ix1, iy1 = max(x1, sx1), max(y1, sy1)
            ix2, iy2 = min(x2, sx2), min(y2, sy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = (x2 - x1) * (y2 - y1) + (sx2 - sx1) * (sy2 - sy1) - inter
            if union > 0 and (inter / union) > suppress_iou:
                too_close = True
                break
        if not too_close:
            selected.append((x1, y1, x2, y2))

    # Guarantee exact fixed budget K (pad with center fallback if needed)
    while len(selected) < k:
        cx1 = max(0, (img_w - win_w) // 2)
        cy1 = max(0, (img_h - win_h) // 2)
        selected.append((cx1, cy1, min(img_w, cx1 + win_w), min(img_h, cy1 + win_h)))
    return selected


def build_self_guided_density(
    global_det: torch.Tensor,
    img_w: int,
    img_h: int,
    small_thresh_px: float = 48.0,
    grid_size: int = 32,
) -> np.ndarray:
    """Zero-parameter tiny-object density map directly from Pass-1 small/low-conf activations."""
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    if len(global_det) == 0:
        return grid
    boxes = global_det[:, :4].detach().cpu().numpy()
    confs = global_det[:, 4].detach().cpu().numpy()

    bw = np.maximum(1.0, boxes[:, 2] - boxes[:, 0])
    bh = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
    equiv = np.sqrt(bw * bh)

    # Emphasize small & uncertain detections (where native-HD zoom yields the biggest rescue!)
    # Small weight decays smoothly above small_thresh_px
    small_w = np.exp(-np.maximum(0.0, equiv - 12.0) / max(small_thresh_px, 1.0))
    # Uncertainty boost: moderate-to-low conf (0.02..0.60) signals small hard targets
    conf_w = np.where(confs >= 0.015, np.power(confs, 0.5), 0.0)
    weights = small_w * conf_w

    cx = np.clip(((boxes[:, 0] + boxes[:, 2]) * 0.5 / img_w * grid_size).astype(np.int32), 0, grid_size - 1)
    cy = np.clip(((boxes[:, 1] + boxes[:, 3]) * 0.5 / img_h * grid_size).astype(np.int32), 0, grid_size - 1)
    np.add.at(grid, (cy, cx), weights)
    return grid


def build_oracle_density(
    gt_xyxy: np.ndarray,
    img_w: int,
    img_h: int,
    small_thresh_px: float = 32.0,
    grid_size: int = 32,
) -> np.ndarray:
    """Oracle density map weighting ground-truth tiny objects (measures router upper bound)."""
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    if len(gt_xyxy) == 0:
        return grid
    bw = np.maximum(1.0, gt_xyxy[:, 2] - gt_xyxy[:, 0])
    bh = np.maximum(1.0, gt_xyxy[:, 3] - gt_xyxy[:, 1])
    equiv = np.sqrt(bw * bh)
    # Weight tiny objects heavily (<=20px = 2.0, <=32px = 1.0, larger = 0.15)
    weights = np.where(equiv < 20.0, 2.0, np.where(equiv < small_thresh_px, 1.0, 0.15)).astype(np.float32)
    cx = np.clip(((gt_xyxy[:, 0] + gt_xyxy[:, 2]) * 0.5 / img_w * grid_size).astype(np.int32), 0, grid_size - 1)
    cy = np.clip(((gt_xyxy[:, 1] + gt_xyxy[:, 3]) * 0.5 / img_h * grid_size).astype(np.int32), 0, grid_size - 1)
    np.add.at(grid, (cy, cx), weights)
    return grid


def build_sahi_grid_windows(
    img_w: int, img_h: int, rows: int = 2, cols: int = 2, overlap: float = 0.2
) -> List[Tuple[int, int, int, int]]:
    """Uniform overlapping SAHI tile grid covering the full native-HD image."""
    win_w = int(round(img_w / (cols - overlap * (cols - 1))))
    win_h = int(round(img_h / (rows - overlap * (rows - 1))))
    step_x = int(round((img_w - win_w) / max(cols - 1, 1))) if cols > 1 else 0
    step_y = int(round((img_h - win_h) / max(rows - 1, 1))) if rows > 1 else 0
    windows = []
    for r in range(rows):
        for c in range(cols):
            x1 = min(c * step_x, max(0, img_w - win_w))
            y1 = min(r * step_y, max(0, img_h - win_h))
            windows.append((x1, y1, min(img_w, x1 + win_w), min(img_h, y1 + win_h)))
    return windows


def merge_cross_view_detections(
    global_det: torch.Tensor,
    crop_dets: List[torch.Tensor],
    windows: List[Tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    border_margin_px: float = 4.0,
    merge_iou: float = 0.55,
    max_det: int = 300,
) -> torch.Tensor:
    """Boundary-safe cross-view fusion:
    - Shifts crop detections into full-image coordinates.
    - Drops crop detections truncated by an INTERNAL crop edge (which Global Pass sees completely).
    - Runs class-aware batched NMS across Global + Zoomed interior detections.
    """
    all_parts = []
    if len(global_det):
        all_parts.append(global_det)

    for det, (x1, y1, x2, y2) in zip(crop_dets, windows):
        if len(det) == 0:
            continue
        cw = float(x2 - x1)
        ch = float(y2 - y1)
        # Filter boxes touching an INTERNAL crop edge (keep boxes touching true image borders!)
        keep = torch.ones(len(det), dtype=torch.bool, device=det.device)
        if x1 > 0:
            keep &= det[:, 0] > border_margin_px
        if y1 > 0:
            keep &= det[:, 1] > border_margin_px
        if x2 < img_w:
            keep &= det[:, 2] < (cw - border_margin_px)
        if y2 < img_h:
            keep &= det[:, 3] < (ch - border_margin_px)
        # Also filter oversized boxes in a crop (large objects are better seen globally)
        box_w = det[:, 2] - det[:, 0]
        box_h = det[:, 3] - det[:, 1]
        keep &= (box_w < 0.75 * cw) & (box_h < 0.75 * ch)

        det_kept = det[keep]
        if len(det_kept) == 0:
            continue
        shifted = det_kept.clone()
        shifted[:, 0] += x1
        shifted[:, 2] += x1
        shifted[:, 1] += y1
        shifted[:, 3] += y1
        shifted[:, [0, 2]] = shifted[:, [0, 2]].clamp(0, img_w)
        shifted[:, [1, 3]] = shifted[:, [1, 3]].clamp(0, img_h)
        all_parts.append(shifted)

    if not all_parts:
        return torch.zeros((0, 6), device=global_det.device)
    merged = torch.cat(all_parts, dim=0)
    if len(merged) == 0:
        return merged

    # Class-aware batched NMS
    max_wh = 7680.0
    offsets = merged[:, 5] * max_wh
    keep_idx = torchvision.ops.nms(merged[:, :4] + offsets[:, None], merged[:, 4], merge_iou)
    keep_idx = keep_idx[:max_det]
    return merged[keep_idx]


@torch.no_grad()
def infer_single_image_fovea(
    nn_model: torch.nn.Module,
    img_bgr: np.ndarray,
    policy: FoveaPolicy,
    device: torch.device,
    half: bool = True,
    gt_xyxy: Optional[np.ndarray] = None,
    conf_thres: float = 0.001,
    iou_thres: float = 0.70,
) -> Tuple[torch.Tensor, List[Tuple[int, int, int, int]]]:
    """Execute a complete policy on one native-HD BGR image and return [N, 6] xyxy, conf, cls + chosen crops."""
    img_h, img_w = img_bgr.shape[:2]

    if policy.mode == "global":
        det = run_detector_batch(
            nn_model, [img_bgr], policy.global_imgsz, device, half=half,
            conf_thres=conf_thres, iou_thres=iou_thres, max_det=policy.max_det,
        )[0]
        return det, []

    if policy.mode == "dense_hd":
        det = run_detector_batch(
            nn_model, [img_bgr], policy.global_imgsz, device, half=half,
            conf_thres=conf_thres, iou_thres=iou_thres, max_det=policy.max_det,
        )[0]
        return det, []

    # Pass 1: Global 640 scan
    global_det = run_detector_batch(
        nn_model, [img_bgr], policy.global_imgsz, device, half=half,
        conf_thres=conf_thres, iou_thres=iou_thres, max_det=policy.max_det,
    )[0]

    # Select native-HD crop windows
    if policy.mode == "sahi":
        windows = build_sahi_grid_windows(img_w, img_h, policy.grid_rows, policy.grid_cols, policy.grid_overlap)
    else:
        win_w = max(128, int(round(img_w * policy.crop_frac)))
        win_h = max(128, int(round(img_h * policy.crop_frac)))
        if policy.mode == "fovea_self":
            density = build_self_guided_density(global_det, img_w, img_h, small_thresh_px=policy.small_thresh_px)
        elif policy.mode == "fovea_oracle":
            assert gt_xyxy is not None, "fovea_oracle requires gt_xyxy"
            density = build_oracle_density(gt_xyxy, img_w, img_h)
        else:
            raise ValueError(f"Unknown policy mode: {policy.mode}")
        windows = select_topk_windows_from_grid(density, img_w, img_h, win_w, win_h, k=policy.num_crops)

    # Pass 2: Packed single-batch native-HD crop inference!
    crops = [img_bgr[y1:y2, x1:x2] for (x1, y1, x2, y2) in windows]
    crop_dets = run_detector_batch(
        nn_model, crops, policy.crop_imgsz, device, half=half,
        conf_thres=conf_thres, iou_thres=iou_thres, max_det=policy.max_det,
    )

    fused = merge_cross_view_detections(
        global_det=global_det,
        crop_dets=crop_dets,
        windows=windows,
        img_w=img_w,
        img_h=img_h,
        border_margin_px=policy.border_margin_px,
        merge_iou=policy.merge_iou,
        max_det=policy.max_det,
    )
    return fused, windows
