"""GPU-Resident Pure-Inference Latency & Accuracy Pareto Evaluator for FoveaYOLO.

Eliminates CPU OpenCV resize overhead AND strictly separates:
  1. PURE INFERENCE LATENCY (GPU-resident HD frame -> GPU letterbox -> Pass 1 -> Fovea Router
     -> GPU slice + F.interpolate packed batch -> Pass 2 -> Cross-View NMS, with cuda.synchronize).
  2. EXACT ULTRALYTICS ACCURACY METRICS (mAP50, mAP75, mAP50-95, Precision, Recall, <10px R50/75,
     10-20px R50/75, Tiny Coverage) computed strictly outside the timer!
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics, box_iou
try:
    from ultralytics.utils.ops import non_max_suppression
except ImportError:
    from ultralytics.utils.nms import non_max_suppression

from foveayolo.core import (
    FoveaPolicy,
    build_oracle_density,
    build_sahi_grid_windows,
    build_self_guided_density,
    merge_cross_view_detections,
    select_topk_windows_from_grid,
)
from foveayolo.policies import SIZE_BINS, load_gt_xyxy, match_predictions


def gpu_letterbox_tensor(
    img_chw: torch.Tensor, imgsz: int, pad_val: float = 114.0 / 255.0
) -> Tuple[torch.Tensor, float, float, float]:
    """Fast GPU letterbox of [C, H, W] float/half tensor in [0, 1] -> [1, C, imgsz, imgsz] + (gain, pad_x, pad_y)."""
    _, h, w = img_chw.shape
    gain = min(imgsz / h, imgsz / w)
    new_w = int(round(w * gain))
    new_h = int(round(h * gain))
    pad_w = (imgsz - new_w) * 0.5
    pad_h = (imgsz - new_h) * 0.5

    resized = F.interpolate(img_chw.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)
    top = int(round(pad_h - 0.1))
    bottom = imgsz - new_h - top
    left = int(round(pad_w - 0.1))
    right = imgsz - new_w - left
    padded = F.pad(resized, (left, right, top, bottom), mode="constant", value=pad_val)
    return padded, gain, float(left), float(top)


@torch.no_grad()
def run_gpu_batch_letterbox(
    nn_model: torch.nn.Module,
    crops_chw: List[torch.Tensor],
    imgsz: int,
    conf_thres: float = 0.001,
    iou_thres: float = 0.70,
    max_det: int = 300,
) -> List[torch.Tensor]:
    """Pack arbitrary GPU-resident crops into ONE contiguous batch tensor via GPU F.interpolate."""
    batches = []
    metas = []
    for c_t in crops_chw:
        t_pad, gain, pad_x, pad_y = gpu_letterbox_tensor(c_t, imgsz)
        batches.append(t_pad)
        metas.append((gain, pad_x, pad_y, c_t.shape[1], c_t.shape[2]))
    inp = torch.cat(batches, dim=0)
    preds = nn_model(inp)
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    dets = non_max_suppression(preds, conf_thres=conf_thres, iou_thres=iou_thres, agnostic=False, max_det=max_det)
    out = []
    for det, (gain, pad_x, pad_y, oh, ow) in zip(dets, metas):
        if len(det):
            det = det.clone()
            det[:, [0, 2]] = ((det[:, [0, 2]] - pad_x) / gain).clamp(0.0, float(ow))
            det[:, [1, 3]] = ((det[:, [1, 3]] - pad_y) / gain).clamp(0.0, float(oh))
        out.append(det)
    return out


@torch.no_grad()
def infer_gpu_resident(
    nn_model: torch.nn.Module,
    img_gpu_chw: torch.Tensor,
    policy: FoveaPolicy,
    gt_xyxy: Optional[np.ndarray] = None,
    conf_thres: float = 0.001,
) -> Tuple[torch.Tensor, List[Tuple[int, int, int, int]]]:
    """Pure GPU-resident inference (zero CPU resize overhead)."""
    _, img_h, img_w = img_gpu_chw.shape

    if policy.mode in ("global", "dense_hd"):
        det = run_gpu_batch_letterbox(
            nn_model, [img_gpu_chw], policy.global_imgsz, conf_thres=conf_thres, max_det=policy.max_det
        )[0]
        return det, []

    # Pass 1: Global scan (keep conf>=0.015 for router signal even in deployment mode)
    p1_conf = min(conf_thres, 0.015) if policy.mode == "fovea_self" else conf_thres
    global_det = run_gpu_batch_letterbox(
        nn_model, [img_gpu_chw], policy.global_imgsz, conf_thres=p1_conf, max_det=policy.max_det
    )[0]

    # Select windows
    if policy.mode == "sahi":
        windows = build_sahi_grid_windows(img_w, img_h, policy.grid_rows, policy.grid_cols, policy.grid_overlap)
    else:
        win_w = max(128, int(round(img_w * policy.crop_frac)))
        win_h = max(128, int(round(img_h * policy.crop_frac)))
        if policy.mode == "fovea_self":
            density = build_self_guided_density(global_det, img_w, img_h, small_thresh_px=policy.small_thresh_px)
        elif policy.mode == "fovea_oracle":
            assert gt_xyxy is not None
            density = build_oracle_density(gt_xyxy, img_w, img_h)
        else:
            raise ValueError(policy.mode)
        windows = select_topk_windows_from_grid(density, img_w, img_h, win_w, win_h, k=policy.num_crops)

    if conf_thres > p1_conf and len(global_det):
        global_det = global_det[global_det[:, 4] >= conf_thres]

    # Pass 2: Zero-copy GPU tensor slice + single packed batch forward!
    crops_gpu = [img_gpu_chw[:, y1:y2, x1:x2] for (x1, y1, x2, y2) in windows]
    crop_dets = run_gpu_batch_letterbox(
        nn_model, crops_gpu, policy.crop_imgsz, conf_thres=conf_thres, max_det=policy.max_det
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


def benchmark_model_pareto(
    model_label: str,
    checkpoint: Path,
    val_records_cpu: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    policies: List[FoveaPolicy],
    device: torch.device,
    half: bool = True,
) -> List[dict]:
    yolo = YOLO(str(checkpoint))
    nn_model = yolo.model.fuse().to(device).eval()
    if half:
        nn_model.half()
    params = int(sum(p.numel() for p in nn_model.parameters()))
    iouv = torch.linspace(0.5, 0.95, 10, device=device)

    # Pre-upload RGB CHW tensors in batches or on-the-fly? 548 HD uint8 images = ~3.5 GB — upload on-the-fly BEFORE timer!
    rows = []
    for policy in policies:
        # 1. Measure REAL deployment end-to-end GPU latency (conf=0.25, 100 val images after 20 warmup)
        deploy_imgs = val_records_cpu[: min(100, len(val_records_cpu))]
        for im, gt_b, _ in val_records_cpu[:20]:
            t_im = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device)
            t_im = (t_im.half() if half else t_im.float()) / 255.0
            _ = infer_gpu_resident(nn_model, t_im, policy, gt_xyxy=gt_b, conf_thres=0.25)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pure_infer_sec = 0.0
        for im, gt_b_np, _ in deploy_imgs:
            t_im = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device)
            t_im = (t_im.half() if half else t_im.float()) / 255.0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = infer_gpu_resident(nn_model, t_im, policy, gt_xyxy=gt_b_np, conf_thres=0.25)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            pure_infer_sec += time.perf_counter() - t0
        ms = 1000.0 * pure_infer_sec / len(deploy_imgs)
        fps = len(deploy_imgs) / max(pure_infer_sec, 1e-6)

        # 2. Measure CANONICAL AP metrics on all 548 images (conf=0.001, iou=0.70, max_det=300)
        stats = []
        bin_tot = {k: 0 for k, _, _ in SIZE_BINS}
        bin_hit50 = {k: 0 for k, _, _ in SIZE_BINS}
        bin_hit75 = {k: 0 for k, _, _ in SIZE_BINS}
        gt_cov = 0
        tiny_tot = 0

        for im, gt_b_np, gt_c_np in val_records_cpu:
            t_im = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device)
            t_im = (t_im.half() if half else t_im.float()) / 255.0
            det, windows = infer_gpu_resident(nn_model, t_im, policy, gt_xyxy=gt_b_np, conf_thres=0.001)

            # Evaluation bookkeeping (STRICTLY OUTSIDE TIMER)
            if len(gt_b_np):
                eq = np.sqrt(
                    np.maximum(0.0, gt_b_np[:, 2] - gt_b_np[:, 0]) * np.maximum(0.0, gt_b_np[:, 3] - gt_b_np[:, 1])
                )
                tiny_mask = eq < 20.0
                tiny_tot += int(tiny_mask.sum())
                if windows and tiny_mask.any():
                    cx = 0.5 * (gt_b_np[tiny_mask, 0] + gt_b_np[tiny_mask, 2])
                    cy = 0.5 * (gt_b_np[tiny_mask, 1] + gt_b_np[tiny_mask, 3])
                    cov = np.zeros(len(cx), dtype=bool)
                    for wx1, wy1, wx2, wy2 in windows:
                        cov |= (cx >= wx1) & (cx <= wx2) & (cy >= wy1) & (cy <= wy2)
                    gt_cov += int(cov.sum())
                for bname, lo, hi in SIZE_BINS:
                    bin_tot[bname] += int(((eq >= lo) & (eq < hi)).sum())

            gt_b = torch.from_numpy(gt_b_np).to(device)
            gt_c = torch.from_numpy(gt_c_np).to(device)
            if len(det) == 0:
                if len(gt_c):
                    stats.append((torch.zeros(0, 10, dtype=torch.bool), torch.Tensor(), torch.Tensor(), gt_c.cpu()))
            elif len(gt_c) == 0:
                stats.append((torch.zeros(len(det), 10, dtype=torch.bool), det[:, 4].cpu(), det[:, 5].cpu(), torch.Tensor()))
            else:
                iou = box_iou(gt_b, det[:, :4])
                correct = match_predictions(det[:, 5], gt_c, iou, iouv)
                stats.append((correct.cpu(), det[:, 4].cpu(), det[:, 5].cpu(), gt_c.cpu()))

                iou_np = iou.cpu().numpy()
                p_cls = det[:, 5].cpu().numpy().astype(np.int64)
                m50 = np.zeros(len(gt_b_np), dtype=bool)
                m75 = np.zeros(len(gt_b_np), dtype=bool)
                for pi in range(len(det)):
                    sc50 = (gt_c_np == p_cls[pi]) & (~m50)
                    if sc50.any():
                        cand = np.where(sc50, iou_np[:, pi], -1.0)
                        g = int(np.argmax(cand))
                        if cand[g] >= 0.50:
                            m50[g] = True
                    sc75 = (gt_c_np == p_cls[pi]) & (~m75)
                    if sc75.any():
                        cand = np.where(sc75, iou_np[:, pi], -1.0)
                        g = int(np.argmax(cand))
                        if cand[g] >= 0.75:
                            m75[g] = True
                for bname, lo, hi in SIZE_BINS:
                    in_b = (eq >= lo) & (eq < hi)
                    bin_hit50[bname] += int((in_b & m50).sum())
                    bin_hit75[bname] += int((in_b & m75).sum())

        tp, conf, pred_cls, target_cls = [torch.cat(x, 0).numpy() for x in zip(*stats)]
        metrics = DetMetrics(names=yolo.names)
        metrics.process(tp, conf, pred_cls, target_cls)

        row = {
            "model": model_label,
            "params": params,
            "policy": policy.name,
            "crops": policy.num_crops if policy.mode != "sahi" else policy.grid_rows * policy.grid_cols,
            "mAP50": round(float(metrics.box.map50) * 100.0, 2),
            "mAP75": round(float(metrics.box.map75) * 100.0, 2),
            "mAP50_95": round(float(metrics.box.map) * 100.0, 2),
            "precision": round(float(metrics.box.mp) * 100.0, 2),
            "recall": round(float(metrics.box.mr) * 100.0, 2),
            "r50_lt10": round(100.0 * bin_hit50["<10px"] / max(bin_tot["<10px"], 1), 2),
            "r75_lt10": round(100.0 * bin_hit75["<10px"] / max(bin_tot["<10px"], 1), 2),
            "r50_10_20": round(100.0 * bin_hit50["10-20px"] / max(bin_tot["10-20px"], 1), 2),
            "tiny_cov_pct": round(100.0 * gt_cov / max(tiny_tot, 1), 1),
            "gpu_ms": round(ms, 2),
            "gpu_fps": round(fps, 1),
        }
        rows.append(row)
        print(
            f"[{model_label:18s} | {policy.name:19s}] mAP50={row['mAP50']:5.2f}% | mAP75={row['mAP75']:5.2f}% "
            f"| mAP50-95={row['mAP50_95']:5.2f}% | <10px R50={row['r50_lt10']:5.2f}% "
            f"| cov={row['tiny_cov_pct']:4.1f}% | {row['gpu_ms']:5.2f} ms ({row['gpu_fps']:5.1f} FPS)",
            flush=True,
        )
    return rows
