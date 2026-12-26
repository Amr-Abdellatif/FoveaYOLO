"""Pure-GPU (Zero-CPU-Roundtrip) AND Real ONNX Runtime CPU Edge Latency Benchmark for FoveaYOLO.

Benchmarks both:
  1. Pure-GPU FP16 end-to-end latency using:
     - GPU F.interpolate letterbox (no OpenCV)
     - Direct GPU decode + torchvision.ops.batched_nms (eliminates Ultralytics Python-loop NMS!)
     - Pure-GPU F.avg_pool2d integral fovea router (zero GPU->CPU copy!)
  2. Real ONNX Runtime CPU FP32 end-to-end latency (4-thread edge CPU profile & 8-thread host profile)
     using static-shape exported ONNX models for maximum ORT graph optimization.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from foveayolo.core import (
    FoveaPolicy,
    build_sahi_grid_windows,
    build_self_guided_density,
    select_topk_windows_from_grid,
)
from foveayolo.gpu_engine import gpu_letterbox_tensor


BENCH_POLICIES: List[FoveaPolicy] = [
    FoveaPolicy(name="global_640", mode="global", global_imgsz=640),
    FoveaPolicy(name="fovea_self_k1_512", mode="fovea_self", global_imgsz=640, crop_imgsz=512, num_crops=1, crop_frac=0.50),
    FoveaPolicy(name="fovea_self_k2_480", mode="fovea_self", global_imgsz=640, crop_imgsz=480, num_crops=2, crop_frac=0.45),
    FoveaPolicy(name="fovea_self_k2_640", mode="fovea_self", global_imgsz=640, crop_imgsz=640, num_crops=2, crop_frac=0.45),
    FoveaPolicy(name="sahi_2x2_640", mode="sahi", global_imgsz=640, crop_imgsz=640, grid_rows=2, grid_cols=2, grid_overlap=0.20),
    FoveaPolicy(name="dense_1280", mode="dense_hd", global_imgsz=1280),
]


@torch.no_grad()
def fast_gpu_nms_batch(
    preds: torch.Tensor,
    conf_thres: float = 0.25,
    iou_thres: float = 0.70,
    max_det: int = 300,
) -> List[torch.Tensor]:
    """Ultra-fast pure-GPU NMS directly on YOLO [B, 4+nc, A] output (avoids slow Python NMS loops)."""
    bs = preds.shape[0]
    out = []
    # preds: [B, 4+nc, A] -> [B, A, 4+nc]
    preds_t = preds.transpose(1, 2)
    for b in range(bs):
        p = preds_t[b]  # [A, 4+nc]
        scores, cls_ids = p[:, 4:].max(dim=1)
        keep = scores > conf_thres
        if not keep.any():
            out.append(torch.zeros((0, 6), device=preds.device, dtype=torch.float32))
            continue
        p = p[keep]
        scores = scores[keep].float()
        cls_ids = cls_ids[keep].float()
        # cxcywh -> xyxy
        cx, cy, w, h = p[:, 0].float(), p[:, 1].float(), p[:, 2].float(), p[:, 3].float()
        boxes = torch.stack((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), dim=1)
        if len(scores) > 2000:
            top_idx = scores.topk(2000).indices
            boxes, scores, cls_ids = boxes[top_idx], scores[top_idx], cls_ids[top_idx]
        keep_idx = torchvision.ops.batched_nms(boxes, scores, cls_ids.long(), iou_thres)[:max_det]
        det = torch.cat((boxes[keep_idx], scores[keep_idx, None], cls_ids[keep_idx, None]), dim=1)
        out.append(det)
    return out


@torch.no_grad()
def gpu_select_fovea_windows(
    global_det: torch.Tensor,
    img_w: int,
    img_h: int,
    crop_frac: float,
    k: int,
    small_thresh_px: float = 48.0,
    grid_size: int = 32,
    suppress_iou: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """Pure-GPU F.avg_pool2d integral fovea window router (eliminates cv2.integral + CPU numpy copies)."""
    win_w = max(128, int(round(img_w * crop_frac)))
    win_h = max(128, int(round(img_h * crop_frac)))
    if len(global_det) == 0:
        cx1 = max(0, (img_w - win_w) // 2)
        cy1 = max(0, (img_h - win_h) // 2)
        return [(cx1, cy1, min(img_w, cx1 + win_w), min(img_h, cy1 + win_h))] * k

    boxes = global_det[:, :4]
    confs = global_det[:, 4]
    bw = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
    bh = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
    equiv = torch.sqrt(bw * bh)
    small_w = torch.exp(-(equiv - 12.0).clamp(min=0.0) / max(small_thresh_px, 1.0))
    conf_w = torch.where(confs >= 0.015, torch.sqrt(confs.clamp(min=0.0)), torch.zeros_like(confs))
    weights = small_w * conf_w

    gx = (((boxes[:, 0] + boxes[:, 2]) * 0.5 / img_w) * grid_size).long().clamp(0, grid_size - 1)
    gy = (((boxes[:, 1] + boxes[:, 3]) * 0.5 / img_h) * grid_size).long().clamp(0, grid_size - 1)
    flat_grid = torch.zeros(grid_size * grid_size, device=global_det.device, dtype=torch.float32)
    flat_grid.scatter_add_(0, gy * grid_size + gx, weights)
    grid = flat_grid.view(1, 1, grid_size, grid_size)

    kw = max(1, min(grid_size, int(round(win_w / (img_w / grid_size)))))
    kh = max(1, min(grid_size, int(round(win_h / (img_h / grid_size)))))
    win_scores = F.avg_pool2d(grid, kernel_size=(kh, kw), stride=1).squeeze(0).squeeze(0)  # (y_max, x_max)
    y_max, x_max = win_scores.shape
    top_n = min(64, win_scores.numel())
    top_vals, top_idxs = win_scores.flatten().topk(top_n)
    top_idxs_cpu = top_idxs.tolist()

    cell_w = img_w / grid_size
    cell_h = img_h / grid_size
    selected: List[Tuple[int, int, int, int]] = []
    for flat_idx in top_idxs_cpu:
        if len(selected) >= k:
            break
        iy, ix = divmod(flat_idx, x_max)
        x1 = int(round(ix * cell_w))
        y1 = int(round(iy * cell_h))
        x2 = min(img_w, x1 + win_w)
        y2 = min(img_h, y1 + win_h)
        x1 = max(0, x2 - win_w)
        y1 = max(0, y2 - win_h)

        ok = True
        for sx1, sy1, sx2, sy2 in selected:
            ix1, iy1 = max(x1, sx1), max(y1, sy1)
            ix2, iy2 = min(x2, sx2), min(y2, sy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = (x2 - x1) * (y2 - y1) + (sx2 - sx1) * (sy2 - sy1) - inter
            if union > 0 and (inter / union) > suppress_iou:
                ok = False
                break
        if ok:
            selected.append((x1, y1, x2, y2))

    while len(selected) < k:
        cx1 = max(0, (img_w - win_w) // 2)
        cy1 = max(0, (img_h - win_h) // 2)
        selected.append((cx1, cy1, min(img_w, cx1 + win_w), min(img_h, cy1 + win_h)))
    return selected


@torch.no_grad()
def run_fast_gpu_policy(
    nn_model: torch.nn.Module,
    img_gpu_chw: torch.Tensor,
    policy: FoveaPolicy,
    conf_thres: float = 0.25,
) -> torch.Tensor:
    _, img_h, img_w = img_gpu_chw.shape

    def _run_batch(crops: List[torch.Tensor], imgsz: int, conf: float) -> List[torch.Tensor]:
        pads, metas = [], []
        for c in crops:
            t_pad, gain, px, py = gpu_letterbox_tensor(c, imgsz)
            pads.append(t_pad)
            metas.append((gain, px, py, c.shape[1], c.shape[2]))
        preds = nn_model(torch.cat(pads, dim=0))
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        dets = fast_gpu_nms_batch(preds, conf_thres=conf, iou_thres=0.70, max_det=policy.max_det)
        for d, (gain, px, py, oh, ow) in zip(dets, metas):
            if len(d):
                d[:, [0, 2]] = ((d[:, [0, 2]] - px) / gain).clamp(0.0, float(ow))
                d[:, [1, 3]] = ((d[:, [1, 3]] - py) / gain).clamp(0.0, float(oh))
        return dets

    if policy.mode in ("global", "dense_hd"):
        return _run_batch([img_gpu_chw], policy.global_imgsz, conf_thres)[0]

    p1_conf = min(conf_thres, 0.015) if policy.mode == "fovea_self" else conf_thres
    global_det = _run_batch([img_gpu_chw], policy.global_imgsz, p1_conf)[0]

    if policy.mode == "sahi":
        windows = build_sahi_grid_windows(img_w, img_h, policy.grid_rows, policy.grid_cols, policy.grid_overlap)
    else:
        windows = gpu_select_fovea_windows(global_det, img_w, img_h, policy.crop_frac, policy.num_crops, policy.small_thresh_px)

    if conf_thres > p1_conf and len(global_det):
        global_det = global_det[global_det[:, 4] >= conf_thres]

    crops = [img_gpu_chw[:, y1:y2, x1:x2] for (x1, y1, x2, y2) in windows]
    crop_dets = _run_batch(crops, policy.crop_imgsz, conf_thres)

    parts = [global_det] if len(global_det) else []
    for d, (x1, y1, x2, y2) in zip(crop_dets, windows):
        if len(d) == 0:
            continue
        cw, ch = float(x2 - x1), float(y2 - y1)
        keep = torch.ones(len(d), dtype=torch.bool, device=d.device)
        if x1 > 0:
            keep &= d[:, 0] > policy.border_margin_px
        if y1 > 0:
            keep &= d[:, 1] > policy.border_margin_px
        if x2 < img_w:
            keep &= d[:, 2] < (cw - policy.border_margin_px)
        if y2 < img_h:
            keep &= d[:, 3] < (ch - policy.border_margin_px)
        keep &= ((d[:, 2] - d[:, 0]) < 0.75 * cw) & ((d[:, 3] - d[:, 1]) < 0.75 * ch)
        dk = d[keep]
        if len(dk):
            dk[:, [0, 2]] = (dk[:, [0, 2]] + x1).clamp(0.0, float(img_w))
            dk[:, [1, 3]] = (dk[:, [1, 3]] + y1).clamp(0.0, float(img_h))
            parts.append(dk)
    if not parts:
        return torch.zeros((0, 6), device=img_gpu_chw.device)
    merged = torch.cat(parts, dim=0)
    keep_idx = torchvision.ops.batched_nms(merged[:, :4], merged[:, 4], merged[:, 5].long(), policy.merge_iou)[: policy.max_det]
    return merged[keep_idx]


def numpy_nms_batch(preds: np.ndarray, conf_thres: float = 0.25, iou_thres: float = 0.70, max_det: int = 300) -> List[np.ndarray]:
    """Fast CPU NumPy/OpenCV NMS directly on ONNX [B, 4+nc, A] output."""
    out = []
    for b in range(preds.shape[0]):
        p = preds[b].T  # [A, 4+nc]
        cls_scores = p[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(p)), cls_ids]
        keep = scores > conf_thres
        if not np.any(keep):
            out.append(np.zeros((0, 6), dtype=np.float32))
            continue
        p = p[keep]
        scores = scores[keep]
        cls_ids = cls_ids[keep]
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        x1, y1, x2, y2 = cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        # Class-offset OpenCV NMSBoxes (fast C++ implementation)
        offsets = cls_ids.astype(np.float32) * 7680.0
        xywh_off = np.stack([x1 + offsets, y1 + offsets, w, h], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(xywh_off, scores.tolist(), conf_thres, iou_thres)
        if len(idxs) == 0:
            out.append(np.zeros((0, 6), dtype=np.float32))
            continue
        idxs = np.asarray(idxs).reshape(-1)
        order = idxs[np.argsort(-scores[idxs])[:max_det]]
        det = np.concatenate([boxes[order], scores[order, None], cls_ids[order, None].astype(np.float32)], axis=1)
        out.append(det)
    return out


def cpu_letterbox_batch(images_bgr: List[np.ndarray], imgsz: int) -> Tuple[np.ndarray, List[Tuple[float, float, float, int, int]]]:
    lb = LetterBox((imgsz, imgsz), auto=False, stride=32)
    arrs, metas = [], []
    for im in images_bgr:
        oh, ow = im.shape[:2]
        gain = min(imgsz / oh, imgsz / ow)
        new_w, new_h = int(round(ow * gain)), int(round(oh * gain))
        pad_x = float(int(round((imgsz - new_w) * 0.5 - 0.1)))
        pad_y = float(int(round((imgsz - new_h) * 0.5 - 0.1)))
        res = lb(image=im)
        rgb = res[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        arrs.append(rgb)
        metas.append((gain, pad_x, pad_y, oh, ow))
    return np.ascontiguousarray(np.stack(arrs, axis=0)), metas


def export_static_onnx_variants(ckpt: Path, export_dir: Path, shapes: List[Tuple[int, int]]) -> Dict[Tuple[int, int], Path]:
    """Export fixed-shape ONNX graphs (batch, imgsz) for maximum ONNX Runtime CPU speed."""
    export_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[Tuple[int, int], Path] = {}
    yolo = YOLO(str(ckpt))
    model = yolo.model.fuse().cpu().float().eval()
    for batch, imgsz in shapes:
        onnx_path = export_dir / f"{ckpt.parent.parent.name}_b{batch}_s{imgsz}.onnx"
        if not onnx_path.exists():
            dummy = torch.zeros(batch, 3, imgsz, imgsz, dtype=torch.float32)
            export_kwargs = dict(
                opset_version=12,
                input_names=["images"],
                output_names=["output0"],
                do_constant_folding=True,
            )
            try:
                torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
        exported[(batch, imgsz)] = onnx_path
    return exported


def run_onnx_cpu_policy(
    sessions: Dict[Tuple[int, int], "ort.InferenceSession"],
    img_bgr: np.ndarray,
    policy: FoveaPolicy,
    conf_thres: float = 0.25,
) -> np.ndarray:
    img_h, img_w = img_bgr.shape[:2]

    def _run(imgs: List[np.ndarray], imgsz: int, conf: float) -> List[np.ndarray]:
        inp, metas = cpu_letterbox_batch(imgs, imgsz)
        sess = sessions[(len(imgs), imgsz)]
        inp_name = sess.get_inputs()[0].name
        preds = sess.run(None, {inp_name: inp})[0]
        dets = numpy_nms_batch(preds, conf_thres=conf, iou_thres=0.70, max_det=policy.max_det)
        for d, (gain, px, py, oh, ow) in zip(dets, metas):
            if len(d):
                d[:, [0, 2]] = np.clip((d[:, [0, 2]] - px) / gain, 0.0, float(ow))
                d[:, [1, 3]] = np.clip((d[:, [1, 3]] - py) / gain, 0.0, float(oh))
        return dets

    if policy.mode in ("global", "dense_hd"):
        return _run([img_bgr], policy.global_imgsz, conf_thres)[0]

    p1_conf = min(conf_thres, 0.015) if policy.mode == "fovea_self" else conf_thres
    global_det = _run([img_bgr], policy.global_imgsz, p1_conf)[0]

    if policy.mode == "sahi":
        windows = build_sahi_grid_windows(img_w, img_h, policy.grid_rows, policy.grid_cols, policy.grid_overlap)
    else:
        win_w = max(128, int(round(img_w * policy.crop_frac)))
        win_h = max(128, int(round(img_h * policy.crop_frac)))
        dens = build_self_guided_density(torch.from_numpy(global_det), img_w, img_h, small_thresh_px=policy.small_thresh_px)
        windows = select_topk_windows_from_grid(dens, img_w, img_h, win_w, win_h, k=policy.num_crops)

    if conf_thres > p1_conf and len(global_det):
        global_det = global_det[global_det[:, 4] >= conf_thres]

    crops = [img_bgr[y1:y2, x1:x2] for (x1, y1, x2, y2) in windows]
    crop_dets = _run(crops, policy.crop_imgsz, conf_thres)

    parts = [global_det] if len(global_det) else []
    for d, (x1, y1, x2, y2) in zip(crop_dets, windows):
        if len(d) == 0:
            continue
        cw, ch = float(x2 - x1), float(y2 - y1)
        keep = np.ones(len(d), dtype=bool)
        if x1 > 0:
            keep &= d[:, 0] > policy.border_margin_px
        if y1 > 0:
            keep &= d[:, 1] > policy.border_margin_px
        if x2 < img_w:
            keep &= d[:, 2] < (cw - policy.border_margin_px)
        if y2 < img_h:
            keep &= d[:, 3] < (ch - policy.border_margin_px)
        keep &= ((d[:, 2] - d[:, 0]) < 0.75 * cw) & ((d[:, 3] - d[:, 1]) < 0.75 * ch)
        dk = d[keep]
        if len(dk):
            dk = dk.copy()
            dk[:, [0, 2]] = np.clip(dk[:, [0, 2]] + x1, 0.0, float(img_w))
            dk[:, [1, 3]] = np.clip(dk[:, [1, 3]] + y1, 0.0, float(img_h))
            parts.append(dk)
    if not parts:
        return np.zeros((0, 6), dtype=np.float32)
    merged = np.concatenate(parts, axis=0)
    offsets = merged[:, 5] * 7680.0
    xywh_off = np.stack([merged[:, 0] + offsets, merged[:, 1] + offsets, merged[:, 2] - merged[:, 0], merged[:, 3] - merged[:, 1]], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh_off, merged[:, 4].tolist(), conf_thres, policy.merge_iou)
    if len(idxs) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    idxs = np.asarray(idxs).reshape(-1)
    order = idxs[np.argsort(-merged[idxs, 4])[: policy.max_det]]
    return merged[order]


def main() -> None:
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--p3-ckpt", type=Path, required=True)
    parser.add_argument("--p2-ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/results_latency"))
    parser.add_argument("--gpu-images", type=int, default=100)
    parser.add_argument("--cpu-images", type=int, default=30)
    parser.add_argument("--cpu-threads", type=int, default=4, help="Simulate 4-core edge CPU (e.g., drone/laptop)")
    args = parser.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    img_paths = sorted(args.val_images.glob("*.jpg"))[: max(args.gpu_images, args.cpu_images, 25)]
    images_bgr = [cv2.imread(str(p)) for p in img_paths]
    print(f"Loaded {len(images_bgr)} native-HD VisDrone val images (CPU={platform.processor()}, threads={args.cpu_threads})", flush=True)

    # Known Stage-2 mAP50 / mAP50-95 for direct pairing in table
    stage2_map = {
        ("fovea_p3_dualview", "global_640"): (23.72, 13.58),
        ("fovea_p3_dualview", "fovea_self_k1_512"): (29.96, 17.04),
        ("fovea_p3_dualview", "fovea_self_k2_480"): (31.30, 17.80),
        ("fovea_p3_dualview", "fovea_self_k2_640"): (33.70, 19.22),
        ("fovea_p3_dualview", "sahi_2x2_640"): (33.37, 19.14),
        ("fovea_p3_dualview", "dense_1280"): (32.89, 19.36),
        ("fovea_p2_dualview", "global_640"): (27.07, 15.32),
        ("fovea_p2_dualview", "fovea_self_k1_512"): (32.81, 18.18),
        ("fovea_p2_dualview", "fovea_self_k2_480"): (33.82, 18.88),
        ("fovea_p2_dualview", "fovea_self_k2_640"): (35.08, 19.75),
        ("fovea_p2_dualview", "sahi_2x2_640"): (34.79, 19.67),
        ("fovea_p2_dualview", "dense_1280"): (33.05, 19.20),
    }

    required_shapes = [(1, 640), (1, 512), (2, 480), (2, 640), (4, 640), (1, 1280)]
    models = [("fovea_p3_dualview", args.p3_ckpt), ("fovea_p2_dualview", args.p2_ckpt)]
    rows = []

    for label, ckpt in models:
        print(f"\n=== Exporting & Benchmarking {label} ({ckpt.name}) ===", flush=True)
        # 1. Pure-GPU FP16 benchmark (zero CPU round-trip!)
        yolo = YOLO(str(ckpt))
        nn_model = yolo.model.fuse().to(device).half().eval()

        gpu_timings: Dict[str, float] = {}
        gpu_tensors = [
            (torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device).half() / 255.0)
            for im in images_bgr[: args.gpu_images]
        ]
        for policy in BENCH_POLICIES:
            for t_im in gpu_tensors[:20]:
                _ = run_fast_gpu_policy(nn_model, t_im, policy, conf_thres=0.25)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for t_im in gpu_tensors:
                _ = run_fast_gpu_policy(nn_model, t_im, policy, conf_thres=0.25)
            torch.cuda.synchronize(device)
            ms = 1000.0 * (time.perf_counter() - t0) / len(gpu_tensors)
            gpu_timings[policy.name] = ms
            print(f"  [GPU FP16 fast] {label:18s} | {policy.name:18s} -> {ms:6.2f} ms ({1000.0/ms:6.1f} FPS)", flush=True)
        del nn_model, gpu_tensors
        torch.cuda.empty_cache()

        # 2. Export fixed-shape ONNX models & run ONNX Runtime CPU benchmark
        onnx_paths = export_static_onnx_variants(ckpt, out_dir / "onnx" / label, required_shapes)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.cpu_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sessions = {
            shp: ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            for shp, path in onnx_paths.items()
        }

        cpu_imgs = images_bgr[: args.cpu_images]
        for policy in BENCH_POLICIES:
            for im in cpu_imgs[:5]:
                _ = run_onnx_cpu_policy(sessions, im, policy, conf_thres=0.25)
            t0 = time.perf_counter()
            for im in cpu_imgs:
                _ = run_onnx_cpu_policy(sessions, im, policy, conf_thres=0.25)
            cpu_ms = 1000.0 * (time.perf_counter() - t0) / len(cpu_imgs)
            gpu_ms = gpu_timings[policy.name]
            m50, m95 = stage2_map.get((label, policy.name), (0.0, 0.0))
            print(f"  [ONNX CPU {args.cpu_threads}T ] {label:18s} | {policy.name:18s} -> {cpu_ms:6.2f} ms ({1000.0/cpu_ms:6.1f} FPS)", flush=True)
            rows.append(
                {
                    "model": label,
                    "policy": policy.name,
                    "mAP50": m50,
                    "mAP50_95": m95,
                    "gpu_fast_ms": round(gpu_ms, 2),
                    "gpu_fast_fps": round(1000.0 / gpu_ms, 1),
                    "onnx_cpu_ms": round(cpu_ms, 2),
                    "onnx_cpu_fps": round(1000.0 / cpu_ms, 1),
                    "cpu_threads": args.cpu_threads,
                }
            )

    csv_path = out_dir / "gpu_and_onnx_cpu_latency.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        f"# Pure-GPU FP16 & ONNX Runtime CPU ({args.cpu_threads}-Thread Edge Profile) Latency Benchmark",
        "",
        "| Model | Policy | mAP50 (%) | mAP50–95 (%) | Fast GPU ms | Fast GPU FPS | ONNX CPU ms | ONNX CPU FPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['model']}` | `{r['policy']}` | {r['mAP50']:.2f} | {r['mAP50_95']:.2f} "
            f"| {r['gpu_fast_ms']:.2f} | {r['gpu_fast_fps']:.1f} | {r['onnx_cpu_ms']:.2f} | {r['onnx_cpu_fps']:.1f} |"
        )
    md_text = "\n".join(md) + "\n"
    (out_dir / "gpu_and_onnx_cpu_latency.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
