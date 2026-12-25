"""Evaluation Policies, Size-Stratified Recall Diagnostics, and Single-Checkpoint Benchmark for FoveaYOLO.

Evaluates a single trained checkpoint across:
  1. global_640            (1x baseline)
  2. dense_1280            (4x dense HD baseline)
  3. sahi_2x2_640          (5x blind uniform 2x2 grid + global)
  4. fovea_self_k1_512     (fixed K=1 self-guided native-HD crop @ 512px)
  5. fovea_self_k2_480     (fixed K=2 packed self-guided native-HD crops @ 480px)
  6. fovea_self_k2_640     (fixed K=2 packed self-guided native-HD crops @ 640px)
  7. fovea_oracle_k2_640   (theoretical ceiling of ideal 2-crop router @ 640px)

Computes exact Ultralytics AP50 / AP75 / AP50-95, size-stratified Recall@50/75,
real GPU end-to-end wall-clock ms/image (torch.cuda.synchronize), and FPS.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics, box_iou

from foveayolo.core import FoveaPolicy, infer_single_image_fovea


POLICIES: List[FoveaPolicy] = [
    FoveaPolicy(name="global_640", mode="global", global_imgsz=640),
    FoveaPolicy(name="fovea_self_k1_512", mode="fovea_self", global_imgsz=640, crop_imgsz=512, num_crops=1, crop_frac=0.50),
    FoveaPolicy(name="fovea_self_k2_480", mode="fovea_self", global_imgsz=640, crop_imgsz=480, num_crops=2, crop_frac=0.45),
    FoveaPolicy(name="fovea_self_k2_640", mode="fovea_self", global_imgsz=640, crop_imgsz=640, num_crops=2, crop_frac=0.45),
    FoveaPolicy(name="fovea_oracle_k2_640", mode="fovea_oracle", global_imgsz=640, crop_imgsz=640, num_crops=2, crop_frac=0.45),
    FoveaPolicy(name="sahi_2x2_640", mode="sahi", global_imgsz=640, crop_imgsz=640, grid_rows=2, grid_cols=2, grid_overlap=0.20),
    FoveaPolicy(name="dense_1280", mode="dense_hd", global_imgsz=1280),
]

SIZE_BINS = [
    ("<10px", 0.0, 10.0),
    ("10-20px", 10.0, 20.0),
    ("20-32px", 20.0, 32.0),
    (">=32px", 32.0, 1e9),
]


def load_gt_xyxy(label_path: Path, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    boxes, classes = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, w, h = [float(x) for x in parts[1:5]]
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
        classes.append(cls)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=np.int64)


def match_predictions(pred_classes: torch.Tensor, true_classes: torch.Tensor, iou: torch.Tensor, iouv: torch.Tensor) -> torch.Tensor:
    """Exact Ultralytics match_predictions across IoU thresholds [0.50:0.95]."""
    correct = np.zeros((pred_classes.shape[0], iouv.shape[0]), dtype=bool)
    correct_class = true_classes[:, None] == pred_classes
    iou_np = (iou * correct_class).cpu().numpy()
    iouv_np = iouv.cpu().numpy()
    for i, threshold in enumerate(iouv_np):
        matches = np.nonzero(iou_np >= threshold)
        matches = np.array(matches).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou_np[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool, device=pred_classes.device)


def evaluate_policy(
    nn_model: torch.nn.Module,
    val_records: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    policy: FoveaPolicy,
    device: torch.device,
    half: bool = True,
    names: Dict[int, str] = None,
) -> dict:
    iouv = torch.linspace(0.5, 0.95, 10, device=device)

    # Warm-up 15 images for accurate GPU wall-clock latency
    for im, gt_b, _ in val_records[:15]:
        _ = infer_single_image_fovea(nn_model, im, policy, device, half=half, gt_xyxy=gt_b)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    stats = []
    bin_tot = {k: 0 for k, _, _ in SIZE_BINS}
    bin_hit50 = {k: 0 for k, _, _ in SIZE_BINS}
    bin_hit75 = {k: 0 for k, _, _ in SIZE_BINS}
    gt_covered_by_crops = 0
    tiny_gt_total = 0

    t_start = time.perf_counter()
    for im, gt_b_np, gt_c_np in val_records:
        det, windows = infer_single_image_fovea(nn_model, im, policy, device, half=half, gt_xyxy=gt_b_np)

        # Track tiny GT crop coverage
        if len(gt_b_np):
            eq = np.sqrt(np.maximum(0.0, gt_b_np[:, 2] - gt_b_np[:, 0]) * np.maximum(0.0, gt_b_np[:, 3] - gt_b_np[:, 1]))
            tiny_mask = eq < 20.0
            tiny_gt_total += int(tiny_mask.sum())
            if windows and tiny_mask.any():
                cx = 0.5 * (gt_b_np[tiny_mask, 0] + gt_b_np[tiny_mask, 2])
                cy = 0.5 * (gt_b_np[tiny_mask, 1] + gt_b_np[tiny_mask, 3])
                cov = np.zeros(len(cx), dtype=bool)
                for (wx1, wy1, wx2, wy2) in windows:
                    cov |= (cx >= wx1) & (cx <= wx2) & (cy >= wy1) & (cy <= wy2)
                gt_covered_by_crops += int(cov.sum())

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

            # Size-stratified recall at IoU 0.50 and 0.75 (class-aware greedy matching)
            iou_np = iou.cpu().numpy()
            p_cls = det[:, 5].cpu().numpy().astype(np.int64)
            matched50 = np.zeros(len(gt_b_np), dtype=bool)
            matched75 = np.zeros(len(gt_b_np), dtype=bool)
            for pi in range(len(det)):
                sc50 = (gt_c_np == p_cls[pi]) & (~matched50)
                if sc50.any():
                    cand = np.where(sc50, iou_np[:, pi], -1.0)
                    g = int(np.argmax(cand))
                    if cand[g] >= 0.50:
                        matched50[g] = True
                sc75 = (gt_c_np == p_cls[pi]) & (~matched75)
                if sc75.any():
                    cand = np.where(sc75, iou_np[:, pi], -1.0)
                    g = int(np.argmax(cand))
                    if cand[g] >= 0.75:
                        matched75[g] = True

            for bname, lo, hi in SIZE_BINS:
                in_b = (eq >= lo) & (eq < hi)
                bin_hit50[bname] += int((in_b & matched50).sum())
                bin_hit75[bname] += int((in_b & matched75).sum())

        if len(gt_b_np):
            for bname, lo, hi in SIZE_BINS:
                bin_tot[bname] += int(((eq >= lo) & (eq < hi)).sum())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t_start
    ms_per_img = 1000.0 * elapsed / len(val_records)
    fps = len(val_records) / elapsed

    # Compute exact Ultralytics DetMetrics
    tp, conf, pred_cls, target_cls = [torch.cat(x, 0).numpy() for x in zip(*stats)]
    metrics = DetMetrics(names=names or {i: str(i) for i in range(10)})
    metrics.process(tp, conf, pred_cls, target_cls)

    return {
        "policy": policy.name,
        "mode": policy.mode,
        "num_crops": policy.num_crops if policy.mode != "sahi" else policy.grid_rows * policy.grid_cols,
        "crop_imgsz": policy.crop_imgsz if policy.mode not in ("global", "dense_hd") else policy.global_imgsz,
        "mAP50": round(float(metrics.box.map50) * 100.0, 2),
        "mAP75": round(float(metrics.box.map75) * 100.0, 2),
        "mAP50_95": round(float(metrics.box.map) * 100.0, 2),
        "precision": round(float(metrics.box.mp) * 100.0, 2),
        "recall": round(float(metrics.box.mr) * 100.0, 2),
        "r50_lt10": round(100.0 * bin_hit50["<10px"] / max(bin_tot["<10px"], 1), 2),
        "r75_lt10": round(100.0 * bin_hit75["<10px"] / max(bin_tot["<10px"], 1), 2),
        "r50_10_20": round(100.0 * bin_hit50["10-20px"] / max(bin_tot["10-20px"], 1), 2),
        "tiny_crop_cov_pct": round(100.0 * gt_covered_by_crops / max(tiny_gt_total, 1), 1),
        "ms_per_img": round(ms_per_img, 2),
        "fps": round(fps, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results_stage1"))
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() and torch.cuda.is_available() else "cpu")
    half = (not args.fp32) and (device.type == "cuda")

    print(f"Loading checkpoint: {args.checkpoint} (device={device}, half={half})", flush=True)
    yolo = YOLO(str(args.checkpoint))
    nn_model = yolo.model.fuse().to(device).eval()
    if half:
        nn_model.half()

    # Preload all 548 native-HD VisDrone val images into RAM so timing excludes disk I/O
    img_paths = sorted(args.val_images.glob("*.jpg"))
    labels_dir = args.val_images.parent / "labels"
    print(f"Preloading {len(img_paths)} native-HD VisDrone val images into RAM...", flush=True)
    val_records = []
    for p in img_paths:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gt_b, gt_c = load_gt_xyxy(labels_dir / f"{p.stem}.txt", w, h)
        val_records.append((im, gt_b, gt_c))

    rows = []
    for policy in POLICIES:
        print(f"Benchmarking {policy.name}...", flush=True)
        res = evaluate_policy(nn_model, val_records, policy, device=device, half=half, names=yolo.names)
        rows.append(res)
        print(
            f"  -> {res['policy']:22s} | mAP50={res['mAP50']:5.2f}% | mAP75={res['mAP75']:5.2f}% | "
            f"mAP50-95={res['mAP50_95']:5.2f}% | <10px R50={res['r50_lt10']:5.2f}% | "
            f"cov={res['tiny_crop_cov_pct']:4.1f}% | {res['ms_per_img']:5.2f} ms ({res['fps']:5.1f} FPS)",
            flush=True,
        )

    # Save CSV + Markdown
    csv_path = out_dir / "stage1_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    base = rows[0]
    md = [
        f"# Stage 1: Zero-Training Native-HD Foveated Zoom Proof (`{args.checkpoint.name}`)",
        "",
        "| Policy | Crops | mAP50 (%) | $\\Delta$50 | mAP75 (%) | mAP50–95 (%) | $\\Delta$50–95 | <10px R50 | 10–20px R50 | Tiny Cov (%) | Latency (ms) | FPS | Speed vs 1280 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    dense_ms = next((r["ms_per_img"] for r in rows if r["policy"] == "dense_1280"), base["ms_per_img"])
    for r in rows:
        sp = dense_ms / max(r["ms_per_img"], 1e-6)
        md.append(
            f"| `{r['policy']}` | {r['num_crops']} | {r['mAP50']:.2f} | {r['mAP50']-base['mAP50']:+.2f} "
            f"| {r['mAP75']:.2f} | {r['mAP50_95']:.2f} | {r['mAP50_95']-base['mAP50_95']:+.2f} "
            f"| {r['r50_lt10']:.2f} | {r['r50_10_20']:.2f} | {r['tiny_crop_cov_pct']:.1f} "
            f"| {r['ms_per_img']:.2f} | {r['fps']:.1f} | {sp:.2f}x |"
        )
    md_text = "\n".join(md) + "\n"
    (out_dir / "stage1_comparison.md").write_text(md_text, encoding="utf-8")
    (out_dir / "stage1_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
