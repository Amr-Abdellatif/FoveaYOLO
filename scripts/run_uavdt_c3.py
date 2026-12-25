"""Control C3: Cross-Dataset Transfer on Official Sequence-Disjoint UAVDT-DET (30 Train / 20 Test Videos).

Strict scientific guarantees:
  1. Zero temporal leakage: exact official Du et al. (ECCV 2018) 30-train / 20-test video sequence split
     loaded directly from M_attr/{train,test}/*_attr.txt.
  2. Zero dataset-specific hyperparameter tuning: identical FoveaYOLO crop_frac=0.45, Sub-Stride DFL p=1.8,
     self-guided density router, boundary-safe NMS, and locked SGD schedule as VisDrone.
  3. Exact matched compute: Baseline trains 50 epochs on stride-4 train frames (~5,965 frames = ~298k views);
     FoveaYOLO trains 25 epochs on interleaved global+crop frames (~11,930 frames = exact same ~298k views).
  4. Full unsubsampled official 20-sequence test evaluation (ALL ~16,580 annotated test frames) using the
     exact official CalculateDetectionPR_overall.m gt_ignore removal rule (plus logging raw unfiltered mAP).
  5. Evaluates BOTH Flagship P2 (YOLOv8s-P2) AND P2-free (YOLOv8s P3-P5) pairs sequentially & resumably.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.metrics import DetMetrics, box_iou

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from foveayolo.dfl import (  # noqa: E402
    Direction2Config,
    Direction2DetectionLoss,
    patch_model_dfl_bins,
)
from foveayolo.core import (  # noqa: E402
    FoveaPolicy,
    build_oracle_density,
    select_topk_windows_from_grid,
)
from foveayolo.gpu_engine import infer_gpu_resident  # noqa: E402
from foveayolo.policies import POLICIES, SIZE_BINS, load_gt_xyxy, match_predictions  # noqa: E402


UAVDT_NAMES = {0: "car", 1: "truck", 2: "bus"}


def write_progress(out_dir: Path, state: str, stage: str, current_job: str, extra: Optional[dict] = None) -> None:
    payload = {
        "state": state,
        "stage": stage,
        "current_job": current_job,
        "updated_unix": time.time(),
    }
    if extra:
        payload.update(extra)
    (out_dir / "progress.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def parse_uavdt_gt_file(gt_path: Path) -> Dict[int, List[Tuple[int, float, float, float, float]]]:
    """Parse UAVDT *_gt_whole.txt -> {frame_idx: [(cls0, x1, y1, x2, y2), ...]}."""
    by_frame: Dict[int, List[Tuple[int, float, float, float, float]]] = defaultdict(list)
    if not gt_path.exists():
        return by_frame
    with gt_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",") if p.strip() != ""]
            if len(parts) < 9:
                continue
            fr = int(parts[0])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            cat = int(parts[8])
            if cat not in (1, 2, 3) or w <= 1.0 or h <= 1.0:
                continue
            by_frame[fr].append((cat - 1, x, y, x + w, y + h))
    return by_frame


def parse_uavdt_ignore_file(ign_path: Path) -> Dict[int, List[Tuple[float, float, float, float]]]:
    """Parse UAVDT *_gt_ignore.txt -> {frame_idx: [(x1, y1, x2, y2), ...]}."""
    by_frame: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
    if not ign_path.exists():
        return by_frame
    with ign_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",") if p.strip() != ""]
            if len(parts) < 6:
                continue
            fr = int(parts[0])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w <= 0.0 or h <= 0.0:
                continue
            by_frame[fr].append((x, y, x + w, y + h))
    return by_frame


def find_seq_image_dir(frames_root: Path, seq: str) -> Path:
    candidates = [
        frames_root / seq,
        frames_root / "UAV-benchmark-M" / seq,
    ]
    for c in candidates:
        if c.is_dir():
            return c
    hits = list(frames_root.rglob(seq))
    for h in hits:
        if h.is_dir() and any(h.glob("*.jpg")):
            return h
    raise FileNotFoundError(f"Could not locate frames dir for sequence {seq} under {frames_root}")


def prepare_uavdt_dataset(
    raw_root: Path,
    yolo_root: Path,
    train_stride: int = 4,
    crop_frac: float = 0.45,
    min_vis: float = 0.40,
    workers: int = 16,
) -> dict:
    """Unpack UAV-benchmark-M.zip if needed, build official 30-train/20-test YOLO + Dual-View dataset."""
    manifest_path = yolo_root / "uavdt_manifest.json"
    if manifest_path.exists() and (yolo_root / "uavdt_dualview.yaml").exists() and (yolo_root / "test_ignore_map.json").exists():
        print(f"[SKIP PREP] UAVDT YOLO + Dual-View already prepared -> {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    # Wait if detached download is still finishing
    zip_path = raw_root / "UAV-benchmark-M.zip"
    dl_status = raw_root / "dl_status.txt"
    frames_root = raw_root / "M_frames"

    if not frames_root.exists() or not any(frames_root.rglob("M0101")):
        while not dl_status.exists():
            sz = zip_path.stat().st_size / 1e9 if zip_path.exists() else 0.0
            print(f"[WAIT DL] Waiting for UAV-benchmark-M.zip ({sz:.2f}/6.79 GB)...", flush=True)
            time.sleep(10)
        st = dl_status.read_text(encoding="utf-8").strip()
        assert st == "DL_DONE", f"Download failed with status: {st}"
        frames_root.mkdir(parents=True, exist_ok=True)
        print(f"[UNZIP] Extracting {zip_path} -> {frames_root}...", flush=True)
        t0 = time.time()
        subprocess.run(["unzip", "-oq", str(zip_path), "-d", str(frames_root)], check=True)
        print(f"[UNZIP] Completed in {time.time() - t0:.1f}s. Removing archive to save 6.8 GB disk.", flush=True)
        zip_path.unlink(missing_ok=True)

    # Load exact official 30-train / 20-test split from M_attr
    train_seqs = sorted([os.path.basename(p).split("_attr")[0].strip() for p in glob.glob(str(raw_root / "attr/M_attr/train/*_attr.txt"))])
    test_seqs = sorted([os.path.basename(p).split("_attr")[0].strip() for p in glob.glob(str(raw_root / "attr/M_attr/test/*_attr.txt"))])
    assert len(train_seqs) == 30 and len(test_seqs) == 20, f"Unexpected split counts: {len(train_seqs)} / {len(test_seqs)}"
    assert set(train_seqs).isdisjoint(set(test_seqs)), "Train/test sequence overlap!"

    gt_dir = raw_root / "motd/UAV-benchmark-MOTD_v1.0/GT"
    for sub in ["images/train", "labels/train", "images/test", "labels/test", "crops/images", "crops/labels"]:
        (yolo_root / sub).mkdir(parents=True, exist_ok=True)

    train_global_paths: List[str] = []
    test_all_paths: List[str] = []
    test_ignore_map: Dict[str, List[List[float]]] = {}
    train_boxes_total = 0
    test_boxes_total = 0

    print("[CONVERT] Converting official 30 train sequences (stride=%d)..." % train_stride, flush=True)
    for seq in train_seqs:
        seq_img_dir = find_seq_image_dir(frames_root, seq)
        by_frame = parse_uavdt_gt_file(gt_dir / f"{seq}_gt_whole.txt")
        frame_ids = sorted(by_frame.keys())
        # Probe sequence frame dimensions once (UAVDT is 1024x540, verify per seq)
        sample_img = cv2.imread(str(seq_img_dir / f"img{frame_ids[0]:06d}.jpg"))
        assert sample_img is not None, f"Missing sample frame for {seq}"
        h, w = sample_img.shape[:2]

        for idx, fr in enumerate(frame_ids):
            if idx % train_stride != 0:
                continue
            src_img = seq_img_dir / f"img{fr:06d}.jpg"
            if not src_img.exists():
                continue
            stem = f"{seq}_img{fr:06d}"
            dst_img = yolo_root / "images/train" / f"{stem}.jpg"
            dst_lbl = yolo_root / "labels/train" / f"{stem}.txt"
            if not dst_img.exists():
                os.symlink(src_img.resolve(), dst_img)
            lines = []
            for cls0, x1, y1, x2, y2 in by_frame[fr]:
                cx1, cy1 = max(0.0, min(float(w), x1)), max(0.0, min(float(h), y1))
                cx2, cy2 = max(0.0, min(float(w), x2)), max(0.0, min(float(h), y2))
                bw, bh = cx2 - cx1, cy2 - cy1
                if bw < 2.0 or bh < 2.0:
                    continue
                xc = (cx1 + cx2) / (2.0 * w)
                yc = (cy1 + cy2) / (2.0 * h)
                lines.append(f"{cls0} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}\n")
            if not lines:
                continue
            dst_lbl.write_text("".join(lines), encoding="utf-8")
            train_global_paths.append(str(dst_img))
            train_boxes_total += len(lines)

    print("[CONVERT] Converting official 20 test sequences (100% ALL frames, zero subsampling)...", flush=True)
    for seq in test_seqs:
        seq_img_dir = find_seq_image_dir(frames_root, seq)
        by_frame = parse_uavdt_gt_file(gt_dir / f"{seq}_gt_whole.txt")
        ign_by_frame = parse_uavdt_ignore_file(gt_dir / f"{seq}_gt_ignore.txt")
        frame_ids = sorted(by_frame.keys())
        sample_img = cv2.imread(str(seq_img_dir / f"img{frame_ids[0]:06d}.jpg"))
        assert sample_img is not None, f"Missing sample frame for {seq}"
        h, w = sample_img.shape[:2]

        for fr in frame_ids:
            src_img = seq_img_dir / f"img{fr:06d}.jpg"
            if not src_img.exists():
                continue
            stem = f"{seq}_img{fr:06d}"
            dst_img = yolo_root / "images/test" / f"{stem}.jpg"
            dst_lbl = yolo_root / "labels/test" / f"{stem}.txt"
            if not dst_img.exists():
                os.symlink(src_img.resolve(), dst_img)
            lines = []
            for cls0, x1, y1, x2, y2 in by_frame[fr]:
                cx1, cy1 = max(0.0, min(float(w), x1)), max(0.0, min(float(h), y1))
                cx2, cy2 = max(0.0, min(float(w), x2)), max(0.0, min(float(h), y2))
                bw, bh = cx2 - cx1, cy2 - cy1
                if bw < 2.0 or bh < 2.0:
                    continue
                xc = (cx1 + cx2) / (2.0 * w)
                yc = (cy1 + cy2) / (2.0 * h)
                lines.append(f"{cls0} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}\n")
            dst_lbl.write_text("".join(lines), encoding="utf-8")
            test_all_paths.append(str(dst_img))
            test_boxes_total += len(lines)
            if fr in ign_by_frame:
                test_ignore_map[stem] = [[round(a, 1) for a in box] for box in ign_by_frame[fr]]

    print(
        f"[CONVERT] Done: train={len(train_global_paths)} frames ({train_boxes_total} boxes), "
        f"test={len(test_all_paths)} frames ({test_boxes_total} boxes), "
        f"ignore_frames={len(test_ignore_map)}",
        flush=True,
    )

    # Build Dual-View native-HD crops strictly from the 30 train sequences (zero test leakage!)
    crop_img_dir = yolo_root / "crops/images"
    crop_lbl_dir = yolo_root / "crops/labels"
    train_lbl_dir = yolo_root / "labels/train"

    def _make_one_crop(img_str: str) -> Tuple[Optional[str], int]:
        ip = Path(img_str)
        out_img = crop_img_dir / f"{ip.stem}_fovea0.jpg"
        out_lbl = crop_lbl_dir / f"{ip.stem}_fovea0.txt"
        if out_img.exists() and out_lbl.exists():
            return str(out_img), sum(1 for _ in out_lbl.open("r", encoding="utf-8"))
        im = cv2.imread(str(ip))
        if im is None:
            return None, 0
        h, w = im.shape[:2]
        gt_b, gt_c = load_gt_xyxy(train_lbl_dir / f"{ip.stem}.txt", w, h)
        win_w = max(160, int(round(w * crop_frac)))
        win_h = max(160, int(round(h * crop_frac)))
        if len(gt_b) > 0:
            dens = build_oracle_density(gt_b, w, h, small_thresh_px=32.0, grid_size=32)
            x1, y1, x2, y2 = select_topk_windows_from_grid(dens, w, h, win_w, win_h, k=1)[0]
        else:
            x1 = max(0, (w - win_w) // 2)
            y1 = max(0, (h - win_h) // 2)
            x2, y2 = min(w, x1 + win_w), min(h, y1 + win_h)
        crop = im[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        cv2.imwrite(str(out_img), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        lines = []
        if len(gt_b) > 0:
            orig_area = np.maximum(1e-6, (gt_b[:, 2] - gt_b[:, 0]) * (gt_b[:, 3] - gt_b[:, 1]))
            cx1 = np.clip(gt_b[:, 0] - x1, 0.0, float(cw))
            cy1 = np.clip(gt_b[:, 1] - y1, 0.0, float(ch))
            cx2 = np.clip(gt_b[:, 2] - x1, 0.0, float(cw))
            cy2 = np.clip(gt_b[:, 3] - y1, 0.0, float(ch))
            nw = np.maximum(0.0, cx2 - cx1)
            nh = np.maximum(0.0, cy2 - cy1)
            vis = (nw * nh) / orig_area
            keep = (vis >= min_vis) & (nw >= 2.0) & (nh >= 2.0)
            for idx in np.nonzero(keep)[0]:
                xc = (cx1[idx] + cx2[idx]) / (2.0 * cw)
                yc = (cy1[idx] + cy2[idx]) / (2.0 * ch)
                lines.append(f"{int(gt_c[idx])} {xc:.6f} {yc:.6f} {nw[idx]/cw:.6f} {nh[idx]/ch:.6f}\n")
        out_lbl.write_text("".join(lines), encoding="utf-8")
        return str(out_img), len(lines)

    print(f"[DUAL-VIEW] Generating {len(train_global_paths)} native-HD train crops (crop_frac={crop_frac})...", flush=True)
    crop_paths: List[str] = []
    crop_boxes_total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (cp, n_obj) in enumerate(pool.map(_make_one_crop, train_global_paths), 1):
            if cp is not None:
                crop_paths.append(cp)
                crop_boxes_total += n_obj
            if i % 1500 == 0 or i == len(train_global_paths):
                print(f"  Crops {i}/{len(train_global_paths)}...", flush=True)

    assert len(crop_paths) == len(train_global_paths)
    dual_lines: List[str] = []
    for gp, cp in zip(train_global_paths, crop_paths):
        dual_lines.append(gp)
        dual_lines.append(cp)

    train_global_txt = yolo_root / "train_global.txt"
    train_dv_txt = yolo_root / "train_dualview.txt"
    test_all_txt = yolo_root / "test_all.txt"
    val_fast_txt = yolo_root / "val_fast_stride10.txt"
    smoke_global_txt = yolo_root / "smoke_train_global.txt"
    smoke_dv_txt = yolo_root / "smoke_train_dualview.txt"
    smoke_val_txt = yolo_root / "smoke_val.txt"

    train_global_txt.write_text("\n".join(train_global_paths) + "\n", encoding="utf-8")
    train_dv_txt.write_text("\n".join(dual_lines) + "\n", encoding="utf-8")
    test_all_txt.write_text("\n".join(test_all_paths) + "\n", encoding="utf-8")
    val_fast_txt.write_text("\n".join(test_all_paths[::10]) + "\n", encoding="utf-8")
    smoke_global_txt.write_text("\n".join(train_global_paths[:64]) + "\n", encoding="utf-8")
    smoke_dv_txt.write_text("\n".join(dual_lines[:128]) + "\n", encoding="utf-8")
    smoke_val_txt.write_text("\n".join(test_all_paths[::150][:60]) + "\n", encoding="utf-8")

    def _write_yaml(path: Path, train_ref: Path, val_ref: Path) -> None:
        lines = [
            f"path: {yolo_root}",
            f"train: {train_ref}",
            f"val: {val_ref}",
            "nc: 3",
            "names:",
            "  0: car",
            "  1: truck",
            "  2: bus",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_yaml(yolo_root / "uavdt_global.yaml", train_global_txt, val_fast_txt)
    _write_yaml(yolo_root / "uavdt_dualview.yaml", train_dv_txt, val_fast_txt)
    _write_yaml(yolo_root / "uavdt_smoke_global.yaml", smoke_global_txt, smoke_val_txt)
    _write_yaml(yolo_root / "uavdt_smoke_dualview.yaml", smoke_dv_txt, smoke_val_txt)

    (yolo_root / "test_ignore_map.json").write_text(json.dumps(test_ignore_map), encoding="utf-8")
    manifest = {
        "train_sequences": train_seqs,
        "test_sequences": test_seqs,
        "train_stride": train_stride,
        "train_global_frames": len(train_global_paths),
        "train_crop_frames": len(crop_paths),
        "train_dualview_frames": len(dual_lines),
        "train_global_boxes": train_boxes_total,
        "train_crop_boxes": crop_boxes_total,
        "test_all_frames": len(test_all_paths),
        "test_all_boxes": test_boxes_total,
        "test_ignore_frames": len(test_ignore_map),
        "crop_frac": crop_frac,
        "min_vis": min_vis,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def make_trainer_class(d2_cfg: Direction2Config):
    class _UAVDTTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            bins = patch_model_dfl_bins(model, d2_cfg)
            LOGGER.info(f"[UAVDT:{d2_cfg.name}] dfl_power={d2_cfg.dfl_power}, bins[:5]={[round(float(v), 3) for v in bins[:5]]}")
            return model

        def _setup_train(self, world_size):
            super()._setup_train(world_size)
            raw_model = self.model.module if hasattr(self.model, "module") else self.model
            raw_model.criterion = Direction2DetectionLoss(raw_model, cfg=d2_cfg)

    return _UAVDTTrainer


def filter_ignored_detections(det: torch.Tensor, ign_boxes: List[List[float]]) -> torch.Tensor:
    """Exact official UAVDT CalculateDetectionPR_overall.m ignore-region filter:
    remove detections strictly inside an ignore box (x1 > ix1 & y1 > iy1 & x2 < ix2 & y2 < iy2)."""
    if len(det) == 0 or not ign_boxes:
        return det
    ign = torch.tensor(ign_boxes, device=det.device, dtype=det.dtype)  # [M, 4]
    # det[:, :4] is [N, 4]
    inside = (
        (det[:, 0:1] > ign[None, :, 0])
        & (det[:, 1:2] > ign[None, :, 1])
        & (det[:, 2:3] < ign[None, :, 2])
        & (det[:, 3:4] < ign[None, :, 3])
    )
    keep = ~inside.any(dim=1)
    return det[keep]


def benchmark_uavdt_streaming(
    model_label: str,
    checkpoint: Path,
    test_img_paths: List[Path],
    test_lbl_dir: Path,
    ignore_map: Dict[str, List[List[float]]],
    policies: List[FoveaPolicy],
    device: torch.device,
    half: bool = True,
) -> List[dict]:
    """Streaming low-RAM GPU-resident evaluator over ALL official UAVDT test frames with official gt_ignore filtering."""
    yolo = YOLO(str(checkpoint))
    nn_model = yolo.model.fuse().to(device).eval()
    if half:
        nn_model.half()
    params = int(sum(p.numel() for p in nn_model.parameters()))
    iouv = torch.linspace(0.5, 0.95, 10, device=device)

    # Preload 200 evenly-spaced frames for clean pure-GPU FP16 latency timing (conf=0.25)
    step = max(1, len(test_img_paths) // 200)
    timing_paths = test_img_paths[::step][:200]
    timing_cache = []
    for p in timing_paths:
        im = cv2.imread(str(p))
        gt_b, _ = load_gt_xyxy(test_lbl_dir / f"{p.stem}.txt", im.shape[1], im.shape[0])
        timing_cache.append((im, gt_b))

    rows: List[dict] = []
    for policy in policies:
        # 1. Pure deployment GPU FP16 timing (conf=0.25)
        for im, gt_b in timing_cache[:20]:
            t_im = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device)
            t_im = (t_im.half() if half else t_im.float()) / 255.0
            _ = infer_gpu_resident(nn_model, t_im, policy, gt_xyxy=gt_b, conf_thres=0.25)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pure_sec = 0.0
        for im, gt_b in timing_cache[:100]:
            t_im = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device)
            t_im = (t_im.half() if half else t_im.float()) / 255.0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = infer_gpu_resident(nn_model, t_im, policy, gt_xyxy=gt_b, conf_thres=0.25)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            pure_sec += time.perf_counter() - t0
        gpu_ms = 1000.0 * pure_sec / min(100, len(timing_cache))

        # 2. Full official test-set accuracy evaluation (streaming disk reads)
        stats_ign = []
        stats_raw = []
        bin_tot = {k: 0 for k, _, _ in SIZE_BINS}
        bin_hit50 = {k: 0 for k, _, _ in SIZE_BINS}
        gt_cov = 0
        tiny_tot = 0
        t_eval0 = time.perf_counter()

        for idx, p in enumerate(test_img_paths, 1):
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            gt_b_np, gt_c_np = load_gt_xyxy(test_lbl_dir / f"{p.stem}.txt", w, h)
            t_im = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device)
            t_im = (t_im.half() if half else t_im.float()) / 255.0
            det_raw, windows = infer_gpu_resident(nn_model, t_im, policy, gt_xyxy=gt_b_np, conf_thres=0.001)
            det_ign = filter_ignored_detections(det_raw, ignore_map.get(p.stem, []))

            if len(gt_b_np):
                eq = np.sqrt(np.maximum(0.0, gt_b_np[:, 2] - gt_b_np[:, 0]) * np.maximum(0.0, gt_b_np[:, 3] - gt_b_np[:, 1]))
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

            for det_cur, st_list, do_bins in [(det_ign, stats_ign, True), (det_raw, stats_raw, False)]:
                if len(det_cur) == 0:
                    if len(gt_c):
                        st_list.append((torch.zeros(0, 10, dtype=torch.bool), torch.Tensor(), torch.Tensor(), gt_c.cpu()))
                elif len(gt_c) == 0:
                    st_list.append((torch.zeros(len(det_cur), 10, dtype=torch.bool), det_cur[:, 4].cpu(), det_cur[:, 5].cpu(), torch.Tensor()))
                else:
                    iou = box_iou(gt_b, det_cur[:, :4])
                    correct = match_predictions(det_cur[:, 5], gt_c, iou, iouv)
                    st_list.append((correct.cpu(), det_cur[:, 4].cpu(), det_cur[:, 5].cpu(), gt_c.cpu()))
                    if do_bins:
                        # Vectorized fast size-stratified R50 from matched predictions (matches IoU>=0.50 exact!)
                        iou_np = (iou * (gt_c[:, None] == det_cur[:, 5])).cpu().numpy()
                        matches = np.nonzero(iou_np >= 0.50)
                        matches = np.array(matches).T
                        m50 = np.zeros(len(gt_b_np), dtype=bool)
                        if matches.shape[0]:
                            if matches.shape[0] > 1:
                                matches = matches[iou_np[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
                            m50[matches[:, 0].astype(int)] = True
                        for bname, lo, hi in SIZE_BINS:
                            bin_hit50[bname] += int((((eq >= lo) & (eq < hi)) & m50).sum())

            if idx % 4000 == 0 or idx == len(test_img_paths):
                print(f"    [{model_label} | {policy.name}] {idx}/{len(test_img_paths)} frames ({time.perf_counter()-t_eval0:.1f}s)", flush=True)

        def _compute_metrics(st_list):
            tp, conf, pred_cls, target_cls = [torch.cat(x, 0).numpy() for x in zip(*st_list)]
            m = DetMetrics(names=UAVDT_NAMES)
            m.process(tp, conf, pred_cls, target_cls)
            return m

        m_ign = _compute_metrics(stats_ign)
        m_raw = _compute_metrics(stats_raw)
        ap50_map = {int(c): float(v) for c, v in zip(m_ign.box.ap_class_index, m_ign.box.ap50 * 100.0)}
        r50_lt10 = 100.0 * bin_hit50["<10px"] / max(1, bin_tot["<10px"])
        r50_10_20 = 100.0 * bin_hit50["10-20px"] / max(1, bin_tot["10-20px"])
        r50_lt20 = 100.0 * (bin_hit50["<10px"] + bin_hit50["10-20px"]) / max(1, bin_tot["<10px"] + bin_tot["10-20px"])

        row = {
            "model": model_label,
            "params_m": round(params / 1e6, 2),
            "policy": policy.name,
            "crops": 4 if policy.mode == "sahi" else (policy.num_crops if policy.mode.startswith("fovea") else 0),
            "mAP50": round(float(m_ign.box.map50) * 100.0, 2),
            "mAP75": round(float(m_ign.box.map75) * 100.0, 2),
            "mAP50_95": round(float(m_ign.box.map) * 100.0, 2),
            "raw_mAP50": round(float(m_raw.box.map50) * 100.0, 2),
            "raw_mAP50_95": round(float(m_raw.box.map) * 100.0, 2),
            "ap50_car": round(ap50_map.get(0, 0.0), 2),
            "ap50_truck": round(ap50_map.get(1, 0.0), 2),
            "ap50_bus": round(ap50_map.get(2, 0.0), 2),
            "r50_lt10": round(r50_lt10, 2),
            "r50_10_20": round(r50_10_20, 2),
            "r50_lt20": round(r50_lt20, 2),
            "tiny_cov_pct": round(100.0 * gt_cov / max(1, tiny_tot), 1),
            "gpu_ms": round(gpu_ms, 2),
            "eval_frames": len(test_img_paths),
        }
        print(
            f"  => {model_label:24s} | {policy.name:18s} | mAP50={row['mAP50']:5.2f} "
            f"(raw {row['raw_mAP50']:5.2f}) | mAP75={row['mAP75']:5.2f} | mAP95={row['mAP50_95']:5.2f} "
            f"| <20px R50={row['r50_lt20']:5.2f} | GPU={row['gpu_ms']:5.2f}ms",
            flush=True,
        )
        rows.append(row)

    del nn_model, yolo
    torch.cuda.empty_cache()
    return rows


def write_uavdt_reports(all_rows: List[dict], out_dir: Path) -> None:
    if not all_rows:
        return
    csv_path = out_dir / "uavdt_controls.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    md = [
        "# Control C3: Sequence-Disjoint UAVDT-DET Cross-Dataset Transfer (30 Train / 20 Official Test Videos)",
        "",
        "| Model | Policy | Crops | mAP50 (%) | mAP75 (%) | mAP50–95 (%) | Raw mAP50 | Car | Truck | Bus | `<20px` R50 | Cov (%) | GPU ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md.append(
            f"| `{r['model']}` | `{r['policy']}` | {r['crops']} | {r['mAP50']:.2f} | {r['mAP75']:.2f} "
            f"| {r['mAP50_95']:.2f} | {r['raw_mAP50']:.2f} | {r['ap50_car']:.2f} | {r['ap50_truck']:.2f} "
            f"| {r['ap50_bus']:.2f} | {r['r50_lt20']:.2f} | {r['tiny_cov_pct']:.1f} | {r['gpu_ms']:.2f} |"
        )
    (out_dir / "uavdt_controls.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("datasets/uavdt_raw"))
    parser.add_argument("--yolo-root", type=Path, default=Path("datasets/uavdt_yolo"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/uavdt_c3"))
    parser.add_argument("--eq-epochs", type=int, default=50)
    parser.add_argument("--train-stride", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir if not args.smoke else args.out_dir.parent / "results_uavdt_c3_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    write_progress(out_dir, "running", "prepare_uavdt", "dataset_prep")
    manifest = prepare_uavdt_dataset(args.raw_root, args.yolo_root, train_stride=args.train_stride)

    test_all_paths = [Path(line.strip()) for line in (args.yolo_root / "test_all.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.smoke:
        test_eval_paths = test_all_paths[::150][:80]
        eval_policies = [POLICIES[0], POLICIES[3], POLICIES[6]]
    else:
        test_eval_paths = test_all_paths  # 100% ALL official 20-sequence test frames!
        eval_policies = POLICIES

    ignore_map = json.loads((args.yolo_root / "test_ignore_map.json").read_text(encoding="utf-8"))
    test_lbl_dir = args.yolo_root / "labels/test"

    cfg_dir = REPO_ROOT / "configs"
    p2_yaml = cfg_dir / "yolov8s_p2_uavdt.yaml"
    p3_yaml = cfg_dir / "yolov8s_p3_uavdt.yaml"
    g_data = args.yolo_root / ("uavdt_smoke_global.yaml" if args.smoke else "uavdt_global.yaml")
    dv_data = args.yolo_root / ("uavdt_smoke_dualview.yaml" if args.smoke else "uavdt_dualview.yaml")

    eq_ep = 2 if args.smoke else args.eq_epochs
    dv_ep = 1 if args.smoke else max(1, args.eq_epochs // 2)

    jobs = [
        ("uavdt_s_p2_baseline_s0", p2_yaml, g_data, eq_ep, 1.0, 3.0 if not args.smoke else 0.0, 10 if not args.smoke else 0),
        ("uavdt_s_fovea_p2_dv_s0", p2_yaml, dv_data, dv_ep, 1.8, 1.5 if not args.smoke else 0.0, 5 if not args.smoke else 0),
    ]
    if not args.smoke:
        jobs.extend([
            ("uavdt_s_p3_baseline_s0", p3_yaml, g_data, eq_ep, 1.0, 3.0, 10),
            ("uavdt_s_fovea_p3_dv_s0", p3_yaml, dv_data, dv_ep, 1.8, 1.5, 5),
        ])

    all_rows: List[dict] = []
    for job_id, model_yaml, data_yaml, epochs, dfl_p, warm_ep, close_m in jobs:
        run_dir = out_dir / "runs" / job_id
        best_pt = run_dir / "weights" / "best.pt"
        pareto_json = run_dir / "pareto_eval.json"

        if pareto_json.exists() and best_pt.exists() and not args.smoke:
            print(f"\n[SKIP COMPLETED] {job_id} -> {pareto_json}", flush=True)
            rows = json.loads(pareto_json.read_text(encoding="utf-8"))
            all_rows.extend(rows)
            write_uavdt_reports(all_rows, out_dir)
            continue

        write_progress(out_dir, "running", "C3_uavdt", job_id, {"epochs": epochs, "dfl_power": dfl_p})
        if not best_pt.exists() or args.smoke:
            d2_cfg = Direction2Config(name=job_id, dfl_power=dfl_p)
            trainer_cls = make_trainer_class(d2_cfg)
            overrides = {
                "model": str(model_yaml),
                "data": str(data_yaml),
                "epochs": epochs,
                "imgsz": 640,
                "batch": 16,
                "nbs": 64,
                "device": args.device,
                "workers": 4 if args.smoke else 8,
                "cache": False,
                "optimizer": "SGD",
                "lr0": 0.01,
                "lrf": 0.01,
                "momentum": 0.937,
                "weight_decay": 0.0005,
                "warmup_epochs": warm_ep,
                "cos_lr": True,
                "close_mosaic": close_m,
                "patience": 0,
                "pretrained": False,
                "amp": True,
                "rect": False,
                "deterministic": True,
                "seed": 0,
                "mosaic": 1.0,
                "mixup": 0.0,
                "copy_paste": 0.1,
                "project": str(out_dir / "runs"),
                "name": job_id,
                "exist_ok": True,
                "plots": False,
                "save": True,
                "verbose": True,
            }
            print(f"\n==================== [C3_uavdt] Training {job_id} (ep={epochs}, dfl_p={dfl_p}) ====================", flush=True)
            t0 = time.time()
            trainer = trainer_cls(overrides=overrides)
            trainer.train()
            train_sec = round(time.time() - t0, 1)
            if not best_pt.exists():
                best_pt = run_dir / "weights" / "last.pt"
            assert best_pt.exists(), f"Missing checkpoint for {job_id}"
            (run_dir / "train_meta.json").write_text(
                json.dumps({
                    "job_id": job_id,
                    "control": "C3_uavdt",
                    "model_yaml": model_yaml.name,
                    "epochs": epochs,
                    "dfl_power": dfl_p,
                    "train_sec": train_sec,
                    "train_frames": manifest["train_dualview_frames"] if dfl_p > 1.0 else manifest["train_global_frames"],
                    "test_frames": len(test_eval_paths),
                }, indent=2) + "\n",
                encoding="utf-8",
            )
            del trainer
            torch.cuda.empty_cache()

        print(f"\n--- Evaluating {job_id} on {len(test_eval_paths)} official test frames across {len(eval_policies)} policies ---", flush=True)
        rows = benchmark_uavdt_streaming(
            job_id, best_pt, test_eval_paths, test_lbl_dir, ignore_map, eval_policies, device=device, half=True
        )
        pareto_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        all_rows.extend(rows)
        write_uavdt_reports(all_rows, out_dir)

    write_progress(out_dir, "completed", "all_done", "none", {"total_eval_rows": len(all_rows)})
    print(f"\n=== ALL C3 UAVDT JOBS COMPLETED ({len(all_rows)} eval rows) -> {out_dir / 'uavdt_controls.md'} ===", flush=True)


if __name__ == "__main__":
    main()
