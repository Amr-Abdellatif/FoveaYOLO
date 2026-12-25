"""Build the Dual-View (Global + Native-HD Fovea Crops) VisDrone training dataset on the GPU server.

For every training image (6,471 total):
  - Keeps the original full-resolution global image (via path list, zero image duplication).
  - Extracts 1 dense tiny-object native-HD crop (crop_frac=0.45, chosen from GT tiny-object density
    on the TRAINING split only!) and writes its cleanly clipped YOLO label (retaining boxes with
    >=40% area inside the crop).

Training for 15 epochs on 12,942 dual-view samples equals the EXACT same 194,130 image views /
optimizer steps as 30 epochs on the 6,471 global images — zero unfair extra compute or data!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from foveayolo.core import build_oracle_density, select_topk_windows_from_grid

NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def load_yolo_labels(label_path: Path, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    boxes, classes = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        classes.append(c)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=np.int64)


def process_one_image(args_tuple):
    img_path, labels_dir, out_img_dir, out_lbl_dir, crop_frac, min_vis = args_tuple
    out_img = out_img_dir / f"{img_path.stem}_fovea0.jpg"
    out_lbl = out_lbl_dir / f"{img_path.stem}_fovea0.txt"
    if out_img.exists() and out_lbl.exists():
        return str(out_img), 1

    im = cv2.imread(str(img_path))
    if im is None:
        return None, 0
    h, w = im.shape[:2]
    gt_b, gt_c = load_yolo_labels(labels_dir / f"{img_path.stem}.txt", w, h)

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
            wn = nw[idx] / cw
            hn = nh[idx] / ch
            lines.append(f"{int(gt_c[idx])} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

    out_lbl.write_text("".join(lines), encoding="utf-8")
    return str(out_img), len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visdrone-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--crop-frac", type=float, default=0.45)
    parser.add_argument("--min-vis", type=float, default=0.40)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    vroot = args.visdrone_root.resolve()
    out_root = args.out_root.resolve()
    crop_img_dir = out_root / "crops" / "images"
    crop_lbl_dir = out_root / "crops" / "labels"
    crop_img_dir.mkdir(parents=True, exist_ok=True)
    crop_lbl_dir.mkdir(parents=True, exist_ok=True)

    train_imgs = sorted((vroot / "VisDrone2019-DET-train" / "images").glob("*.jpg"))
    train_lbls = vroot / "VisDrone2019-DET-train" / "labels"
    print(f"Generating {len(train_imgs)} native-HD fovea crops (crop_frac={args.crop_frac})...", flush=True)

    tasks = [(p, train_lbls, crop_img_dir, crop_lbl_dir, args.crop_frac, args.min_vis) for p in train_imgs]
    crop_paths = []
    total_crop_objs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (cp, n_obj) in enumerate(pool.map(process_one_image, tasks), 1):
            if cp is not None:
                crop_paths.append(cp)
                total_crop_objs += n_obj
            if i % 1000 == 0 or i == len(tasks):
                print(f"  Processed {i}/{len(tasks)} crops...", flush=True)

    # Interleave global + fovea crops cleanly in dualview_train.txt
    dual_lines = []
    for gp, cp in zip(train_imgs, crop_paths):
        dual_lines.append(str(gp))
        dual_lines.append(str(cp))
    dual_txt = out_root / "dualview_train.txt"
    dual_txt.write_text("\n".join(dual_lines) + "\n", encoding="utf-8")

    # Smoke dual-view list (64 global + 64 crops = 128 images)
    smoke_txt = out_root / "smoke_dualview_train.txt"
    smoke_txt.write_text("\n".join(dual_lines[:128]) + "\n", encoding="utf-8")

    val_imgs_dir = vroot / "VisDrone2019-DET-val" / "images"
    yaml_lines = [
        f"path: {out_root}",
        f"train: {dual_txt}",
        f"val: {val_imgs_dir}",
        "nc: 10",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(NAMES)]
    (out_root / "dualview_dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    smoke_val_txt = vroot / "smoke_val.txt"
    smoke_yaml_lines = [
        f"path: {out_root}",
        f"train: {smoke_txt}",
        f"val: {smoke_val_txt}",
        "nc: 10",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(NAMES)]
    (out_root / "smoke_dualview_dataset.yaml").write_text("\n".join(smoke_yaml_lines) + "\n", encoding="utf-8")

    summary = {
        "global_train_images": len(train_imgs),
        "fovea_crop_images": len(crop_paths),
        "total_dualview_images": len(dual_lines),
        "total_crop_objects": total_crop_objs,
        "crop_frac": args.crop_frac,
        "min_vis": args.min_vis,
    }
    (out_root / "dualview_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
