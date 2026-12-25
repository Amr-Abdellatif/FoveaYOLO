"""Unified Overnight Controls Suite for FoveaYOLO (Stages 1, 2, and 3 in sync).

Runs cleanly, sequentially, and resumability-first (checks finished outputs before each step):

  Stage 1 (~15 min): Small-Scale Pure-GPU FP16 & 4-Thread ONNX Runtime Edge CPU Latency
    - Benchmarks s_fovea_p3_dualview_s0 (11.14M, NO P2) and s_fovea_p2_dualview_s0 (10.64M, P2)
    - Deletes temp static ONNX files after timing to preserve disk space.

  Stage 2 (~3.7 hrs): Control C1 — Equal-GPU-Hour Native 1280x1280 Baseline (s_p2_native1280_eqhr)
    - Target wall-clock training budget = 13,217.4 s (exact train_sec of s_fovea_p2_dualview_s0).
    - Calibrates steady-state sec/epoch via 2-epoch warmup probe, computes exact eq_epochs for a
      full clean cosine LR schedule matching 13,217.4 s, trains, and evaluates all 7 policies.

  Stage 3 (~11-13 hrs): Control C2 — Cross-Architecture YOLO11s-P2 (Scratch + COCO-Pretrained)
    - Pair 3A (Scratch, 100-eq ep): y11s_p2_baseline_scratch_s0 vs. y11s_fovea_p2_dv_scratch_s0
    - Pair 3B (COCO yolo11s.pt transfer, 100-eq ep): y11s_p2_baseline_coco_s0 vs. y11s_fovea_p2_dv_coco_s0
    - Evaluates every completed checkpoint across all 7 policies and writes live CSV/MD tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from foveayolo.dfl import (  # noqa: E402
    Direction2Config,
    Direction2DetectionLoss,
    patch_model_dfl_bins,
)
from foveayolo.onnx_benchmark import (  # noqa: E402
    BENCH_POLICIES,
    export_static_onnx_variants,
    run_fast_gpu_policy,
    run_onnx_cpu_policy,
)
from foveayolo.gpu_engine import benchmark_model_pareto  # noqa: E402
from foveayolo.policies import POLICIES, load_gt_xyxy  # noqa: E402


TARGET_C1_TRAIN_SEC = 13217.4  # Exact verified wall-clock train_sec of s_fovea_p2_dualview_s0

PHASE_A_SMALL_MAP = {
    ("s_fovea_p3_dualview_s0", "global_640"): (36.80, 22.35),
    ("s_fovea_p3_dualview_s0", "fovea_self_k1_512"): (44.65, 27.02),
    ("s_fovea_p3_dualview_s0", "fovea_self_k2_480"): (46.19, 28.07),
    ("s_fovea_p3_dualview_s0", "fovea_self_k2_640"): (48.92, 29.92),
    ("s_fovea_p3_dualview_s0", "sahi_2x2_640"): (48.93, 30.03),
    ("s_fovea_p3_dualview_s0", "dense_1280"): (48.98, 30.26),
    ("s_fovea_p2_dualview_s0", "global_640"): (41.59, 25.56),
    ("s_fovea_p2_dualview_s0", "fovea_self_k1_512"): (48.15, 29.35),
    ("s_fovea_p2_dualview_s0", "fovea_self_k2_480"): (49.61, 30.37),
    ("s_fovea_p2_dualview_s0", "fovea_self_k2_640"): (51.01, 31.42),
    ("s_fovea_p2_dualview_s0", "sahi_2x2_640"): (51.30, 31.61),
    ("s_fovea_p2_dualview_s0", "dense_1280"): (50.72, 31.43),
}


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


def make_control_trainer_class(d2_cfg: Direction2Config, coco_pt: Optional[Path] = None):
    """DetectionTrainer subclass supporting Sub-Stride DFL + explicit deterministic COCO weight transfer.

    Keeps self.ema.ema a 100% stock picklable DetectionModel.
    """

    class _ControlTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if coco_pt is not None:
                src = YOLO(str(coco_pt)).model
                model.load(src)
                del src
                LOGGER.info(f"[Control:{d2_cfg.name}] Transferred COCO weights from {coco_pt.name}")
            bins = patch_model_dfl_bins(model, d2_cfg)
            LOGGER.info(
                f"[Control:{d2_cfg.name}] dfl_power={d2_cfg.dfl_power}, "
                f"coco={coco_pt.name if coco_pt else 'scratch'}, bins[:5]={[round(float(v), 3) for v in bins[:5]]}"
            )
            return model

        def _setup_train(self, world_size):
            super()._setup_train(world_size)
            raw_model = self.model.module if hasattr(self.model, "module") else self.model
            raw_model.criterion = Direction2DetectionLoss(raw_model, cfg=d2_cfg)

    return _ControlTrainer


def run_preflight(v8s_p2_yaml: Path, y11s_p2_yaml: Path, coco_pt: Path, device: torch.device) -> dict:
    """Verify VRAM + finite grads for Native-1280 YOLOv8s-P2 and YOLO11s-P2 (scratch + COCO)."""
    from types import SimpleNamespace

    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)

    report: Dict[str, dict] = {}
    cases = [
        ("v8s_p2_1280_bs8", v8s_p2_yaml, 1280, 8, 1.0, None),
        ("v8s_p2_1280_bs4", v8s_p2_yaml, 1280, 4, 1.0, None),
        ("y11s_p2_640_bs16_p18", y11s_p2_yaml, 640, 16, 1.8, coco_pt),
    ]
    for name, ypath, imgsz, bs, dfl_p, c_pt in cases:
        try:
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.empty_cache()
            m = DetectionModel(str(ypath), ch=3, nc=10, verbose=False).to(device)
            transferred = 0
            if c_pt is not None:
                src = YOLO(str(c_pt)).model
                csd = src.float().state_dict()
                msd = m.state_dict()
                match = {k: v for k, v in csd.items() if k in msd and msd[k].shape == v.shape}
                transferred = len(match)
                m.load(src)
                del src
            m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
            d2_cfg = Direction2Config(name=name, dfl_power=dfl_p)
            patch_model_dfl_bins(m, d2_cfg)
            criterion = Direction2DetectionLoss(m, cfg=d2_cfg)

            imgs = torch.randn(bs, 3, imgsz, imgsz, device=device)
            n_obj = 150
            b_idx = torch.arange(bs, device=device).repeat_interleave(n_obj).float()
            cls_t = torch.randint(0, 10, (bs * n_obj,), device=device).float()
            cx = torch.rand(bs * n_obj, device=device) * 0.9 + 0.05
            cy = torch.rand(bs * n_obj, device=device) * 0.9 + 0.05
            bw = torch.rand(bs * n_obj, device=device) * 0.04 + 0.004
            bh = torch.rand(bs * n_obj, device=device) * 0.04 + 0.004
            batch_dict = {"batch_idx": b_idx, "cls": cls_t, "bboxes": torch.stack([cx, cy, bw, bh], dim=1)}

            m.train()
            m.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=True):
                preds = m(imgs)
                loss_vec, loss_items = criterion(preds, batch_dict)
                total = loss_vec.sum()
            total.backward()
            assert torch.isfinite(total).item(), f"Non-finite loss in {name}"
            peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            report[name] = {
                "ok": True,
                "params": int(sum(p.numel() for p in m.parameters())),
                "peak_alloc_GiB": peak_gb,
                "coco_transferred_tensors": transferred,
                "loss_items": [round(float(x), 4) for x in loss_items.tolist()],
            }
            del m, criterion, imgs, preds, loss_vec, total
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            report[name] = {"ok": False, "error": "CUDA OOM"}
            torch.cuda.empty_cache()
    return report


def run_stage1_small_latency(
    val_images: Path,
    p3_ckpt: Path,
    p2_ckpt: Path,
    out_dir: Path,
    device: torch.device,
    cpu_threads: int = 4,
    smoke: bool = False,
) -> None:
    """Stage 1: Small-scale Pure-GPU FP16 & 4-Thread ONNX Runtime CPU benchmark."""
    import onnxruntime as ort

    s1_dir = out_dir / "stage1_small_latency"
    s1_dir.mkdir(parents=True, exist_ok=True)
    csv_path = s1_dir / "small_gpu_and_onnx_cpu_latency.csv"
    if csv_path.exists() and not smoke:
        print(f"[SKIP STAGE 1] Already completed -> {csv_path}", flush=True)
        return

    write_progress(out_dir, "running", "stage1_small_latency", "small_gpu_and_onnx_cpu")
    gpu_n = 12 if smoke else 100
    cpu_n = 6 if smoke else 30
    gpu_warm = 4 if smoke else 20
    cpu_warm = 2 if smoke else 5
    policies = [BENCH_POLICIES[0], BENCH_POLICIES[3], BENCH_POLICIES[5]] if smoke else BENCH_POLICIES
    shapes = [(1, 640), (2, 640), (1, 1280)] if smoke else [(1, 640), (1, 512), (2, 480), (2, 640), (4, 640), (1, 1280)]

    img_paths = sorted(val_images.glob("*.jpg"))[: max(gpu_n, cpu_n, 25)]
    images_bgr = [cv2.imread(str(p)) for p in img_paths]
    print(f"\n=== STAGE 1: Small-Scale GPU FP16 + {cpu_threads}T ONNX CPU Latency ({len(images_bgr)} imgs) ===", flush=True)

    rows = []
    for label, ckpt in [("s_fovea_p3_dualview_s0", p3_ckpt), ("s_fovea_p2_dualview_s0", p2_ckpt)]:
        print(f"\n--- Benchmarking {label} ({ckpt.name}) ---", flush=True)
        yolo = YOLO(str(ckpt))
        nn_model = yolo.model.fuse().to(device).half().eval()
        gpu_tensors = [
            (torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(device).half() / 255.0)
            for im in images_bgr[:gpu_n]
        ]
        gpu_ms_map: Dict[str, float] = {}
        for pol in policies:
            for t_im in gpu_tensors[:gpu_warm]:
                _ = run_fast_gpu_policy(nn_model, t_im, pol, conf_thres=0.25)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for t_im in gpu_tensors:
                _ = run_fast_gpu_policy(nn_model, t_im, pol, conf_thres=0.25)
            torch.cuda.synchronize(device)
            ms = 1000.0 * (time.perf_counter() - t0) / len(gpu_tensors)
            gpu_ms_map[pol.name] = ms
            print(f"  [GPU FP16] {label:24s} | {pol.name:18s} -> {ms:6.2f} ms ({1000.0/ms:5.1f} FPS)", flush=True)
        del nn_model, gpu_tensors, yolo
        torch.cuda.empty_cache()

        onnx_dir = s1_dir / "tmp_onnx" / label
        onnx_paths = export_static_onnx_variants(ckpt, onnx_dir, shapes)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = cpu_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sessions = {
            shp: ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            for shp, path in onnx_paths.items()
        }
        cpu_imgs = images_bgr[:cpu_n]
        for pol in policies:
            for im in cpu_imgs[:cpu_warm]:
                _ = run_onnx_cpu_policy(sessions, im, pol, conf_thres=0.25)
            t0 = time.perf_counter()
            for im in cpu_imgs:
                _ = run_onnx_cpu_policy(sessions, im, pol, conf_thres=0.25)
            cpu_ms = 1000.0 * (time.perf_counter() - t0) / len(cpu_imgs)
            gpu_ms = gpu_ms_map[pol.name]
            m50, m95 = PHASE_A_SMALL_MAP.get((label, pol.name), (0.0, 0.0))
            print(f"  [CPU {cpu_threads}T ] {label:24s} | {pol.name:18s} -> {cpu_ms:7.2f} ms ({1000.0/cpu_ms:5.2f} FPS)", flush=True)
            rows.append({
                "model": label,
                "policy": pol.name,
                "mAP50": m50,
                "mAP50_95": m95,
                "gpu_fast_ms": round(gpu_ms, 2),
                "gpu_fast_fps": round(1000.0 / gpu_ms, 1),
                "onnx_cpu_ms": round(cpu_ms, 2),
                "onnx_cpu_fps": round(1000.0 / cpu_ms, 2),
                "cpu_threads": cpu_threads,
            })
        del sessions
        # Clean up large temporary Small ONNX files immediately to preserve disk
        shutil.rmtree(onnx_dir, ignore_errors=True)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    p2_1280_cpu = next((r["onnx_cpu_ms"] for r in rows if r["model"] == "s_fovea_p2_dualview_s0" and r["policy"] == "dense_1280"), 1.0)
    md = [
        f"# Small-Scale Pure-GPU FP16 & ONNX Runtime CPU ({cpu_threads}-Thread Edge Profile) Latency Benchmark",
        f"*CPU: {platform.processor() or 'Xeon E5-2682 v4'} ({cpu_threads} threads) | GPU: RTX 2080 Ti FP16*",
        "",
        "| Model | Policy | mAP50 (%) | mAP50–95 (%) | Fast GPU ms (FPS) | ONNX CPU 4T ms (FPS) | Speedup vs `P2@1280` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        sp = p2_1280_cpu / max(r["onnx_cpu_ms"], 1e-6)
        md.append(
            f"| `{r['model']}` | `{r['policy']}` | {r['mAP50']:.2f} | {r['mAP50_95']:.2f} "
            f"| {r['gpu_fast_ms']:.2f} ({r['gpu_fast_fps']:.1f}) | {r['onnx_cpu_ms']:.2f} ({r['onnx_cpu_fps']:.2f}) | {sp:.2f}x |"
        )
    (s1_dir / "small_gpu_and_onnx_cpu_latency.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)


def write_controls_reports(all_rows: List[dict], out_dir: Path) -> None:
    if not all_rows:
        return
    csv_path = out_dir / "overnight_controls.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    md = [
        "# Overnight External-Validity Controls (C1 Native-1280 & C2 YOLO11s-P2 Scratch/COCO)",
        "",
        "| Control | Job ID | Policy | Crops | mAP50 (%) | mAP75 (%) | mAP50–95 (%) | `<10px` R50 | `10–20px` R50 | Tiny Cov (%) | GPU ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md.append(
            f"| `{r['control']}` | `{r['model']}` | `{r['policy']}` | {r['crops']} "
            f"| {r['mAP50']:.2f} | {r['mAP75']:.2f} | {r['mAP50_95']:.2f} "
            f"| {r['r50_lt10']:.2f} | {r['r50_10_20']:.2f} | {r['tiny_cov_pct']:.1f} | {r['gpu_ms']:.2f} |"
        )
    (out_dir / "overnight_controls.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def train_and_eval_job(
    job_id: str,
    control: str,
    model_yaml: Path,
    data_yaml: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    dfl_power: float,
    coco_pt: Optional[Path],
    warmup_epochs: float,
    close_mosaic: int,
    cache_val,
    workers: int,
    device_str: str,
    device: torch.device,
    val_records,
    eval_policies,
    out_dir: Path,
    smoke: bool = False,
) -> List[dict]:
    run_dir = out_dir / "runs" / job_id
    best_pt = run_dir / "weights" / "best.pt"
    pareto_json = run_dir / "pareto_eval.json"

    if pareto_json.exists() and best_pt.exists() and not smoke:
        print(f"\n[SKIP COMPLETED] {job_id} -> {pareto_json}", flush=True)
        return json.loads(pareto_json.read_text(encoding="utf-8"))

    write_progress(out_dir, "running", control, job_id, {"epochs": epochs, "imgsz": imgsz, "batch": batch, "dfl_power": dfl_power})
    if not best_pt.exists() or smoke:
        d2_cfg = Direction2Config(name=job_id, dfl_power=dfl_power)
        trainer_cls = make_control_trainer_class(d2_cfg, coco_pt=coco_pt)
        overrides = {
            "model": str(model_yaml),
            "data": str(data_yaml),
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "nbs": 64,
            "device": device_str,
            "workers": 4 if smoke else workers,
            "cache": False if smoke else cache_val,
            "optimizer": "SGD",
            "lr0": 0.01,
            "lrf": 0.01,
            "momentum": 0.937,
            "weight_decay": 0.0005,
            "warmup_epochs": warmup_epochs,
            "cos_lr": True,
            "close_mosaic": close_mosaic,
            "patience": 0,
            "pretrained": False,  # COCO transfer handled explicitly inside _ControlTrainer.get_model()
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
        print(
            f"\n==================== [{control}] Training {job_id} "
            f"(imgsz={imgsz}, bs={batch}, ep={epochs}, dfl_p={dfl_power}, coco={coco_pt.name if coco_pt else 'scratch'}) ====================",
            flush=True,
        )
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
                "control": control,
                "model_yaml": model_yaml.name,
                "imgsz": imgsz,
                "batch": batch,
                "epochs": epochs,
                "dfl_power": dfl_power,
                "coco": coco_pt.name if coco_pt else None,
                "train_sec": train_sec,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        del trainer
        torch.cuda.empty_cache()

    print(f"\n--- Evaluating {job_id} across {len(eval_policies)} policies ---", flush=True)
    rows = benchmark_model_pareto(job_id, best_pt, val_records, eval_policies, device=device, half=True)
    for r in rows:
        r["control"] = control
    pareto_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    torch.cuda.empty_cache()
    return rows


def calibrate_native1280_epochs(
    model_yaml: Path,
    data_yaml: Path,
    batch: int,
    device_str: str,
    out_dir: Path,
    target_sec: float = TARGET_C1_TRAIN_SEC,
) -> dict:
    """Measure exact steady-state sec/epoch at imgsz=1280 via a clean 2-epoch calibration."""
    cal_file = out_dir / "c1_calibration.json"
    if cal_file.exists():
        return json.loads(cal_file.read_text(encoding="utf-8"))

    write_progress(out_dir, "running", "C1_native1280", "calibrating_1280_sec_per_epoch")
    cal_dir = out_dir / "runs" / "_tmp_cal_1280"
    d2_cfg = Direction2Config(name="cal_1280", dfl_power=1.0)
    trainer_cls = make_control_trainer_class(d2_cfg, coco_pt=None)
    overrides = {
        "model": str(model_yaml),
        "data": str(data_yaml),
        "epochs": 2,
        "imgsz": 1280,
        "batch": batch,
        "nbs": 64,
        "device": device_str,
        "workers": 8,
        "cache": False,
        "optimizer": "SGD",
        "lr0": 0.01,
        "lrf": 0.01,
        "cos_lr": True,
        "close_mosaic": 0,
        "patience": 0,
        "pretrained": False,
        "amp": True,
        "rect": False,
        "deterministic": True,
        "seed": 0,
        "project": str(out_dir / "runs"),
        "name": "_tmp_cal_1280",
        "exist_ok": True,
        "plots": False,
        "save": False,
        "verbose": True,
    }
    print(f"\n=== Calibrating native 1280x1280 (batch={batch}) sec/epoch for equal-GPU-hour budget ({target_sec:.1f}s) ===", flush=True)
    t0 = time.time()
    trainer = trainer_cls(overrides=overrides)
    trainer.train()
    total_2ep_sec = time.time() - t0
    del trainer
    torch.cuda.empty_cache()

    # Read exact epoch-2 duration from results.csv if available, else total/2
    sec_per_ep = total_2ep_sec / 2.0
    res_csv = cal_dir / "results.csv"
    if res_csv.exists():
        lines = [ln.strip() for ln in res_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) >= 3:
            headers = [h.strip() for h in lines[0].split(",")]
            if "time" in headers:
                t_idx = headers.index("time")
                t1 = float(lines[1].split(",")[t_idx])
                t2 = float(lines[2].split(",")[t_idx])
                if t2 > t1 > 0:
                    sec_per_ep = t2 - t1
    shutil.rmtree(cal_dir, ignore_errors=True)

    eq_epochs = max(12, min(50, int(round(target_sec / max(sec_per_ep, 10.0)))))
    cal = {
        "target_sec": target_sec,
        "batch": batch,
        "total_2ep_sec": round(total_2ep_sec, 1),
        "steady_sec_per_epoch": round(sec_per_ep, 1),
        "eq_epochs": eq_epochs,
        "projected_train_sec": round(eq_epochs * sec_per_ep, 1),
    }
    cal_file.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    print("C1 Calibration:", json.dumps(cal, indent=2), flush=True)
    return cal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-data", type=Path, required=True)
    parser.add_argument("--dualview-data", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--full-scale-dir", type=Path, default=Path("outputs/visdrone_full_scale"))
    parser.add_argument("--output", type=Path, default=Path("outputs/controls_c1_c2"))
    parser.add_argument("--global-epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() and torch.cuda.is_available() else "cpu")
    cfg_dir = REPO_ROOT / "configs"

    v8s_p2_yaml = cfg_dir / "yolov8s_p2_visdrone.yaml"
    y11s_p2_yaml = cfg_dir / "yolo11s_p2_visdrone.yaml"
    coco_pt = out_dir / "yolo11s.pt"
    if not coco_pt.exists():
        print("Downloading official COCO yolo11s.pt directly on GPU server...", flush=True)
        _ = YOLO(str(coco_pt))
    assert coco_pt.exists(), f"Missing {coco_pt}"

    print("=== Running Overnight Controls GPU Preflight ===", flush=True)
    pf = run_preflight(v8s_p2_yaml, y11s_p2_yaml, coco_pt, device)
    (out_dir / "preflight.json").write_text(json.dumps(pf, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pf, indent=2), flush=True)
    assert pf["y11s_p2_640_bs16_p18"]["ok"], "YOLO11s-P2 preflight failed!"
    c1_batch = 8 if (pf["v8s_p2_1280_bs8"].get("ok") and pf["v8s_p2_1280_bs8"]["peak_alloc_GiB"] < 15.5) else 4
    assert pf[f"v8s_p2_1280_bs{c1_batch}"]["ok"], "Native-1280 preflight failed!"
    print(f"Selected safe Native-1280 batch size: {c1_batch} (nbs=64)", flush=True)
    if args.preflight_only:
        return

    # Stage 1: Small-Scale 4T ONNX CPU & GPU FP16 Latency (~15 min)
    p3_ckpt = args.full_scale_dir / "runs" / "s_fovea_p3_dualview_s0" / "weights" / "best.pt"
    p2_ckpt = args.full_scale_dir / "runs" / "s_fovea_p2_dualview_s0" / "weights" / "best.pt"
    run_stage1_small_latency(args.val_images, p3_ckpt, p2_ckpt, out_dir, device=device, cpu_threads=4, smoke=args.smoke)

    # Preload val images once for Stage 2 & Stage 3 evaluations
    img_paths = sorted(args.val_images.glob("*.jpg"))
    if args.smoke:
        img_paths = img_paths[:24]
    labels_dir = args.val_images.parent / "labels"
    val_records = []
    for p in img_paths:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gt_b, gt_c = load_gt_xyxy(labels_dir / f"{p.stem}.txt", w, h)
        val_records.append((im, gt_b, gt_c))
    eval_policies = [POLICIES[0], POLICIES[3], POLICIES[6]] if args.smoke else POLICIES
    all_rows: List[dict] = []

    # Stage 2: Control C1 — Equal-GPU-Hour Native 1280x1280 Baseline
    if args.smoke:
        c1_epochs = 1
        c1_warm, c1_cm = 0.5, 0
    else:
        cal = calibrate_native1280_epochs(v8s_p2_yaml, args.global_data, c1_batch, args.device, out_dir)
        c1_epochs = cal["eq_epochs"]
        c1_warm = round(min(3.0, c1_epochs * 0.1), 2)
        c1_cm = max(2, c1_epochs // 10)

    c1_rows = train_and_eval_job(
        job_id="s_p2_native1280_eqhr_s0",
        control="C1_native1280",
        model_yaml=v8s_p2_yaml,
        data_yaml=args.global_data,
        epochs=c1_epochs,
        imgsz=1280,
        batch=c1_batch,
        dfl_power=1.0,
        coco_pt=None,
        warmup_epochs=c1_warm,
        close_mosaic=c1_cm,
        cache_val=False,  # avoid 31+ GB RAM spike at 1280px
        workers=args.workers,
        device_str=args.device,
        device=device,
        val_records=val_records,
        eval_policies=eval_policies,
        out_dir=out_dir,
        smoke=args.smoke,
    )
    all_rows.extend(c1_rows)
    write_controls_reports(all_rows, out_dir)

    # Stage 3: Control C2 — Cross-Architecture YOLO11s-P2 (Scratch pair + COCO pair)
    g_ep = 1 if args.smoke else args.global_epochs
    dv_ep = 1 if args.smoke else max(1, args.global_epochs // 2)
    g_warm = 0.5 if args.smoke else 3.0
    dv_warm = 0.5 if args.smoke else 1.5
    g_cm = 0 if args.smoke else 10
    dv_cm = 0 if args.smoke else 5

    c2_jobs = [
        ("y11s_p2_baseline_scratch_s0", "C2_yolo11s_scratch", args.global_data, g_ep, 1.0, None, g_warm, g_cm),
        ("y11s_fovea_p2_dv_scratch_s0", "C2_yolo11s_scratch", args.dualview_data, dv_ep, 1.8, None, dv_warm, dv_cm),
        ("y11s_p2_baseline_coco_s0", "C2_yolo11s_coco", args.global_data, g_ep, 1.0, coco_pt, g_warm, g_cm),
        ("y11s_fovea_p2_dv_coco_s0", "C2_yolo11s_coco", args.dualview_data, dv_ep, 1.8, coco_pt, dv_warm, dv_cm),
    ]
    if args.smoke:
        c2_jobs = [c2_jobs[3]]  # smoke test COCO-pretrained + Sub-Stride DFL + Dual-View end-to-end!

    for jid, ctrl, d_yaml, ep, dfl_p, c_pt, warm, cm in c2_jobs:
        rows = train_and_eval_job(
            job_id=jid,
            control=ctrl,
            model_yaml=y11s_p2_yaml,
            data_yaml=d_yaml,
            epochs=ep,
            imgsz=640,
            batch=16,
            dfl_power=dfl_p,
            coco_pt=c_pt,
            warmup_epochs=warm,
            close_mosaic=cm,
            cache_val="ram",
            workers=args.workers,
            device_str=args.device,
            device=device,
            val_records=val_records,
            eval_policies=eval_policies,
            out_dir=out_dir,
            smoke=args.smoke,
        )
        all_rows.extend(rows)
        write_controls_reports(all_rows, out_dir)

    write_progress(out_dir, "completed", "all_done", "none", {"total_eval_rows": len(all_rows)})
    print("\n=== ALL OVERNIGHT CONTROLS COMPLETE ===", flush=True)
    print((out_dir / "overnight_controls.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
