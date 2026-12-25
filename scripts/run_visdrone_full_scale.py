"""Publication-Grade Full-Scale FoveaYOLO Experiment Queue (VisDrone2019-DET).

Strictly matched step-budget control:
  - Global models   : 100 epochs x  6,471 images = 647,100 image views (warmup=3.0 ep, close_mosaic=10 ep)
  - Dual-View models:  50 epochs x 12,942 images = 647,100 image views (warmup=1.5 ep, close_mosaic= 5 ep)
  -> Exact same optimizer steps, exact same warmup steps, exact same mosaic-free tail steps!

Priority Order (resumable after every completed model; evaluates & writes CSV/MD after EVERY run!):
  Phase A — Primary Small-Scale Benchmark (YOLOv8s, 100-eq epochs, seed 0, batch 16, nbs 64):
    1. s_p3_baseline_s0          : Plain YOLOv8s (P3-P5, NO P2), 100 ep global
    2. s_fovea_p3_dualview_s0    : Plain YOLOv8s (P3-P5, NO P2) + Sub-Stride DFL (p=1.8) + 50 ep Dual-View
    3. s_p2_baseline_s0          : Standard YOLOv8s-P2, 100 ep global
    4. s_fovea_p2_dualview_s0    : YOLOv8s-P2 + Sub-Stride DFL (p=1.8) + 50 ep Dual-View
    5. s_fovea_p2_unifdfl_s0     : YOLOv8s-P2 + Uniform DFL (p=1.0) + 50 ep Dual-View (clean DFL ablation!)

  Phase B — Multi-Seed Statistical Rigor on Nano (YOLOv8n, 100-eq epochs, seeds {0, 1, 2}, batch 32, nbs 64):
    Interleaved by seed (all 4 models at seed 0 -> seed 1 -> seed 2):
    - n_p3_baseline, n_fovea_p3_dualview, n_p2_baseline, n_fovea_p2_dualview
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from ultralytics.nn.tasks import DetectionModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from foveayolo.dfl import Direction2Config, make_direction2_trainer_class, Direction2DetectionLoss, patch_model_dfl_bins  # noqa: E402
from foveayolo.gpu_engine import benchmark_model_pareto  # noqa: E402
from foveayolo.policies import POLICIES, load_gt_xyxy  # noqa: E402


@dataclass(frozen=True)
class FullScaleJob:
    job_id: str
    phase: str          # "A_small" or "B_nano_multiseed"
    family: str         # e.g., "s_fovea_p2_dualview", "n_p3_baseline"
    scale: str          # "s" or "n"
    arch: str           # "p3" or "p2"
    dataset_mode: str   # "global" or "dualview"
    dfl_power: float
    seed: int
    epochs: int
    warmup_epochs: float
    close_mosaic: int
    batch: int


def build_queue(global_ep: int = 100) -> List[FullScaleJob]:
    dv_ep = max(1, global_ep // 2)
    g_warm = 3.0 if global_ep >= 10 else 1.0
    dv_warm = g_warm * 0.5
    g_cm = max(1, global_ep // 10) if global_ep >= 10 else 0
    dv_cm = max(1, dv_ep // 10) if dv_ep >= 5 else 0

    jobs: List[FullScaleJob] = [
        # Phase A: Primary Small-Scale Benchmark (YOLOv8s, seed 0)
        FullScaleJob("s_p3_baseline_s0", "A_small", "s_p3_baseline", "s", "p3", "global", 1.0, 0, global_ep, g_warm, g_cm, 16),
        FullScaleJob("s_fovea_p3_dualview_s0", "A_small", "s_fovea_p3_dualview", "s", "p3", "dualview", 1.8, 0, dv_ep, dv_warm, dv_cm, 16),
        FullScaleJob("s_p2_baseline_s0", "A_small", "s_p2_baseline", "s", "p2", "global", 1.0, 0, global_ep, g_warm, g_cm, 16),
        FullScaleJob("s_fovea_p2_dualview_s0", "A_small", "s_fovea_p2_dualview", "s", "p2", "dualview", 1.8, 0, dv_ep, dv_warm, dv_cm, 16),
        FullScaleJob("s_fovea_p2_unifdfl_s0", "A_small", "s_fovea_p2_unifdfl", "s", "p2", "dualview", 1.0, 0, dv_ep, dv_warm, dv_cm, 16),
    ]

    # Phase B: Multi-Seed Nano Benchmark (seeds 0, 1, 2 interleaved cleanly)
    for seed in (0, 1, 2):
        jobs.extend([
            FullScaleJob(f"n_p3_baseline_s{seed}", "B_nano_multiseed", "n_p3_baseline", "n", "p3", "global", 1.0, seed, global_ep, g_warm, g_cm, 32),
            FullScaleJob(f"n_fovea_p3_dualview_s{seed}", "B_nano_multiseed", "n_fovea_p3_dualview", "n", "p3", "dualview", 1.8, seed, dv_ep, dv_warm, dv_cm, 32),
            FullScaleJob(f"n_p2_baseline_s{seed}", "B_nano_multiseed", "n_p2_baseline", "n", "p2", "global", 1.0, seed, global_ep, g_warm, g_cm, 32),
            FullScaleJob(f"n_fovea_p2_dualview_s{seed}", "B_nano_multiseed", "n_fovea_p2_dualview", "n", "p2", "dualview", 1.8, seed, dv_ep, dv_warm, dv_cm, 32),
        ])
    return jobs


def gpu_memory_preflight(yamls: Dict[tuple, Path], device: torch.device) -> dict:
    """Verify Small-scale P3 & P2 models fit cleanly in 22 GB VRAM on crowded VisDrone batches."""
    from types import SimpleNamespace

    report = {}
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
    for (scale, arch), ypath in yamls.items():
        batch = 16 if scale == "s" else 32
        d2_cfg = Direction2Config(name=f"preflight_{scale}_{arch}", dfl_power=1.8)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
        m = DetectionModel(str(ypath), ch=3, nc=10, verbose=False).to(device)
        m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        patch_model_dfl_bins(m, d2_cfg)
        criterion = Direction2DetectionLoss(m, cfg=d2_cfg)

        imgs = torch.randn(batch, 3, 640, 640, device=device)
        n_obj = 150  # crowded VisDrone mosaic image
        b_idx = torch.arange(batch, device=device).repeat_interleave(n_obj).float()
        cls_t = torch.randint(0, 10, (batch * n_obj,), device=device).float()
        cx = torch.rand(batch * n_obj, device=device) * 0.9 + 0.05
        cy = torch.rand(batch * n_obj, device=device) * 0.9 + 0.05
        bw = torch.rand(batch * n_obj, device=device) * 0.04 + 0.004
        bh = torch.rand(batch * n_obj, device=device) * 0.04 + 0.004
        batch_dict = {"batch_idx": b_idx, "cls": cls_t, "bboxes": torch.stack([cx, cy, bw, bh], dim=1)}

        m.train()
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=True):
            preds = m(imgs)
            loss_vec, loss_items = criterion(preds, batch_dict)
            total = loss_vec.sum()
        total.backward()
        assert torch.isfinite(total).item(), f"Non-finite loss in {scale}_{arch}"
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        params = int(sum(p.numel() for p in m.parameters()))
        report[f"{scale}_{arch}_bs{batch}"] = {
            "params": params,
            "peak_alloc_GiB": peak_gb,
            "loss_items": [round(float(x), 4) for x in loss_items.tolist()],
        }
        del m, criterion, imgs, preds, loss_vec, total
        torch.cuda.empty_cache()
    return report


def write_full_reports(all_rows: List[dict], out_dir: Path) -> None:
    if not all_rows:
        return
    csv_path = out_dir / "full_scale_pareto.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    md = [
        "# Full-Scale FoveaYOLO Publication Suite (100-Epoch Equivalent Budget, VisDrone2019-DET)",
        "",
        "## Individual Run Results",
        "",
        "| Phase | Job ID | Policy | Crops | mAP50 (%) | mAP75 (%) | mAP50–95 (%) | `<10px` R50 | `10–20px` R50 | Tiny Cov (%) | GPU ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md.append(
            f"| `{r['phase']}` | `{r['model']}` | `{r['policy']}` | {r['crops']} "
            f"| {r['mAP50']:.2f} | {r['mAP75']:.2f} | {r['mAP50_95']:.2f} "
            f"| {r['r50_lt10']:.2f} | {r['r50_10_20']:.2f} | {r['tiny_cov_pct']:.1f} | {r['gpu_ms']:.2f} |"
        )

    # Multi-seed aggregation for Phase B (mean +/- std)
    grouped: Dict[tuple, List[dict]] = {}
    for r in all_rows:
        if r["phase"] == "B_nano_multiseed":
            grouped.setdefault((r["family"], r["policy"]), []).append(r)
    if grouped:
        md.extend([
            "",
            "## Phase B Multi-Seed Summary (`mean ± std` across completed seeds)",
            "",
            "| Family | Policy | Seeds | mAP50 (%) | mAP75 (%) | mAP50–95 (%) | `<10px` R50 (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for (fam, pol), items in sorted(grouped.items()):
            n = len(items)
            m50 = np.array([x["mAP50"] for x in items])
            m75 = np.array([x["mAP75"] for x in items])
            m95 = np.array([x["mAP50_95"] for x in items])
            r10 = np.array([x["r50_lt10"] for x in items])
            fmt = lambda arr: f"{arr.mean():.2f} ± {arr.std(ddof=1):.2f}" if n > 1 else f"{arr.mean():.2f}"
            md.append(f"| `{fam}` | `{pol}` | {n} | {fmt(m50)} | {fmt(m75)} | {fmt(m95)} | {fmt(r10)} |")

    (out_dir / "full_scale_pareto.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-data", type=Path, required=True)
    parser.add_argument("--dualview-data", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/visdrone_full_scale"))
    parser.add_argument("--global-epochs", type=int, default=100)
    parser.add_argument("--phases", nargs="*", default=["A_small", "B_nano_multiseed"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=str, default="ram")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.device}" if args.device.isdigit() and torch.cuda.is_available() else "cpu")

    cfg_dir = REPO_ROOT / "configs"
    yamls = {
        ("s", "p3"): cfg_dir / "yolov8s_p3_visdrone.yaml",
        ("s", "p2"): cfg_dir / "yolov8s_p2_visdrone.yaml",
        ("n", "p3"): cfg_dir / "yolov8n_p3_visdrone.yaml",
        ("n", "p2"): cfg_dir / "yolov8n_p2_visdrone.yaml",
    }

    print("=== Running Small & Nano Crowded-Batch GPU Preflight ===", flush=True)
    pf = gpu_memory_preflight(yamls, device)
    (out_dir / "preflight.json").write_text(json.dumps(pf, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pf, indent=2), flush=True)
    if args.preflight_only:
        return

    jobs = [j for j in build_queue(global_ep=2 if args.smoke else args.global_epochs) if j.phase in args.phases]
    if args.smoke:
        jobs = [next(j for j in jobs if j.job_id == "s_fovea_p2_dualview_s0")]

    (out_dir / "plan.json").write_text(
        json.dumps({"global_epochs": args.global_epochs, "jobs": [asdict(j) for j in jobs]}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Preload val images once for fast evaluation right after each completed run
    img_paths = sorted(args.val_images.glob("*.jpg"))
    if args.smoke:
        img_paths = img_paths[:32]
    labels_dir = args.val_images.parent / "labels"
    val_records = []
    for p in img_paths:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gt_b, gt_c = load_gt_xyxy(labels_dir / f"{p.stem}.txt", w, h)
        val_records.append((im, gt_b, gt_c))

    eval_policies = [POLICIES[0], POLICIES[3]] if args.smoke else POLICIES
    all_rows: List[dict] = []

    for idx, job in enumerate(jobs, 1):
        run_dir = out_dir / "runs" / job.job_id
        best_pt = run_dir / "weights" / "best.pt"
        pareto_json = run_dir / "pareto_eval.json"

        (out_dir / "progress.json").write_text(
            json.dumps(
                {
                    "state": "running",
                    "current_job": job.job_id,
                    "phase": job.phase,
                    "completed_jobs": idx - 1,
                    "total_jobs": len(jobs),
                    "updated_unix": time.time(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        if pareto_json.exists() and best_pt.exists() and not args.smoke:
            print(f"\n[SKIP COMPLETED] {job.job_id} -> {pareto_json}", flush=True)
            rows = json.loads(pareto_json.read_text(encoding="utf-8"))
            all_rows.extend(rows)
            write_full_reports(all_rows, out_dir)
            continue

        if not best_pt.exists() or args.smoke:
            d2_cfg = Direction2Config(name=job.job_id, dfl_power=job.dfl_power)
            trainer_cls = make_direction2_trainer_class(d2_cfg, shared_init_state=None)
            data_yaml = args.global_data if job.dataset_mode == "global" else args.dualview_data
            cache_val = False if (args.smoke or args.cache == "false") else args.cache

            overrides = {
                "model": str(yamls[(job.scale, job.arch)]),
                "data": str(data_yaml),
                "epochs": job.epochs,
                "imgsz": 640,
                "batch": job.batch,
                "nbs": 64,
                "device": args.device,
                "workers": 4 if args.smoke else args.workers,
                "cache": cache_val,
                "optimizer": "SGD",
                "lr0": 0.01,
                "lrf": 0.01,
                "momentum": 0.937,
                "weight_decay": 0.0005,
                "warmup_epochs": job.warmup_epochs,
                "cos_lr": True,
                "close_mosaic": job.close_mosaic,
                "patience": 0,
                "pretrained": False,
                "amp": True,
                "rect": False,
                "deterministic": True,
                "seed": job.seed,
                "mosaic": 1.0,
                "mixup": 0.0,
                "copy_paste": 0.1,
                "project": str(out_dir / "runs"),
                "name": job.job_id,
                "exist_ok": True,
                "plots": False,
                "save": True,
                "verbose": True,
            }
            print(
                f"\n==================== [{idx}/{len(jobs)}] Training {job.job_id} "
                f"(scale={job.scale}, arch={job.arch}, mode={job.dataset_mode}, ep={job.epochs}, dfl_p={job.dfl_power}, seed={job.seed}) ====================",
                flush=True,
            )
            t0 = time.time()
            trainer = trainer_cls(overrides=overrides)
            trainer.train()
            train_sec = round(time.time() - t0, 1)
            if not best_pt.exists():
                best_pt = run_dir / "weights" / "last.pt"
            assert best_pt.exists(), f"Missing checkpoint for {job.job_id}"
            (run_dir / "train_meta.json").write_text(
                json.dumps({**asdict(job), "train_sec": train_sec}, indent=2) + "\n",
                encoding="utf-8",
            )
            # Free GPU cache before evaluation
            del trainer
            torch.cuda.empty_cache()

        print(f"\n--- Evaluating {job.job_id} across {len(eval_policies)} policies ---", flush=True)
        rows = benchmark_model_pareto(job.job_id, best_pt, val_records, eval_policies, device=device, half=True)
        for r in rows:
            r["phase"] = job.phase
            r["family"] = job.family
            r["seed"] = job.seed
        pareto_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        all_rows.extend(rows)
        write_full_reports(all_rows, out_dir)
        torch.cuda.empty_cache()

    (out_dir / "progress.json").write_text(
        json.dumps({"state": "completed", "completed_jobs": len(jobs), "total_jobs": len(jobs), "updated_unix": time.time()}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print("\n=== FULL-SCALE SUITE COMPLETE ===", flush=True)
    print((out_dir / "full_scale_pareto.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
