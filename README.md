# FoveaYOLO: Breaking the Resolution Ceiling in Aerial Small-Object Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Backbone-YOLOv8%20%7C%20YOLO11-007A7A.svg)](https://github.com/ultralytics/ultralytics)
[![DOI](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.25631210-1B365D.svg)](https://doi.org/10.5281/zenodo.25631210)

Official code, configuration files, and verified benchmark logs for:

> **FoveaYOLO: Breaking the Resolution Ceiling in Aerial Small-Object Detection via Matched-Compute Dual-View Training and Fixed-Budget Foveated Zoom**
> Amr O. Abdellatif, Noha Sakr, Amira Y. Haikal

<p align="center">
  <img src="assets/fig1_foveayolo_pipeline.png" alt="FoveaYOLO Pipeline on Real VisDrone2019-DET Drone Frame" width="100%"/>
</p>

---

## Why the Name *FoveaYOLO*?

In human vision, the ***fovea centralis*** is a tiny pit at the center of the retina packed with densely clustered cone photoreceptors. Instead of processing the entire visual field at maximum resolution, the human eye keeps a fast, low-cost wide peripheral view and snaps its high-resolution *fovea* only onto 1–2 informative clusters.

**FoveaYOLO** brings this exact principle to real-time aerial detectors with **zero extra backbone parameters**, **zero auxiliary proposal networks**, and **zero extra training compute**:
1. **Matched-Compute Dual-View Training:** Pairs each global frame with one crowded native-HD crop (from training labels only) and halves the epoch count — teaching wide and zoomed scales in the exact same number of image views and GPU memory.
2. **Zero-Cost Sub-Stride Non-Uniform DFL ($p=1.8$):** Concentrates the 16 bounding-box Distribution Focal Loss bins closer to zero (5 ruler ticks inside $[0, 2]$ instead of 3), delivering $2.5\times$ finer localization precision on tiny objects with **0 ms runtime overhead** and clean static ONNX export.
3. **Parameter-Free Fixed-Budget Foveated Zoom:** Reuses Pass-1 small and uncertain detections on a $32\times 32$ activity map, finds the top $K \in \{1, 2\}$ crowded native-HD windows in $O(1)$ time via an integral image, evaluates them in one static Pass-2 batch, and merges detections safely across views.

---

## Headline Verified Results

### 1. VisDrone2019-DET Validation (548 Images, Official 10-Class Protocol)

| Architecture / Setup | Params | Inference Mode | mAP50 (%) | mAP50–95 (%) | `<10px` R50 (%) | 4T x86 CPU Proxy (ms) | Speedup vs. Dense 1280 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n-P2` Baseline (100 ep, 3-seed) | 2.93M | Single-pass 640 | 33.64 ± 0.21 | 19.87 ± 0.10 | 29.74 | 106.75 | 4.55× |
| `YOLOv8n-P2` Dense 1280 (100 ep) | 2.93M | Single-pass 1280 | 43.04 ± 0.13 | 26.12 ± 0.20 | 57.26 | 485.75 | 1.00× |
| **FoveaYOLO-P3 Nano** (P2-free, 3-seed) | 3.01M | Fovea ($K=1$, 512) | **37.30 ± 0.27** | **21.96 ± 0.25** | 29.62 | **113.30** | **4.29×** |
| **FoveaYOLO-P3 Nano** (P2-free, 3-seed) | 3.01M | Fovea ($K=2$, 640) | **41.79 ± 0.23** | **24.78 ± 0.24** | 44.04 | **176.16** | **2.76×** |
| **FoveaYOLO-P2 Nano** (3-seed) | 2.93M | Fovea ($K=2$, 640) | **43.86 ± 0.09** | **26.24 ± 0.12** | **58.42** | **328.42** | **1.48×** |
| `YOLOv8s-P2` Baseline (100 ep, scratch) | 10.64M | Single-pass 640 | 40.70 | 24.71 | 35.59 | 214.31 | 4.79× |
| `YOLOv8s-P2` Equal-Time Native-1280 (C1) | 10.64M | Single-pass 1280 | 42.62 | 25.60 | 51.68 | 1,026.97 | 1.00× |
| **FoveaYOLO-P3 Small** (P2-free, scratch) | 11.14M | Fovea ($K=2$, 640) | **48.92** | **29.92** | 49.90 | **453.41** | **2.26×** |
| **FoveaYOLO-P2 Small** (scratch) | 10.64M | Fovea ($K=2$, 640) | **51.01** | **31.42** | **63.88** | **687.51** | **1.49×** |
| **FoveaYOLO-P2 Small** (scratch) | 10.64M | Single-pass 1280 | **50.72** | **31.43** | 61.19 | 1,026.97 | 13.8 ms (72.5 FPS GPU) |
| **FoveaYOLO `YOLO11s-P2`** (scratch, C2) | 9.56M | Fovea ($K=2$, 640) | **50.38** | **30.90** | 61.60 | — | +10.48 pp vs. baseline |
| **FoveaYOLO `YOLO11s-P2`** (COCO, C2) | **9.56M** | Fovea ($K=2$, 640) | **52.69** | **32.26** | **62.96** | — | Exact 100.0% Oracle parity |
| **FoveaYOLO `YOLO11s-P2`** (COCO, C2) | **9.56M** | Single-pass 1280 | **52.80** | **32.39** | 60.92 | — | Surpasses 76.2M Drone-YOLO(l) |

> **Hardware cross-check & stage breakdown:** Across two 4-thread x86 CPU proxies—Intel Xeon E5-2682 v4 (above) and a 35W consumer mobile **Intel Core i7-11370H** (`662.4 ms` for `P2` = **1.42×** faster and `474.5 ms` for `P3` = **1.98×** faster than `P2@1280` `941.7 ms`)—router + crop preparation accounts for only **2.9%–5.5%** of CPU latency (`1.79 ms` / `4.4%` on RTX 3060 GPU) and cross-view NMS takes **0.25–0.30 ms** (`0.04%–0.06%`).

<p align="center">
  <img src="assets/fig4_pareto_edge_cpu.png" alt="4-Thread x86 CPU Proxy Pareto Frontier (Nano and Small)" width="100%"/>
</p>

### 2. Held-Out VisDrone2019-DET-test-dev (1,610 Unseen Images, 75,102 GT Boxes, Zero Retuning)

| Model (Init / Params) | Inference Mode | mAP50 (%) | $\Delta$50 | mAP75 (%) | mAP50–95 (%) | `<10px` R50 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8s` Baseline (Scratch, 11.14M, no P2) | Single-pass 640 / 1280 | 27.57 / 34.52 | — / +6.95 | 16.45 / 20.23 | 15.99 / 19.93 | 5.05 / 28.15 |
| **FoveaYOLO-P3** (Scratch, no P2) | **Fovea ($K=2$, 640) / 1280** | **37.81 / 38.97** | **+10.24 / +11.40** | **21.85 / 23.27** | **21.68 / 22.82** | **25.62 / 29.38** |
| `YOLOv8s-P2` Baseline (Scratch, 10.64M) | Single-pass 640 / 1280 | 31.45 / 35.31 | — / +3.86 | 18.42 / 20.19 | 18.15 / 20.16 | 18.21 / 39.79 |
| **FoveaYOLO-P2** (Scratch, 10.64M) | **Fovea ($K=2$, 640) / 1280** | **39.55 / 40.33** | **+8.10 / +8.88** | **22.95 / 24.15** | **22.82 / 23.66** | **34.61 / 39.23** |
| `YOLO11s-P2` Baseline (COCO, 9.56M) | Single-pass 640 / 1280 | 32.88 / 38.63 | — / +5.75 | 19.46 / 22.13 | 19.07 / 22.11 | 18.14 / 38.39 |
| **FoveaYOLO-`YOLO11s-P2`** (COCO, 9.56M) | **Fovea ($K=2$, 640) / 1280** | **41.91 / 42.24** | **+9.03 / +9.36** | **24.26 / 25.01** | **24.00 / 24.61** | **33.98 / 38.30** |

### 3. Official Sequence-Disjoint UAVDT-DET (All 16,580 Test Frames, Zero Hyperparameter Retuning)

| Method | Backbone / Init | Extra Ops | AP50 (%) | AP75 (%) | AP (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| DMNet (CVPRW'20) | ResNet-50 (~41M, ImageNet) | Aux. density network | 24.6 | 16.3 | 14.7 |
| ClusDet (ICCV'19) | ResNet-50 (~41M, ImageNet) | Aux. cluster network | 26.5 | — | 13.7 |
| GLSAN (TIP'21) | ResNet-50 (~41M, ImageNet) | Aux. global-local net | 28.1 | 18.8 | 17.0 |
| CEASC (CVPR'23) | ResNet-18 (~19M, ImageNet) | Custom sparse CUDA conv | 30.9 | 17.8 | 17.1 |
| **FoveaYOLO-P2 (Ours)** | `YOLOv8s-P2` (10.64M, **Scratch 50 ep**) | **0 params, static ONNX** | **30.90** | **17.30** | **16.96** |
| **FoveaYOLO-P3 (Ours, no P2)** | `YOLOv8s` (11.14M, **Scratch 50 ep**) | **0 params, static ONNX** | **32.65** | **18.71** | **18.20** |

### 4. Multi-Scene Qualitative Comparisons & Explicit Failure Mode

<p align="center">
  <img src="assets/fig6_qualitative_and_failures.png" alt="Multi-Scene Qualitative Comparison and Row-4 Explicit Failure Analysis" width="100%"/>
</p>

---

## Repository Structure

```text
FoveaYOLO_release/
├── foveayolo/
│   ├── __init__.py          # Public API (FoveaPolicy, SubStrideDFL, router, fusion)
│   ├── core.py              # Self-guided density map, O(1) integral router, boundary-safe NMS
│   ├── dfl.py               # Zero-cost Sub-Stride Non-Uniform DFL (p=1.8) + Trainer hook
│   ├── policies.py          # Canonical 7 inference policies & size-stratified recall diagnostics
│   ├── gpu_engine.py        # GPU-resident batched evaluator (Ultralytics AP + pure inference ms)
│   └── onnx_benchmark.py    # Static ONNX export & 4-thread edge-CPU / FP16-GPU latency suite
├── configs/                 # All 7 unmodified Ultralytics YAML configs (v8n/v8s/y11s, P2 & P3)
├── scripts/
│   ├── demo_infer.py             # Minimal single-image FoveaYOLO inference + visual overlay
│   ├── build_dualview_dataset.py # Generates matched-compute Dual-View dataset (train split only)
│   ├── eval_policies.py          # Evaluates any checkpoint across all 7 policies
│   ├── run_visdrone_full_scale.py# Full 100-eq-ep VisDrone Small + 3-seed Nano suite (17 runs)
│   ├── run_controls_c1_c2.py     # Small ONNX latency + Control C1 (Native-1280) + C2 (YOLO11s-P2)
│   ├── run_uavdt_c3.py           # Control C3 (Official 30-train / 20-test sequence-disjoint UAVDT)
│   └── generate_paper_figures.py # Reproduces publication figures
├── results/                 # Verified CSV/JSON/MD tables (VisDrone val & test-dev, 10-class, sensitivity, timing, UAVDT)
├── assets/                  # High-res PNG previews of Figures 1, 4, and 6
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/Amr-Abdellatif/FoveaYOLO.git
cd FoveaYOLO
pip install -r requirements.txt
```

> Tested with Python 3.10+, PyTorch 2.x, `ultralytics==8.3.153`, OpenCV, and `onnxruntime`.

---

## Quickstart: Run FoveaYOLO Inference on Any HD Drone Frame

Download a pretrained checkpoint (e.g., `y11s_fovea_p2_dv_coco_s0_best.pt` or `s_fovea_p2_dualview_s0_best.pt`) from our [Zenodo DOI Archive](https://doi.org/10.5281/zenodo.25631210) and run:

```bash
python scripts/demo_infer.py \
  --weights weights/controls_c1_c2/y11s_fovea_p2_dv_coco_s0_best.pt \
  --source path/to/drone_hd_frame.jpg \
  --out fovea_result.jpg \
  --k 2 \
  --crop-imgsz 640
```

Newly rescued tiny objects (missed in Pass 1 and recovered by Pass 2) are highlighted in **red**, Pass-1 detections in **blue**, and the two selected native-HD foveated windows ($W_1, W_2$) in **gold**.

---

## Reproducing All Paper Benchmarks

### Step 1: Build the Matched-Compute VisDrone Dual-View Dataset
```bash
python scripts/build_dualview_dataset.py \
  --visdrone-root datasets/VisDrone \
  --out-dir datasets/VisDrone_dualview \
  --crop-frac 0.45
```

### Step 2: Train & Evaluate Full-Scale VisDrone Suite (Small + 3-Seed Nano)
```bash
python scripts/run_visdrone_full_scale.py \
  --global-data datasets/VisDrone/visdrone_global.yaml \
  --dualview-data datasets/VisDrone_dualview/visdrone_dualview.yaml \
  --val-images datasets/VisDrone/VisDrone2019-DET-val/images \
  --output outputs/visdrone_full_scale \
  --global-epochs 100
```

### Step 3: Run Controls C1 (Equal-Time Native-1280), C2 (`YOLO11s-P2`), and 4T ONNX CPU Benchmark
```bash
python scripts/run_controls_c1_c2.py \
  --global-data datasets/VisDrone/visdrone_global.yaml \
  --dualview-data datasets/VisDrone_dualview/visdrone_dualview.yaml \
  --val-images datasets/VisDrone/VisDrone2019-DET-val/images \
  --full-scale-dir outputs/visdrone_full_scale \
  --output outputs/controls_c1_c2
```

### Step 4: Run Control C3 (Official Sequence-Disjoint UAVDT-DET, All 16,580 Test Frames)
```bash
python scripts/run_uavdt_c3.py \
  --raw-root datasets/uavdt_raw \
  --yolo-root datasets/uavdt_yolo \
  --out-dir outputs/uavdt_c3 \
  --eq-epochs 50
```

---

## Pretrained Weights & Reproducibility Archive (Zenodo DOI)

All **31 paper-reported trained checkpoints (`best.pt`)**, per-run training logs (`results.csv`, `args.yaml`, `pareto_eval.json`), 4-thread ONNX edge-CPU latency logs, and SHA-256 checksums are permanently archived on Zenodo:

- **Zenodo DOI:** [10.5281/zenodo.25631210](https://doi.org/10.5281/zenodo.25631210)
- Includes:
  - `5` VisDrone Small (`YOLOv8s-P2/P3`, 100 eq. epochs)
  - `12` VisDrone Nano 3-seed (`YOLOv8n-P2/P3`, seeds 0/1/2, 100 eq. epochs)
  - `1` Control C1 Equal-Time Native-1280 (`YOLOv8s-P2`, 22 epochs)
  - `4` Control C2 Architecture Transfer (`YOLO11s-P2`, scratch + COCO)
  - `4` Control C3 Official Sequence-Disjoint UAVDT (`YOLOv8s-P2/P3`, 50 eq. epochs)
  - `5` Table 3 Loss/TAL Early Proxy Screening (`YOLOv8n-P2`, 30 epochs)

---

## Citation

If you find FoveaYOLO useful in your research, please cite:

```bibtex
@article{abdellatif2026foveayolo,
  title   = {{FoveaYOLO}: Breaking the Resolution Ceiling in Aerial Small-Object Detection via Matched-Compute Dual-View Training and Fixed-Budget Foveated Zoom},
  author  = {Abdellatif, Amr O. and Sakr, Noha and Haikal, Amira Y.},
  year    = {2026},
  doi     = {10.5281/zenodo.25631210},
  url     = {https://github.com/Amr-Abdellatif/FoveaYOLO}
}
```

## License

Released under the [MIT License](LICENSE).
