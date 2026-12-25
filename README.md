# FoveaYOLO: Breaking the Resolution Ceiling in Aerial Small-Object Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Backbone-YOLOv8%20%7C%20YOLO11-007A7A.svg)](https://github.com/ultralytics/ultralytics)
[![DOI](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.RESERVED__DOI-1B365D.svg)](https://doi.org/10.5281/zenodo.RESERVED_DOI)

Official code, configuration files, and verified benchmark logs for:

> **FoveaYOLO: Breaking the Resolution Ceiling in Aerial Small-Object Detection via Matched-Compute Dual-View Training, Sub-Stride DFL, and Fixed-Budget Foveated Zoom**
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

### 1. VisDrone2019-DET (Validation, Official 10-Class Protocol)

| Architecture / Setup | Params | Inference Mode | mAP50 (%) | mAP50–95 (%) | `<10px` R50 (%) | 4T ONNX CPU (ms) | Speedup vs. Dense 1280 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n-P2` Baseline (100 ep, 3-seed) | 2.93M | Single-pass 640 | 33.64 ± 0.14 | 19.30 ± 0.12 | 25.00 | 106.75 | 4.55× |
| `YOLOv8n-P2` Dense 1280 (100 ep) | 2.93M | Single-pass 1280 | 42.33 ± 0.27 | 25.49 ± 0.12 | — | 485.75 | 1.00× |
| **FoveaYOLO-P3 Nano** (P2-free, 3-seed) | 3.01M | Fovea ($K=1$, 512) | **37.30 ± 0.13** | **21.92 ± 0.11** | — | **113.30** | **4.29×** |
| **FoveaYOLO-P3 Nano** (P2-free, 3-seed) | 3.01M | Fovea ($K=2$, 640) | **41.79 ± 0.23** | **24.78 ± 0.24** | — | **176.16** | **2.76×** |
| **FoveaYOLO-P2 Nano** (3-seed) | 2.93M | Fovea ($K=2$, 640) | **43.86 ± 0.09** | **26.24 ± 0.12** | — | **328.42** | **1.48×** |
| `YOLOv8s-P2` Baseline (100 ep, scratch) | 10.64M | Single-pass 640 | 40.70 | 24.71 | 35.59 | 217.92 | 4.71× |
| `YOLOv8s-P2` Equal-Time Native-1280 (C1) | 10.64M | Single-pass 1280 | 42.62 | 25.60 | — | 1,026.97 | 1.00× |
| **FoveaYOLO-P3 Small** (P2-free, scratch) | 11.14M | Fovea ($K=2$, 640) | **48.92** | **29.92** | 59.10 | **453.41** | **2.26×** |
| **FoveaYOLO-P2 Small** (scratch) | 10.64M | Fovea ($K=2$, 640) | **51.01** | **31.42** | **63.88** | **687.51** | **1.49×** |
| **FoveaYOLO-P2 Small** (scratch) | 10.64M | Single-pass 1280 | **50.72** | **31.43** | 64.15 | 1,026.97 | 14.4 ms (69.4 FPS GPU) |
| **FoveaYOLO `YOLO11s-P2`** (scratch, C2) | 9.56M | Fovea ($K=2$, 640) | **50.38** | **30.65** | 62.66 | — | +10.48 pp vs. baseline |
| **FoveaYOLO `YOLO11s-P2`** (COCO, C2) | **9.56M** | Fovea ($K=2$, 640) | **52.69** | **32.26** | **65.81** | — | Exact 100.0% Oracle parity |
| **FoveaYOLO `YOLO11s-P2`** (COCO, C2) | **9.56M** | Single-pass 1280 | **52.80** | **32.39** | 66.25 | — | Beats 76.2M Drone-YOLO(l) |

<p align="center">
  <img src="assets/fig4_pareto_edge_cpu.png" alt="4-Thread ONNX Edge CPU Pareto Frontier (Nano and Small)" width="100%"/>
</p>

### 2. Official Sequence-Disjoint UAVDT-DET (All 16,580 Test Frames, Zero Hyperparameter Retuning)

| Method | Backbone / Init | Extra Ops | AP50 (%) | AP75 (%) | AP (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| DMNet (CVPRW'20) | ResNet-50 (~41M, ImageNet) | Aux. density network | 24.6 | 16.3 | 14.7 |
| ClusDet (ICCV'19) | ResNet-50 (~41M, ImageNet) | Aux. cluster network | 26.5 | — | 13.7 |
| GLSAN (TIP'21) | ResNet-50 (~41M, ImageNet) | Aux. global-local net | 28.1 | 18.8 | 17.0 |
| CEASC (CVPR'23) | ResNet-18 (~19M, ImageNet) | Custom sparse CUDA conv | 30.9 | 17.8 | 17.1 |
| **FoveaYOLO-P2 (Ours)** | `YOLOv8s-P2` (10.64M, **Scratch 50 ep**) | **0 params, static ONNX** | **30.90** | **17.30** | **16.96** |
| **FoveaYOLO-P3 (Ours, no P2)** | `YOLOv8s` (11.14M, **Scratch 50 ep**) | **0 params, static ONNX** | **32.65** | **18.71** | **18.20** |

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
├── results/                 # Verified CSV & Markdown tables backing every table in the paper
├── assets/                  # High-res PNG previews of Figures 1 and 4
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

Download a pretrained checkpoint (e.g., `y11s_fovea_p2_dv_coco_s0_best.pt` or `s_fovea_p2_dualview_s0_best.pt`) from our [Zenodo DOI Archive](https://doi.org/10.5281/zenodo.RESERVED_DOI) and run:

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

- **Zenodo DOI:** `10.5281/zenodo.RESERVED_DOI` (update link once published)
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
  title   = {{FoveaYOLO}: Breaking the Resolution Ceiling in Aerial Small-Object Detection via Matched-Compute Dual-View Training, Sub-Stride DFL, and Fixed-Budget Foveated Zoom},
  author  = {Abdellatif, Amr O. and Sakr, Noha and Haikal, Amira Y.},
  year    = {2026},
  doi     = {10.5281/zenodo.RESERVED_DOI},
  url     = {https://github.com/Amr-Abdellatif/FoveaYOLO}
}
```

## License

Released under the [MIT License](LICENSE).
