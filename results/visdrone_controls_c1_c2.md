# Overnight External-Validity Controls (C1 Native-1280 & C2 YOLO11s-P2 Scratch/COCO)

| Control | Job ID | Policy | Crops | mAP50 (%) | mAP75 (%) | mAP50–95 (%) | `<10px` R50 | `10–20px` R50 | Tiny Cov (%) | GPU ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_native1280` | `s_p2_native1280_eqhr_s0` | `global_640` | 0 | 30.16 | 17.63 | 17.66 | 18.93 | 48.15 | 0.0 | 34.06 |
| `C1_native1280` | `s_p2_native1280_eqhr_s0` | `fovea_self_k1_512` | 1 | 37.68 | 21.61 | 21.86 | 39.32 | 62.08 | 82.6 | 33.08 |
| `C1_native1280` | `s_p2_native1280_eqhr_s0` | `fovea_self_k2_480` | 2 | 39.21 | 22.33 | 22.71 | 43.83 | 65.21 | 89.1 | 80.43 |
| `C1_native1280` | `s_p2_native1280_eqhr_s0` | `fovea_self_k2_640` | 2 | 41.80 | 24.24 | 24.40 | 52.14 | 70.02 | 89.1 | 36.22 |
| `C1_native1280` | `s_p2_native1280_eqhr_s0` | `fovea_oracle_k2_640` | 2 | 42.03 | 24.43 | 24.56 | 56.37 | 71.39 | 92.4 | 35.77 |
| `C1_native1280` | `s_p2_native1280_eqhr_s0` | `sahi_2x2_640` | 4 | 41.58 | 24.43 | 24.51 | 48.28 | 69.34 | 100.0 | 39.79 |
| `C1_native1280` | `s_p2_native1280_eqhr_s0` | `dense_1280` | 0 | 42.62 | 26.21 | 25.60 | 51.68 | 72.06 | 0.0 | 14.51 |
| `C2_yolo11s_scratch` | `y11s_p2_baseline_scratch_s0` | `global_640` | 0 | 39.90 | 24.61 | 24.26 | 34.10 | 60.95 | 0.0 | 19.54 |
| `C2_yolo11s_scratch` | `y11s_p2_baseline_scratch_s0` | `fovea_self_k1_512` | 1 | 45.05 | 26.86 | 26.88 | 51.50 | 70.76 | 85.2 | 43.75 |
| `C2_yolo11s_scratch` | `y11s_p2_baseline_scratch_s0` | `fovea_self_k2_480` | 2 | 45.66 | 27.36 | 27.27 | 55.05 | 72.64 | 91.1 | 44.05 |
| `C2_yolo11s_scratch` | `y11s_p2_baseline_scratch_s0` | `fovea_self_k2_640` | 2 | 45.68 | 27.29 | 27.16 | 60.44 | 74.35 | 91.1 | 44.27 |
| `C2_yolo11s_scratch` | `y11s_p2_baseline_scratch_s0` | `fovea_oracle_k2_640` | 2 | 46.04 | 27.42 | 27.46 | 62.26 | 74.67 | 92.4 | 43.92 |
| `C2_yolo11s_scratch` | `y11s_p2_baseline_scratch_s0` | `sahi_2x2_640` | 4 | 46.24 | 27.81 | 27.54 | 57.31 | 74.26 | 100.0 | 93.63 |
| `C2_yolo11s_scratch` | `y11s_p2_baseline_scratch_s0` | `dense_1280` | 0 | 43.20 | 25.87 | 25.59 | 58.29 | 74.74 | 0.0 | 38.87 |
| `C2_yolo11s_scratch` | `y11s_fovea_p2_dv_scratch_s0` | `global_640` | 0 | 41.02 | 25.85 | 25.21 | 34.74 | 60.20 | 0.0 | 19.08 |
| `C2_yolo11s_scratch` | `y11s_fovea_p2_dv_scratch_s0` | `fovea_self_k1_512` | 1 | 47.70 | 29.93 | 29.17 | 52.99 | 71.59 | 84.9 | 41.45 |
| `C2_yolo11s_scratch` | `y11s_fovea_p2_dv_scratch_s0` | `fovea_self_k2_480` | 2 | 48.73 | 30.43 | 29.75 | 56.41 | 73.66 | 90.4 | 44.72 |
| `C2_yolo11s_scratch` | `y11s_fovea_p2_dv_scratch_s0` | `fovea_self_k2_640` | 2 | 50.38 | 31.73 | 30.90 | 61.60 | 76.62 | 90.4 | 46.23 |
| `C2_yolo11s_scratch` | `y11s_fovea_p2_dv_scratch_s0` | `fovea_oracle_k2_640` | 2 | 50.74 | 31.89 | 31.08 | 64.30 | 77.21 | 92.4 | 127.83 |
| `C2_yolo11s_scratch` | `y11s_fovea_p2_dv_scratch_s0` | `sahi_2x2_640` | 4 | 50.57 | 31.78 | 31.10 | 58.58 | 76.31 | 100.0 | 50.05 |
| `C2_yolo11s_scratch` | `y11s_fovea_p2_dv_scratch_s0` | `dense_1280` | 0 | 49.94 | 32.15 | 31.01 | 62.09 | 77.88 | 0.0 | 18.61 |
| `C2_yolo11s_coco` | `y11s_p2_baseline_coco_s0` | `global_640` | 0 | 40.55 | 25.45 | 24.63 | 33.44 | 60.50 | 0.0 | 18.29 |
| `C2_yolo11s_coco` | `y11s_p2_baseline_coco_s0` | `fovea_self_k1_512` | 1 | 46.15 | 27.92 | 27.69 | 51.24 | 69.84 | 85.4 | 40.85 |
| `C2_yolo11s_coco` | `y11s_p2_baseline_coco_s0` | `fovea_self_k2_480` | 2 | 47.06 | 28.41 | 28.17 | 55.60 | 72.20 | 91.1 | 44.03 |
| `C2_yolo11s_coco` | `y11s_p2_baseline_coco_s0` | `fovea_self_k2_640` | 2 | 47.83 | 28.98 | 28.53 | 60.22 | 74.41 | 91.1 | 44.02 |
| `C2_yolo11s_coco` | `y11s_p2_baseline_coco_s0` | `fovea_oracle_k2_640` | 2 | 48.00 | 28.92 | 28.60 | 61.89 | 74.59 | 92.4 | 43.50 |
| `C2_yolo11s_coco` | `y11s_p2_baseline_coco_s0` | `sahi_2x2_640` | 4 | 48.82 | 29.92 | 29.31 | 57.07 | 74.14 | 100.0 | 49.64 |
| `C2_yolo11s_coco` | `y11s_p2_baseline_coco_s0` | `dense_1280` | 0 | 46.09 | 28.08 | 27.54 | 58.47 | 74.09 | 0.0 | 18.90 |
| `C2_yolo11s_coco` | `y11s_fovea_p2_dv_coco_s0` | `global_640` | 0 | 41.98 | 26.66 | 25.82 | 34.17 | 61.44 | 0.0 | 18.12 |
| `C2_yolo11s_coco` | `y11s_fovea_p2_dv_coco_s0` | `fovea_self_k1_512` | 1 | 49.28 | 30.47 | 29.98 | 51.28 | 72.60 | 85.4 | 40.88 |
| `C2_yolo11s_coco` | `y11s_fovea_p2_dv_coco_s0` | `fovea_self_k2_480` | 2 | 50.97 | 31.98 | 31.06 | 56.45 | 74.64 | 91.4 | 43.82 |
| `C2_yolo11s_coco` | `y11s_fovea_p2_dv_coco_s0` | `fovea_self_k2_640` | 2 | 52.69 | 33.25 | 32.26 | 62.96 | 77.98 | 91.4 | 43.74 |
| `C2_yolo11s_coco` | `y11s_fovea_p2_dv_coco_s0` | `fovea_oracle_k2_640` | 2 | 52.71 | 33.35 | 32.26 | 63.53 | 78.26 | 92.4 | 62.55 |
| `C2_yolo11s_coco` | `y11s_fovea_p2_dv_coco_s0` | `sahi_2x2_640` | 4 | 53.25 | 33.72 | 32.72 | 58.56 | 76.78 | 100.0 | 71.26 |
| `C2_yolo11s_coco` | `y11s_fovea_p2_dv_coco_s0` | `dense_1280` | 0 | 52.80 | 33.98 | 32.39 | 60.92 | 78.04 | 0.0 | 19.01 |
