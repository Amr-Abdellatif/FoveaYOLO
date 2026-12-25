# 100-Epoch Nano Pure-GPU FP16 & ONNX Runtime CPU (4-Thread Edge Profile) Latency Benchmark

| Model | Policy | 3-Seed mAP50 (%) | 3-Seed mAP50–95 (%) | Fast GPU ms (FPS) | ONNX CPU 4T ms (FPS) | Speedup vs `P2@1280` |
|---|---|---:|---:|---:|---:|---:|
| `n_fovea_p3_dualview_s0` | `global_640` | 30.28 | 17.81 | 12.67 (78.9) | 61.24 (16.33) | 7.93x |
| `n_fovea_p3_dualview_s0` | `fovea_self_k1_512` | 37.30 | 21.96 | 30.14 (33.2) | 113.30 (8.83) | 4.29x |
| `n_fovea_p3_dualview_s0` | `fovea_self_k2_480` | 39.36 | 23.19 | 40.80 (24.5) | 134.00 (7.46) | 3.62x |
| `n_fovea_p3_dualview_s0` | `fovea_self_k2_640` | 41.79 | 24.78 | 40.98 (24.4) | 176.16 (5.68) | 2.76x |
| `n_fovea_p3_dualview_s0` | `sahi_2x2_640` | 41.23 | 24.56 | 45.87 (21.8) | 296.40 (3.37) | 1.64x |
| `n_fovea_p3_dualview_s0` | `dense_1280` | 41.35 | 24.97 | 15.34 (65.2) | 258.13 (3.87) | 1.88x |
| `n_fovea_p2_dualview_s0` | `global_640` | 34.15 | 20.42 | 14.81 (67.5) | 106.75 (9.37) | 4.55x |
| `n_fovea_p2_dualview_s0` | `fovea_self_k1_512` | 40.82 | 24.16 | 33.28 (30.0) | 186.03 (5.38) | 2.61x |
| `n_fovea_p2_dualview_s0` | `fovea_self_k2_480` | 42.14 | 25.07 | 36.66 (27.3) | 232.04 (4.31) | 2.09x |
| `n_fovea_p2_dualview_s0` | `fovea_self_k2_640` | 43.86 | 26.24 | 36.65 (27.3) | 328.42 (3.04) | 1.48x |
| `n_fovea_p2_dualview_s0` | `sahi_2x2_640` | 43.63 | 26.12 | 40.18 (24.9) | 572.54 (1.75) | 0.85x |
| `n_fovea_p2_dualview_s0` | `dense_1280` | 43.04 | 26.12 | 14.20 (70.4) | 485.75 (2.06) | 1.00x |
