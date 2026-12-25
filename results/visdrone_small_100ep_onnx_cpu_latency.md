# Small-Scale Pure-GPU FP16 & ONNX Runtime CPU (4-Thread Edge Profile) Latency Benchmark
*CPU: x86_64 (4 threads) | GPU: RTX 2080 Ti FP16*

| Model | Policy | mAP50 (%) | mAP50–95 (%) | Fast GPU ms (FPS) | ONNX CPU 4T ms (FPS) | Speedup vs `P2@1280` |
|---|---|---:|---:|---:|---:|---:|
| `s_fovea_p3_dualview_s0` | `global_640` | 36.80 | 22.35 | 12.75 (78.4) | 148.30 (6.74) | 6.92x |
| `s_fovea_p3_dualview_s0` | `fovea_self_k1_512` | 44.65 | 27.02 | 34.00 (29.4) | 246.50 (4.06) | 4.17x |
| `s_fovea_p3_dualview_s0` | `fovea_self_k2_480` | 46.19 | 28.07 | 42.20 (23.7) | 315.41 (3.17) | 3.26x |
| `s_fovea_p3_dualview_s0` | `fovea_self_k2_640` | 48.92 | 29.92 | 41.34 (24.2) | 453.41 (2.21) | 2.26x |
| `s_fovea_p3_dualview_s0` | `sahi_2x2_640` | 48.93 | 30.03 | 46.68 (21.4) | 797.88 (1.25) | 1.29x |
| `s_fovea_p3_dualview_s0` | `dense_1280` | 48.98 | 30.26 | 15.51 (64.5) | 621.70 (1.61) | 1.65x |
| `s_fovea_p2_dualview_s0` | `global_640` | 41.59 | 25.56 | 14.49 (69.0) | 214.31 (4.67) | 4.79x |
| `s_fovea_p2_dualview_s0` | `fovea_self_k1_512` | 48.15 | 29.35 | 33.82 (29.6) | 396.37 (2.52) | 2.59x |
| `s_fovea_p2_dualview_s0` | `fovea_self_k2_480` | 49.61 | 30.37 | 37.15 (26.9) | 497.54 (2.01) | 2.06x |
| `s_fovea_p2_dualview_s0` | `fovea_self_k2_640` | 51.01 | 31.42 | 37.11 (26.9) | 687.51 (1.45) | 1.49x |
| `s_fovea_p2_dualview_s0` | `sahi_2x2_640` | 51.30 | 31.61 | 40.80 (24.5) | 1166.43 (0.86) | 0.88x |
| `s_fovea_p2_dualview_s0` | `dense_1280` | 50.72 | 31.43 | 14.40 (69.4) | 1026.97 (0.97) | 1.00x |
