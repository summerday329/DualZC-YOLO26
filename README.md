# DualZC-YOLO26: Dual-Static Zero-Copy Early-Exit Detection for High-Yield Industrial Surface Inspection

Official PyTorch and TensorRT implementation for **"Dual-Static Zero-Copy Early-Exit Detection for High-Yield Industrial Surface Inspection"**.

## Overview

On high-yield automated surface inspection lines (typically >90% defect-free parts), running full static object detectors on every frame wastes edge GPU compute and causes frame drops under multi-camera concurrency. **DualZC-YOLO26** partitions YOLO26n at Backbone Layer 04 (stride 8, single shared tensor) and deploys two static TensorRT engines connected via a zero-copy GPU device pointer:

- **HF-EEG (High-Frequency Early-Exit Gate):** Lightweight Layer-04 gate (20.23K params) combining high-frequency residual filtering, GMP/GAP dual pooling, auxiliary mask supervision, and asymmetric false-negative penalty.
- **Neyman--Pearson Threshold Calibration:** Determines the safety threshold $\tau^*$ on an independent calibration split to bound gate-induced false-negative increments.
- **GGFE + ASC + NWD Refinement:** Feeds gate spatial responses back into the shared feature map (`f4_enhanced`), strengthens elongated defect context via Anisotropic Strip Context (ASC), and stabilizes small-defect regression with Normalized Wasserstein Distance (NWD).
- **Dual-Static Zero-Copy TensorRT Pipeline:** Compiles Stage-1 and Stage-2 as two static FP16 engines on Jetson Orin Nano Super (TensorRT 10.7), passing `f4_enhanced` directly in GPU memory with zero host-device copy.

## Main Results (Jetson Orin Nano Super, TensorRT 10.7 FP16, 95% Line Yield)

| Dataset | Method | Params | mAP@0.5 (E2E) | OK Exit | Latency @95% | Throughput @95% | Energy Eff. | 6-Cam Drop / P99 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KSDD2-EE** (`640x256`) | YOLO26n (Static M0) | 2.504M | 0.6967 | 0.00% | 3.51 ms | 284.8 FPS | 23.99 FPS/W | 24.69% / 47.98 ms |
| **KSDD2-EE** (`640x256`) | Cascade (MNv3+26n) | 4.023M | 0.6977 | 90.27% | 2.01 ms | 496.5 FPS | 37.26 FPS/W | 0.00% / 18.36 ms |
| **KSDD2-EE** (`640x256`) | **Ours (DualZC M4)** | **2.624M** | **0.7586** | **88.81%** | **1.65 ms** | **607.6 FPS** | **44.04 FPS/W** | **0.00% / 5.58 ms** |
| **Severstal-EE** (`288x416`) | YOLO26n (Static M0) | 2.505M | 0.5905 | 0.00% | 3.00 ms | 333.5 FPS | 28.94 FPS/W | 9.93% / 39.84 ms |
| **Severstal-EE** (`288x416`) | Cascade (MNv3+26n) | 4.024M | 0.5910 | 79.29% | 2.09 ms | 477.5 FPS | 39.99 FPS/W | 0.00% / 8.49 ms |
| **Severstal-EE** (`288x416`) | **Ours (DualZC M4)** | **2.625M** | **0.5954** | **76.41%** | **1.62 ms** | **616.5 FPS** | **48.27 FPS/W** | **0.00% / 3.91 ms** |

## Environment Setup

### Workstation (Training & ONNX Export)
```bash
conda create -n dualzc_yolo26 python=3.10 -y
conda activate dualzc_yolo26
pip install -r requirements.txt
```

### Edge Deployment (NVIDIA Jetson Orin Nano Super)
- JetPack 6.x (Ubuntu 22.04, Python 3.10, TensorRT 10.7, PyCUDA)
- Lock clocks before benchmarking:
```bash
sudo nvpmodel -m 2
sudo jetson_clocks
```

## Datasets

1. **KolektorSDD2 (KSDD2-EE):** Download from the [official KolektorSDD2 page](https://www.vicos.si/resources/kolektorsdd2/) and organize into `datasets/ksdd2_ee/` with `train`, `cal`, and `test` splits.
2. **Severstal Steel Defect Detection (Severstal-EE):** Download from [Kaggle](https://www.kaggle.com/competitions/severstal-steel-defect-detection) and slice into rectangular patches (`288x416`) under `datasets/severstal_ee/`.

## Quick Start

```bash
# 1. Train static YOLO26n baseline and HF-EEG early-exit gate
# 2. Run Stage-2 refinement (GGFE + ASC + NWD) and Neyman-Pearson calibration
# 3. Export split static ONNX graphs (verify max_abs_diff == 0.00e+00)
# 4. Run Jetson TensorRT FP16 latency, power, and multi-camera benchmark:
sudo /usr/bin/python3 jetson_deploy_pkg/jetson_benchmark_phase5.py --power-sec 25 --cam-fps 60
```

## Citation

If you find this repository helpful in your research, please consider citing our paper:

```bibtex
@article{xia2026dualzc,
  author  = {Xia, Tian and Zhou, Lanju and Quan, Lihong},
  title   = {Dual-Static Zero-Copy Early-Exit Detection for High-Yield Industrial Surface Inspection},
  journal = {Under Reviewing},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
Repository URL: `https://github.com/summerday329/DualZC-YOLO26`
