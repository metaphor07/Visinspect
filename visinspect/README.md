# VisInspect

Robust industrial visual anomaly detection and pixel-level defect localization using normal-only training data.

VisInspect compares two complementary anomaly-detection paradigms:

- **PatchCore-style retrieval**: multi-scale pretrained visual features, approximate coreset construction, and nearest-neighbor anomaly scoring.
- **Teacher-student feature distillation**: a frozen pretrained visual teacher and a compact student trained only on normal images; feature disagreement becomes the anomaly signal.

The evaluation pipeline measures clean detection, defect localization, thresholded operating-point metrics, latency, and robustness under controlled image corruptions. An optional DINOv2 patch-feature backbone is provided for representation-learning ablations.

## Why anomaly detection

Industrial inspection frequently has abundant normal samples but few examples of each possible defect. The project therefore models normal visual appearance rather than requiring a closed set of defect classes. A test image receives both an image-level anomaly score and a spatial anomaly map.

## Evaluation

Image-level metrics:

- AUROC
- Average Precision
- Precision / Recall / F1 at a threshold calibrated from held-out normal training images

Pixel-level metrics:

- Pixel AUROC
- Pixel Average Precision
- IoU
- Dice
- AU-PRO up to 30% false-positive rate

System metric:

- Mean inference latency per image

Robustness conditions:

- low brightness
- high brightness
- reduced contrast
- Gaussian blur
- Gaussian noise
- JPEG compression

Thresholds are calibrated only from a held-out subset of normal training images; test labels are not used to choose the operating point.

## Repository structure

```text
visinspect/
├── configs/
│   └── default.yaml
├── scripts/
│   ├── export_onnx.py
│   ├── infer.py
│   ├── make_demo_dataset.py
│   ├── run_all.py
│   └── run_benchmark.py
├── src/visinspect/
│   ├── data.py
│   ├── visualization.py
│   ├── utils.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── robustness.py
│   │   └── runner.py
│   └── models/
│       ├── backbones.py
│       ├── patchcore.py
│       └── student_teacher.py
├── tests/
├── requirements.txt
├── pyproject.toml
└── setup_windows.ps1
```

## Setup

Python 3.10-3.12 is recommended.

### Windows PowerShell

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1
```

Manual setup:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest
```

## Smoke test

A small synthetic industrial-style dataset generator is included for local smoke tests.

```powershell
python scripts\make_demo_dataset.py --output data\demo_mvtec --category widget --size 128
python scripts\run_all.py --data-root data\demo_mvtec --category widget --image-size 128 --batch-size 8 --epochs 2 --max-memory 128 --projection-dim 32 --coreset-ratio 0.08 --robustness --no-pretrained --output artifacts\demo
```

The command trains both models, calibrates thresholds, evaluates image and pixel metrics, runs six corruption tests, saves checkpoints, produces overlays, and writes the comparison report.

Synthetic results are intended only for smoke testing and are not benchmark results.

## Real MVTec AD benchmark

Download **MVTec AD** from the official MVTec dataset page and place the extracted categories under `data/mvtec`.

Expected structure:

```text
data/mvtec/
└── bottle/
    ├── train/
    │   └── good/
    ├── test/
    │   ├── good/
    │   └── broken_large/
    └── ground_truth/
        └── broken_large/
```

The MVTec dataset has its own license; it is not distributed with this repository.

### Complete run for one category

```powershell
python scripts\run_all.py --data-root data\mvtec --category bottle --models patchcore student_teacher --robustness
```

Outputs:

```text
artifacts/bottle/
├── comparison.json
├── patchcore/
│   ├── metrics.json
│   ├── model.pt
│   └── visualizations/
└── student_teacher/
    ├── metrics.json
    ├── model.pt
    ├── training_history.json
    └── visualizations/
```

### Multi-category benchmark

The benchmark driver automatically discovers all valid categories under the dataset root and computes aggregate means.

```powershell
python scripts\run_benchmark.py --data-root data\mvtec --models patchcore student_teacher --robustness --output artifacts\benchmark
```

For selected categories:

```powershell
python scripts\run_benchmark.py --data-root data\mvtec --categories bottle cable capsule hazelnut transistor --models patchcore student_teacher --robustness --output artifacts\benchmark_selected
```

The aggregate report is written to:

```text
artifacts/benchmark/benchmark_summary.json
```

## DINOv2 representation ablation

PatchCore can replace the CNN representation with DINOv2 patch features:

```powershell
python scripts\run_all.py --data-root data\mvtec --category bottle --models patchcore --backbone dinov2_vits14 --robustness --output artifacts\dino_bottle
```

The first DINOv2 run uses `torch.hub` to retrieve the official model repository and weights.

## Single-image inference

```powershell
python scripts\infer.py --model-type patchcore --checkpoint artifacts\bottle\patchcore\model.pt --image sample.png --output artifacts\sample_overlay.png
```

The command prints the anomaly score, calibrated threshold and predicted state, and saves the localization overlay.

## ONNX export

The teacher-student anomaly-map network can be exported to ONNX:

```powershell
python scripts\export_onnx.py --checkpoint artifacts\bottle\student_teacher\model.pt --output artifacts\student_teacher.onnx
```

The exported graph produces a spatial anomaly map. Application-level thresholding remains outside the graph so the operating threshold can be changed without re-exporting the network.

## Core design choices

### Patch-level features

Small defects may have little influence on a global image embedding. Both approaches preserve spatial feature maps so localized changes can produce a strong anomaly response.

### Normal-only calibration

The model threshold is estimated from the high quantile of scores observed on held-out normal training images. This avoids selecting the threshold using test anomalies.

### Multi-scale CNN features

PatchCore concatenates intermediate ResNet feature maps after spatial alignment. Earlier representations preserve more local detail while deeper representations add stronger context.

### Approximate coreset

A random candidate pool is projected to a lower-dimensional space and then reduced using farthest-point selection. This limits memory and nearest-neighbor cost while preserving diverse normal patch representations.

### Teacher-student discrepancy

The teacher is frozen. The student learns normal teacher representations using mean-squared feature loss. At inference, abnormal regions are expected to cause larger teacher-student disagreement.

### Robustness evaluation

The same trained model and the same clean-data thresholds are used under corruption. Thresholds are not recalibrated per corruption, so the test measures deployment sensitivity rather than adaptation.

## References

- Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.
- Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*.
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*.
- MVTec AD dataset: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- PyTorch pretrained model documentation: https://docs.pytorch.org/vision/stable/models.html
