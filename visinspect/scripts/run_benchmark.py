from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def numeric_mean(values):
    clean = [float(v) for v in values if isinstance(v, (int, float)) and not math.isnan(float(v))]
    return float(np.mean(clean)) if clean else float("nan")


def aggregate(category_payloads: dict[str, dict], model: str) -> dict:
    image_keys = ["auroc", "average_precision", "precision", "recall", "f1"]
    pixel_keys = ["pixel_auroc", "pixel_average_precision", "iou", "dice", "aupro_0_30"]
    out = {"image": {}, "pixel": {}}
    for key in image_keys:
        out["image"][key] = numeric_mean([
            payload["models"][model]["clean"]["image"].get(key) for payload in category_payloads.values()
            if model in payload["models"]
        ])
    for key in pixel_keys:
        out["pixel"][key] = numeric_mean([
            payload["models"][model]["clean"]["pixel"].get(key) for payload in category_payloads.values()
            if model in payload["models"]
        ])
    out["latency_ms_per_image"] = numeric_mean([
        payload["models"][model]["clean"].get("latency_ms_per_image") for payload in category_payloads.values()
        if model in payload["models"]
    ])

    robustness = {}
    corruptions = set()
    for payload in category_payloads.values():
        if model in payload["models"]:
            corruptions.update(payload["models"][model].get("robustness", {}).keys())
    for corr in sorted(corruptions):
        robustness[corr] = {
            "image_auroc": numeric_mean([
                p["models"][model].get("robustness", {}).get(corr, {}).get("image", {}).get("auroc")
                for p in category_payloads.values() if model in p["models"]
            ]),
            "pixel_auroc": numeric_mean([
                p["models"][model].get("robustness", {}).get(corr, {}).get("pixel", {}).get("pixel_auroc")
                for p in category_payloads.values() if model in p["models"]
            ]),
        }
    if robustness:
        out["robustness"] = robustness
    return out


def main():
    ap = argparse.ArgumentParser(description="Run VisInspect over multiple MVTec categories and aggregate metrics.")
    ap.add_argument("--data-root", default="data/mvtec")
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--models", nargs="+", choices=["patchcore", "student_teacher"], default=["patchcore", "student_teacher"])
    ap.add_argument("--backbone", choices=["resnet18", "dinov2_vits14"], default="resnet18")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--output", default="artifacts/benchmark")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    categories = args.categories or sorted([
        p.name for p in data_root.iterdir()
        if p.is_dir() and (p / "train" / "good").exists() and (p / "test").exists()
    ])
    if not categories:
        raise FileNotFoundError(f"No MVTec categories found under {data_root.resolve()}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    payloads = {}
    for category in categories:
        cmd = [
            sys.executable, str(ROOT / "scripts" / "run_all.py"),
            "--data-root", str(data_root), "--category", category,
            "--models", *args.models,
            "--backbone", args.backbone,
            "--image-size", str(args.image_size),
            "--batch-size", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--severity", str(args.severity),
            "--output", str(output),
            "--device", args.device,
        ]
        if args.robustness:
            cmd.append("--robustness")
        if args.no_pretrained:
            cmd.append("--no-pretrained")
        subprocess.run(cmd, check=True)
        with (output / category / "comparison.json").open("r", encoding="utf-8") as f:
            payloads[category] = json.load(f)

    summary = {
        "categories": categories,
        "num_categories": len(categories),
        "models": {model: aggregate(payloads, model) for model in args.models},
    }
    with (output / "benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved aggregate benchmark to {(output / 'benchmark_summary.json').resolve()}")


if __name__ == "__main__":
    main()
