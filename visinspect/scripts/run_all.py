from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visinspect.data import MVTecDataset, split_normal_dataset
from visinspect.evaluation.robustness import run_robustness
from visinspect.evaluation.runner import calibrate_thresholds, collect_predictions, evaluate_predictions
from visinspect.models.patchcore import PatchCoreConfig, PatchCoreModel
from visinspect.models.student_teacher import StudentTeacherConfig, StudentTeacherModel
from visinspect.utils import device_from_arg, ensure_dir, save_json, seed_everything
from visinspect.visualization import save_overlay


def make_loaders(args):
    normal = MVTecDataset(args.data_root, args.category, "train", size=args.image_size, normal_only=True)
    train_ds, val_ds = split_normal_dataset(normal, args.val_fraction, args.seed)
    test_ds = MVTecDataset(args.data_root, args.category, "test", size=args.image_size)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
    )


def build_model(name, args, device):
    if name == "patchcore":
        return PatchCoreModel(PatchCoreConfig(
            backbone=args.backbone,
            coreset_ratio=args.coreset_ratio,
            max_memory=args.max_memory,
            projection_dim=args.projection_dim,
            pretrained=not args.no_pretrained,
        ), device)
    if name == "student_teacher":
        return StudentTeacherModel(StudentTeacherConfig(
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            pretrained=not args.no_pretrained,
        ), device)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description="Train, calibrate, evaluate, stress-test and save VisInspect models.")
    ap.add_argument("--data-root", default="data/mvtec")
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--models", nargs="+", choices=["patchcore", "student_teacher"], default=["patchcore", "student_teacher"])
    ap.add_argument("--backbone", choices=["resnet18", "dinov2_vits14"], default="resnet18")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--threshold-quantile", type=float, default=0.995)
    ap.add_argument("--coreset-ratio", type=float, default=0.05)
    ap.add_argument("--max-memory", type=int, default=1500)
    ap.add_argument("--projection-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--visualizations", type=int, default=8)
    ap.add_argument("--output", default="artifacts")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = device_from_arg(args.device)
    output_root = ensure_dir(Path(args.output) / args.category)
    train_loader, val_loader, test_loader = make_loaders(args)
    summary = {"category": args.category, "device": str(device), "models": {}}

    for name in args.models:
        print(f"\n=== {name} ===")
        model_dir = ensure_dir(output_root / name)
        model = build_model(name, args, device)
        history = model.fit(train_loader)
        if history is not None:
            save_json(model_dir / "training_history.json", {"loss": history})

        image_thr, pixel_thr = calibrate_thresholds(model, val_loader, args.image_size, args.threshold_quantile)
        pred = collect_predictions(model, test_loader, args.image_size)
        metrics = evaluate_predictions(pred, image_thr, pixel_thr)

        if name == "patchcore":
            model.save(model_dir / "model.pt")
        else:
            model.save(model_dir / "model.pt")

        ranking = np.argsort(pred.scores)[::-1][:args.visualizations]
        for rank, idx in enumerate(ranking):
            save_overlay(pred.paths[idx], pred.maps[idx], model_dir / "visualizations" / f"{rank:02d}.png",
                         threshold=pixel_thr, gt_mask=pred.masks[idx])

        result = {"clean": metrics}
        if args.robustness:
            result["robustness"] = run_robustness(
                model, args.data_root, args.category, args.image_size, args.batch_size,
                image_thr, pixel_thr, workers=args.workers, severity=args.severity,
            )
        save_json(model_dir / "metrics.json", result)
        summary["models"][name] = result
        print(json.dumps(metrics, indent=2))

    save_json(output_root / "comparison.json", summary)
    print(f"\nSaved complete run to: {output_root.resolve()}")


if __name__ == "__main__":
    main()
