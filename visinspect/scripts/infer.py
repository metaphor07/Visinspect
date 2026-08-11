from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visinspect.data import image_transform
from visinspect.models.patchcore import PatchCoreModel
from visinspect.models.student_teacher import StudentTeacherModel
from visinspect.utils import device_from_arg
from visinspect.visualization import save_overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-type", choices=["patchcore", "student_teacher"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output", default="artifacts/inference_overlay.png")
    args = ap.parse_args()

    device = device_from_arg(args.device)
    if args.model_type == "patchcore":
        model = PatchCoreModel.load(args.checkpoint, device)
    else:
        model = StudentTeacherModel.load(args.checkpoint, device)

    image = Image.open(args.image).convert("RGB")
    tensor = image_transform(args.image_size)(image).unsqueeze(0)
    scores, maps = model.predict_batch(tensor, (args.image_size, args.image_size))
    score = float(scores[0])
    threshold = model.image_threshold
    verdict = None if threshold is None else ("defect" if score >= threshold else "normal")
    save_overlay(args.image, maps[0].numpy(), args.output, threshold=model.pixel_threshold)
    print(json.dumps({
        "score": score,
        "image_threshold": threshold,
        "prediction": verdict,
        "overlay": str(Path(args.output).resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
