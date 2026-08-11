from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visinspect.models.student_teacher import StudentTeacherExport, StudentTeacherModel
from visinspect.utils import device_from_arg


def main():
    ap = argparse.ArgumentParser(description="Export the student-teacher anomaly-map network to ONNX.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", default="artifacts/student_teacher.onnx")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = device_from_arg(args.device)
    model = StudentTeacherModel.load(args.checkpoint, device)
    wrapper = StudentTeacherExport(model).to(device).eval()
    dummy = torch.randn(1, 3, args.image_size, args.image_size, device=device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out),
        input_names=["image"],
        output_names=["anomaly_map"],
        dynamic_axes={"image": {0: "batch"}, "anomaly_map": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    print(f"Exported {out.resolve()}")


if __name__ == "__main__":
    main()
