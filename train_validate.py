"""Train, validate, and test a YOLO11 object detection model."""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to the dataset YAML file, including train, val, and test splits.",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Starting model weights (default: yolo11n.pt).",
    )
    args = parser.parse_args()
    data = str(args.data.resolve())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available, training on CPU.")

    model = YOLO(args.model)
    model.train(data=data, epochs=20, imgsz=640, device=device)

    metrics = model.val(data=data, device=device)
    print("Validation mAP50-95:", metrics.box.map)
    print("Validation mAP50:", metrics.box.map50)
    print("Validation mAP75:", metrics.box.map75)
    print("Validation mAP50-95 per class:", metrics.box.maps)

    test_metrics = model.val(data=data, split="test", device=device)
    print("Test mAP50-95:", test_metrics.box.map)
    print("Test mAP50:", test_metrics.box.map50)
    print("Test mAP75:", test_metrics.box.map75)


if __name__ == "__main__":
    main()
