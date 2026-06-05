from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """Parse training arguments for a custom YOLOv8 model."""
    parser = argparse.ArgumentParser(
        description="Train a custom YOLOv8 model for user-defined objects."
    )
    parser.add_argument(
        "--data",
        default="data/custom_dataset.yaml",
        help="Path to the YOLO dataset YAML file.",
    )
    parser.add_argument(
        "--model",
        default="models/yolov8n.pt",
        help="Base YOLO model to fine-tune.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs. Default is 50.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size. Default is 640.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Training batch size. Default is 8.",
    )
    parser.add_argument(
        "--project",
        default="runs/custom_training",
        help="Directory where Ultralytics will store training runs.",
    )
    parser.add_argument(
        "--name",
        default="earpods_pen_detector",
        help="Name of this training run.",
    )
    return parser.parse_args()


def copy_best_weights(run_dir: Path) -> None:
    """Copy the best trained weights into the models folder for easy reuse."""
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Training finished, but {best_weights} was not found.")

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    target = models_dir / "custom_best.pt"
    target.write_bytes(best_weights.read_bytes())
    print(f"Copied trained model to: {target.resolve()}")


def main() -> None:
    """Fine-tune YOLOv8 on a custom annotated dataset."""
    args = parse_args()
    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )

    save_dir = Path(results.save_dir)
    print(f"Training complete. Run directory: {save_dir.resolve()}")
    copy_best_weights(save_dir)


if __name__ == "__main__":
    main()
