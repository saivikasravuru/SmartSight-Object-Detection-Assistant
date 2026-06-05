from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    """Parse arguments for capturing training images from the webcam."""
    parser = argparse.ArgumentParser(
        description="Capture custom object images from a webcam for YOLO training."
    )
    parser.add_argument(
        "--class-name",
        required=True,
        help="Class name to capture, for example pen or earpods.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val"),
        default="train",
        help="Dataset split to write images into. Default is train.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam index to open. Default is 0.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/images"),
        help="Root images directory. Default is dataset/images.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Optional filename prefix. Defaults to the class name.",
    )
    return parser.parse_args()


def ensure_output_dir(base_dir: Path, split: str, class_name: str) -> Path:
    """Create the target output directory for a class and split."""
    target_dir = base_dir / split / class_name
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def open_camera(camera_index: int) -> cv2.VideoCapture:
    """Open a webcam and confirm it is available."""
    camera = cv2.VideoCapture(camera_index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.isOpened():
        raise RuntimeError("Unable to access the webcam for dataset capture.")
    return camera


def main() -> None:
    """Capture images that can later be annotated for custom YOLO training."""
    args = parse_args()
    class_name = args.class_name.strip().lower().replace(" ", "_")
    file_prefix = args.prefix or class_name
    output_dir = ensure_output_dir(args.output_dir, args.split, class_name)
    camera = open_camera(args.camera)
    image_index = len(list(output_dir.glob("*.jpg")))

    print(f"Saving images to: {output_dir}")
    print("Press S to save the current frame.")
    print("Press Q to quit capture.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Failed to read a frame from the webcam.")
                break

            preview = frame.copy()
            cv2.putText(
                preview,
                f"Class: {class_name}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                f"Saved: {image_index}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                "Press S to save | Q to quit",
                (20, preview.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Dataset Capture", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if key == ord("s"):
                image_path = output_dir / f"{file_prefix}_{image_index:04d}.jpg"
                cv2.imwrite(str(image_path), frame)
                image_index += 1
                print(f"Saved: {image_path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
