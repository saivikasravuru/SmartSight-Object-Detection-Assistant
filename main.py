import argparse

from detector import RealTimeObjectDetector


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the webcam detector."""
    parser = argparse.ArgumentParser(
        description="SmartSight Object Detection Assistant using YOLOv8 and OpenCV."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam index to open. Default is 0.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum confidence threshold between 0 and 1. Default is 0.25.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Requested webcam width. Default is 640.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Requested webcam height. Default is 480.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image size. Higher values improve detection but may reduce FPS.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional custom model path, for example models/yolov8s.pt.",
    )
    parser.add_argument(
        "--small-model",
        type=str,
        default=None,
        help="Optional second model path for small custom objects such as pen or earpods.",
    )
    parser.add_argument(
        "--small-confidence",
        type=float,
        default=0.2,
        help="Confidence threshold for the second small-object model. Default is 0.2.",
    )
    parser.add_argument(
        "--small-imgsz",
        type=int,
        default=960,
        help="Inference image size for the second small-object model.",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Run detection every Nth frame. Higher values reduce lag but may skip updates.",
    )
    parser.add_argument(
        "--smoothness",
        type=float,
        default=0.65,
        help="Box smoothing between 0 and 0.95. Higher values look steadier but react slower.",
    )
    return parser.parse_args()


def main() -> None:
    """Start the real-time object detection application."""
    args = parse_args()
    detector = RealTimeObjectDetector(
        camera_index=args.camera,
        model_path=args.model,
        small_object_model_path=args.small_model,
        confidence_threshold=args.confidence,
        small_object_confidence_threshold=args.small_confidence,
        frame_width=args.width,
        frame_height=args.height,
        inference_size=args.imgsz,
        small_object_inference_size=args.small_imgsz,
        frame_skip=args.frame_skip,
        smoothing_factor=args.smoothness,
    )
    detector.run()


if __name__ == "__main__":
    main()
