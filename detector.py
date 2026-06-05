from __future__ import annotations

import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


class RealTimeObjectDetector:
    """Run YOLOv8 object detection on live webcam frames."""

    def __init__(
        self,
        camera_index: int = 0,
        model_path: str | None = None,
        small_object_model_path: str | None = None,
        confidence_threshold: float = 0.25,
        small_object_confidence_threshold: float = 0.2,
        frame_width: int = 640,
        frame_height: int = 480,
        inference_size: int = 640,
        small_object_inference_size: int = 960,
        frame_skip: int = 1,
        smoothing_factor: float = 0.65,
        window_name: str = "SmartSight Object Detection Assistant",
    ) -> None:
        self.camera_index = camera_index
        self.confidence_threshold = confidence_threshold
        self.small_object_confidence_threshold = small_object_confidence_threshold
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.inference_size = inference_size
        self.small_object_inference_size = small_object_inference_size
        self.frame_skip = max(frame_skip, 1)
        self.smoothing_factor = min(max(smoothing_factor, 0.0), 0.95)
        self.window_name = window_name
        self.model_path = model_path or self._resolve_model_path()
        self.model = YOLO(self.model_path)
        self.class_names = self._normalize_class_names(self.model.names)
        self.small_object_model_path = small_object_model_path or self._resolve_small_object_model_path()
        self.small_object_model = (
            YOLO(self.small_object_model_path) if self.small_object_model_path else None
        )
        self.small_object_class_names = (
            self._normalize_class_names(self.small_object_model.names)
            if self.small_object_model is not None
            else {}
        )
        self.capture: cv2.VideoCapture | None = None
        self.capture_thread: threading.Thread | None = None
        self.capture_running = False
        self.latest_frame: np.ndarray | None = None
        self.frame_lock = threading.Lock()
        self.previous_tracks: dict[str, dict[str, Any]] = {}

    def _resolve_model_path(self) -> str:
        """
        Prefer a balanced local model for real-time use.
        Fall back to the smallest built-in Ultralytics model so it can be
        auto-downloaded on the first run if internet is available.
        """
        preferred_models = [
            "custom_best.pt",
            "best.pt",
            "yolov8n.pt",
            "yolov8s.pt",
            "yolov8m.pt",
            "yolov8l.pt",
            "yolov8x.pt",
        ]

        for model_name in preferred_models:
            local_model = Path("models") / model_name
            if local_model.exists():
                return str(local_model)

        return "yolov8n.pt"

    def _resolve_small_object_model_path(self) -> str | None:
        """Prefer a custom small-object model if one exists locally."""
        preferred_models = [
            "custom_small_objects.pt",
            "custom_best.pt",
            "small_objects_best.pt",
        ]

        for model_name in preferred_models:
            local_model = Path("models") / model_name
            if local_model.exists():
                return str(local_model)

        return None

    def _normalize_class_names(self, names: dict[int, str] | list[str]) -> dict[int, str]:
        """Convert YOLO class names to a dictionary for consistent lookup."""
        if isinstance(names, dict):
            return names
        return {index: name for index, name in enumerate(names)}

    def _open_camera(self) -> cv2.VideoCapture:
        """Open the webcam and validate that it is available."""
        capture = cv2.VideoCapture(self.camera_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            raise RuntimeError(
                "Unable to access the webcam. Check camera permissions or try a different camera index."
            )
        return capture

    def _capture_frames(self) -> None:
        """Continuously grab the newest frame so detection does not lag behind."""
        assert self.capture is not None

        while self.capture_running:
            success, frame = self.capture.read()
            if not success:
                continue

            with self.frame_lock:
                self.latest_frame = frame

    def _start_capture_thread(self) -> None:
        """Start a background thread that always keeps the latest webcam frame."""
        self.capture = self._open_camera()
        self.capture_running = True
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()

        start_time = time.time()
        while self.latest_frame is None and time.time() - start_time < 3:
            time.sleep(0.01)

        if self.latest_frame is None:
            raise RuntimeError("Webcam opened, but no frames were received.")

    def _stop_capture_thread(self) -> None:
        """Stop the background webcam capture thread safely."""
        self.capture_running = False

        if self.capture_thread is not None:
            self.capture_thread.join(timeout=1.0)

        if self.capture is not None:
            self.capture.release()

    def _get_latest_frame(self) -> np.ndarray | None:
        """Return a copy of the newest frame available from the capture thread."""
        with self.frame_lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def _process_frame(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, Counter[str], int]:
        """Run one or two detectors on a frame and return the annotated output."""
        annotated_frame = frame.copy()
        object_counts: Counter[str] = Counter()
        total_detections = 0
        current_tracks: dict[str, dict[str, Any]] = {}

        total_detections += self._run_model_on_frame(
            model=self.model,
            class_names=self.class_names,
            frame=frame,
            annotated_frame=annotated_frame,
            object_counts=object_counts,
            confidence_threshold=self.confidence_threshold,
            inference_size=self.inference_size,
            color=(0, 255, 0),
            source_prefix="General",
            current_tracks=current_tracks,
        )

        if self.small_object_model is not None:
            total_detections += self._run_model_on_frame(
                model=self.small_object_model,
                class_names=self.small_object_class_names,
                frame=frame,
                annotated_frame=annotated_frame,
                object_counts=object_counts,
                confidence_threshold=self.small_object_confidence_threshold,
                inference_size=self.small_object_inference_size,
                color=(0, 165, 255),
                source_prefix="Small",
                current_tracks=current_tracks,
            )

        self.previous_tracks = current_tracks
        return annotated_frame, object_counts, total_detections

    def _run_model_on_frame(
        self,
        model: YOLO,
        class_names: dict[int, str],
        frame: np.ndarray,
        annotated_frame: np.ndarray,
        object_counts: Counter[str],
        confidence_threshold: float,
        inference_size: int,
        color: tuple[int, int, int],
        source_prefix: str,
        current_tracks: dict[str, dict[str, Any]],
    ) -> int:
        """Run a single YOLO model and draw its detections on the shared frame."""
        results = model.predict(
            frame,
            conf=confidence_threshold,
            imgsz=inference_size,
            verbose=False,
        )
        total_detections = 0

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                confidence = float(box.conf[0])

                class_id = int(box.cls[0])
                class_name = class_names.get(class_id, str(class_id))
                object_counts[class_name] += 1
                total_detections += 1

                raw_box = tuple(map(int, box.xyxy[0].tolist()))
                track_key = self._build_track_key(source_prefix, class_name, raw_box, current_tracks)
                smoothed_box = self._smooth_box(track_key, raw_box)
                current_tracks[track_key] = {"box": smoothed_box, "label": class_name}
                label = f"{class_name} {confidence * 100:.0f}%"

                self._draw_detection(
                    annotated_frame,
                    smoothed_box,
                    label,
                    color=color,
                    source_prefix=source_prefix,
                )

        return total_detections

    def _build_track_key(
        self,
        source_prefix: str,
        class_name: str,
        box: tuple[int, int, int, int],
        current_tracks: dict[str, dict[str, Any]],
    ) -> str:
        """Match a detection with the closest previous box of the same class."""
        best_key: str | None = None
        best_distance = float("inf")
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2

        for key, track in self.previous_tracks.items():
            if not key.startswith(f"{source_prefix}:{class_name}:"):
                continue
            if key in current_tracks:
                continue

            prev_box = track["box"]
            prev_center_x = (prev_box[0] + prev_box[2]) / 2
            prev_center_y = (prev_box[1] + prev_box[3]) / 2
            distance = ((center_x - prev_center_x) ** 2 + (center_y - prev_center_y) ** 2) ** 0.5

            if distance < best_distance:
                best_distance = distance
                best_key = key

        if best_key is not None and best_distance < 120:
            return best_key

        next_index = sum(
            1 for key in current_tracks if key.startswith(f"{source_prefix}:{class_name}:")
        )
        return f"{source_prefix}:{class_name}:{next_index}"

    def _smooth_box(
        self, track_key: str, current_box: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        """Blend the current detection box with the previous one for smoother motion."""
        previous_track = self.previous_tracks.get(track_key)
        if previous_track is None:
            return current_box

        previous_box = previous_track["box"]
        alpha = self.smoothing_factor
        smoothed = tuple(
            int(alpha * prev_value + (1 - alpha) * current_value)
            for prev_value, current_value in zip(previous_box, current_box)
        )
        return smoothed

    def _draw_detection(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        label: str,
        color: tuple[int, int, int] = (0, 255, 0),
        source_prefix: str | None = None,
    ) -> None:
        """Draw a bounding box and its label."""
        x1, y1, x2, y2 = box
        display_label = f"{source_prefix}: {label}" if source_prefix else label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (text_width, text_height), baseline = cv2.getTextSize(
            display_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        label_top = max(y1 - text_height - baseline - 8, 0)
        label_bottom = label_top + text_height + baseline + 8

        cv2.rectangle(
            frame,
            (x1, label_top),
            (x1 + text_width + 10, label_bottom),
            color,
            -1,
        )
        cv2.putText(
            frame,
            display_label,
            (x1 + 5, label_bottom - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    def _draw_overlay(
        self,
        frame: np.ndarray,
        object_counts: Counter[str],
        total_detections: int,
        fps: float,
    ) -> None:
        """Draw FPS and detected object counts on the frame."""
        overlay_lines = [f"FPS: {fps:.1f}", f"Total Objects: {total_detections}"]

        for class_name, count in object_counts.most_common():
            overlay_lines.append(f"{class_name.title()}: {count}")

        start_y = 30
        line_height = 28
        box_width = 260
        box_height = 12 + len(overlay_lines) * line_height

        cv2.rectangle(frame, (10, 10), (10 + box_width, 10 + box_height), (40, 40, 40), -1)
        cv2.rectangle(frame, (10, 10), (10 + box_width, 10 + box_height), (0, 255, 255), 2)

        for index, line in enumerate(overlay_lines):
            y = start_y + index * line_height
            cv2.putText(
                frame,
                line,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            "Press Q to quit",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def run(self) -> None:
        """Start the webcam loop and perform real-time detection."""
        self._start_capture_thread()
        previous_time = time.time()
        processed_frames = 0
        annotated_frame: np.ndarray | None = None
        object_counts: Counter[str] = Counter()
        total_detections = 0
        status_text = "Live"

        try:
            while True:
                frame = self._get_latest_frame()
                if frame is None:
                    continue

                if processed_frames % self.frame_skip == 0 or annotated_frame is None:
                    annotated_frame, object_counts, total_detections = self._process_frame(frame)
                    status_text = "Detecting"
                else:
                    annotated_frame = frame.copy()
                    status_text = "Live preview"

                processed_frames += 1

                current_time = time.time()
                elapsed_time = max(current_time - previous_time, 1e-6)
                fps = 1.0 / elapsed_time
                previous_time = current_time

                self._draw_overlay(annotated_frame, object_counts, total_detections, fps)
                cv2.putText(
                    annotated_frame,
                    f"Mode: {Path(self.model_path).name} | {status_text}",
                    (20, annotated_frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                if self.small_object_model_path:
                    cv2.putText(
                        annotated_frame,
                        f"Small model: {Path(self.small_object_model_path).name}",
                        (20, annotated_frame.shape[0] - 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 165, 255),
                        2,
                        cv2.LINE_AA,
                    )
                cv2.imshow(self.window_name, annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            self._stop_capture_thread()
            cv2.destroyAllWindows()
