"""Face detection and skin ROI (forehead + cheeks) extraction using OpenCV DNN (YuNet)."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]  # (x, y, w, h)

DEFAULT_MODEL = Path("models/face_detection_yunet_2023mar.onnx")


class FaceROIDetector:
    """Detects a face with OpenCV FaceDetectorYN (DNN) and extracts forehead and cheek ROIs."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        conf_threshold: float = 0.6,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"OpenCV YuNet model file not found: {model_path}")
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold=conf_threshold,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._input_size: Optional[Tuple[int, int]] = (320, 320)

    def detect_face(self, frame: np.ndarray) -> Optional[Box]:
        """Return (x, y, w, h) of the highest-confidence face, or None."""
        h, w = frame.shape[:2]
        if self._input_size != (w, h):
            self.detector.setInputSize((w, h))
            self._input_size = (w, h)
        _, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            return None

        best = max(faces, key=lambda f: float(f[-1]))
        x1 = max(0, int(best[0]))
        y1 = max(0, int(best[1]))
        bw = max(1, int(best[2]))
        bh = max(1, int(best[3]))
        x2 = min(w, x1 + bw)
        y2 = min(h, y1 + bh)
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def get_roi_boxes(face_box: Box) -> Dict[str, Box]:
        """Compute forehead, left_cheek, and right_cheek ROIs relative to face_box."""
        fx, fy, fw, fh = face_box
        return {
            "forehead": (
                int(fx + 0.25 * fw),
                int(fy + 0.08 * fh),
                max(1, int(0.50 * fw)),
                max(1, int(0.16 * fh)),
            ),
            "left_cheek": (
                int(fx + 0.14 * fw),
                int(fy + 0.52 * fh),
                max(1, int(0.22 * fw)),
                max(1, int(0.18 * fh)),
            ),
            "right_cheek": (
                int(fx + 0.64 * fw),
                int(fy + 0.52 * fh),
                max(1, int(0.22 * fw)),
                max(1, int(0.18 * fh)),
            ),
        }

    @staticmethod
    def extract_rgb_mean(
        frame: np.ndarray, roi_boxes: Dict[str, Box]
    ) -> Optional[np.ndarray]:
        """Return mean (R, G, B) across all valid ROI patches in the frame."""
        h, w = frame.shape[:2]
        patches = []
        for rx, ry, rw, rh in roi_boxes.values():
            x1, y1 = max(0, rx), max(0, ry)
            x2, y2 = min(w, rx + rw), min(h, ry + rh)
            if x2 > x1 and y2 > y1:
                patch = frame[y1:y2, x1:x2]
                patches.append(patch.reshape(-1, 3))

        if not patches:
            return None

        combined = np.vstack(patches)
        bgr_mean = combined.mean(axis=0)
        return bgr_mean[::-1]  # BGR -> RGB

    @staticmethod
    def draw_overlays(
        frame: np.ndarray,
        face_box: Optional[Box],
        roi_boxes: Optional[Dict[str, Box]],
    ) -> np.ndarray:
        """Draw face bounding box and labeled ROI rectangles on frame."""
        if face_box is not None:
            fx, fy, fw, fh = face_box
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 180, 0), 2)

        if roi_boxes is not None:
            for name, (rx, ry, rw, rh) in roi_boxes.items():
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 220, 80), 2)
                cv2.putText(
                    frame,
                    name,
                    (rx, max(12, ry - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 220, 80),
                    1,
                    cv2.LINE_AA,
                )
        return frame
