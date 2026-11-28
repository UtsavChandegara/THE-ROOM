"""MediaPipe Holistic-based pose and hand detection."""

from __future__ import annotations

from typing import Any

import cv2
import mediapipe as mp
import numpy as np


class PoseDetector:
    """Detect body pose and hand landmarks in BGR video frames."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._mp_holistic = mp.solutions.holistic
        self._drawing = mp.solutions.drawing_utils
        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame: np.ndarray) -> dict[str, Any]:
        """Process a BGR frame and return pose and hand landmarks."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        processed = self._holistic.process(rgb_frame)

        return {
            "pose_landmarks": processed.pose_landmarks,
            "left_hand_landmarks": processed.left_hand_landmarks,
            "right_hand_landmarks": processed.right_hand_landmarks,
        }

    def draw_landmarks(
        self, frame: np.ndarray, results: dict[str, Any]
    ) -> np.ndarray:
        """Draw detected pose and hand landmarks onto a BGR frame."""
        self._drawing.draw_landmarks(
            frame,
            results["pose_landmarks"],
            self._mp_holistic.POSE_CONNECTIONS,
        )
        self._drawing.draw_landmarks(
            frame,
            results["left_hand_landmarks"],
            self._mp_holistic.HAND_CONNECTIONS,
        )
        self._drawing.draw_landmarks(
            frame,
            results["right_hand_landmarks"],
            self._mp_holistic.HAND_CONNECTIONS,
        )
        return frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._holistic.close()
