"""OpenCV webcam capture wrapper."""

from __future__ import annotations

import time

import cv2
import numpy as np


class WebcamCapture:
    """Capture BGR frames from a webcam."""

    def __init__(self, device_index: int = 0, target_fps: float = 30.0) -> None:
        self.target_fps = target_fps
        self._frame_interval = 1.0 / target_fps
        self._last_frame_time: float | None = None
        self._camera = cv2.VideoCapture(device_index)
        self._camera.set(cv2.CAP_PROP_FPS, target_fps)

        if not self._camera.isOpened():
            self._camera.release()
            raise RuntimeError(
                f"Unable to open webcam at device index {device_index}. "
                "Check that a camera is connected and not in use by another application."
            )

    def get_frame(self) -> np.ndarray | None:
        """Return the next camera frame in BGR order, or ``None`` on read failure."""
        if self._last_frame_time is not None:
            remaining = self._frame_interval - (time.monotonic() - self._last_frame_time)
            if remaining > 0:
                time.sleep(remaining)

        success, frame = self._camera.read()
        self._last_frame_time = time.monotonic()
        return frame if success else None

    def release(self) -> None:
        """Close the webcam device."""
        if self._camera is not None:
            self._camera.release()
