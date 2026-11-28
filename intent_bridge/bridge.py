"""Temporary bridge between hand input and object-control intent labels."""

from __future__ import annotations

import cv2


class IntentBridge:
    """Provide the stable intent-label interface for the render pipeline."""

    def __init__(self) -> None:
        self.quit_requested = False
        self.recalibration_requested = False

    def get_intent(self, hand_landmarks: object, in_box: bool) -> str:
        # TODO: replace this stub with a real call to the trained HandIntent model.
        key = cv2.waitKey(1) & 0xFF
        self.quit_requested = key == ord("q")
        self.recalibration_requested = key == ord("r")

        if not in_box:
            return "no_gesture"
        # OpenCV reports repeated key events while a key is held in its window.
        if key == ord(" "):
            return "active_gesture"
        return "no_gesture"
