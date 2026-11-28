"""Lightweight 3D placeholder object renderer for OpenCV frames."""

from __future__ import annotations

import cv2
import numpy as np


class ObjectRenderer:
    """Render a rotating cube and an accompanying foreground mask.

    The renderer uses a small software projection so it can produce a NumPy
    frame directly for OpenCV compositing. PyOpenGL remains available as the
    project moves to a hardware-accelerated renderer.
    """

    _VERTICES = np.array(
        [
            (-1, -1, -1),
            (1, -1, -1),
            (1, 1, -1),
            (-1, 1, -1),
            (-1, -1, 1),
            (1, -1, 1),
            (1, 1, 1),
            (-1, 1, 1),
        ],
        dtype=np.float32,
    )
    _FACES = (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (0, 3, 7, 4),
    )
    _FACE_COLORS = (
        (70, 70, 220),
        (220, 150, 60),
        (80, 200, 80),
        (200, 80, 200),
        (220, 220, 60),
        (200, 150, 100),
    )
    ROTATION_PER_FRAME = 2.0

    def __init__(self) -> None:
        self.rotation_angle = 0.0
        self._state = "idle"

    def set_state(self, state: str) -> None:
        """Set animation state to ``idle`` or ``still``."""
        if state not in {"idle", "still"}:
            raise ValueError("state must be either 'idle' or 'still'")
        self._state = state

    def render(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Return a BGR cube image and boolean mask at the requested size."""
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")

        if self._state == "idle":
            self.rotation_angle = (self.rotation_angle + self.ROTATION_PER_FRAME) % 360

        angle_y = np.deg2rad(self.rotation_angle)
        angle_x = np.deg2rad(self.rotation_angle * 0.6)
        rotation_y = np.array(
            [
                (np.cos(angle_y), 0, np.sin(angle_y)),
                (0, 1, 0),
                (-np.sin(angle_y), 0, np.cos(angle_y)),
            ],
            dtype=np.float32,
        )
        rotation_x = np.array(
            [
                (1, 0, 0),
                (0, np.cos(angle_x), -np.sin(angle_x)),
                (0, np.sin(angle_x), np.cos(angle_x)),
            ],
            dtype=np.float32,
        )
        vertices = self._VERTICES @ rotation_y.T @ rotation_x.T
        vertices[:, 2] += 5.0

        scale = min(width, height) * 0.42
        projected = np.empty((len(vertices), 2), dtype=np.int32)
        projected[:, 0] = width // 2 + vertices[:, 0] / vertices[:, 2] * scale
        projected[:, 1] = height // 2 - vertices[:, 1] / vertices[:, 2] * scale

        image = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        face_order = sorted(
            range(len(self._FACES)),
            key=lambda index: float(vertices[list(self._FACES[index]), 2].mean()),
            reverse=True,
        )
        for index in face_order:
            polygon = projected[list(self._FACES[index])]
            cv2.fillConvexPoly(image, polygon, self._FACE_COLORS[index])
            cv2.fillConvexPoly(mask, polygon, 255)
            cv2.polylines(image, [polygon], True, (235, 235, 235), 1, cv2.LINE_AA)

        return image, mask.astype(bool)
