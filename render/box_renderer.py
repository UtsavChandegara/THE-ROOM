"""Software-rendered wireframe interaction boundary."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np


class BoxRenderer:
    """Render a glowing 3D wireframe box using ObjectRenderer-style projection."""

    _EDGES = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    COLOR = (255, 255, 0)  # Cyan in BGR.
    GLOW_COLOR = (110, 110, 0)

    def render(
        self, width: int, height: int, bounds: Mapping[str, float] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a BGR wireframe image and mask for six calibrated bounds.

        Screen-space bounds are normalized MediaPipe coordinates.  Relative
        depth only determines front/back ordering, because it has no fixed
        metric scale across frames.
        """
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")

        image = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        if bounds is None:
            return image, mask.astype(bool)

        try:
            left, right = float(bounds["left"]), float(bounds["right"])
            top, bottom = float(bounds["top"]), float(bounds["bottom"])
            near, far = float(bounds["near"]), float(bounds["far"])
        except (KeyError, TypeError, ValueError):
            return image, mask.astype(bool)

        if not all(np.isfinite((left, right, top, bottom, near, far))):
            return image, mask.astype(bool)

        # Match ObjectRenderer's camera: +x is right, +y is up, camera looks
        # down +z.  Keep a stable display depth; the learned relative depth
        # determines which plane is the nearer one.
        z_near, z_far = (4.25, 6.25) if near >= far else (6.25, 4.25)
        scale = min(width, height) * 0.42
        reference_z = 5.0
        # Convert the normalized image-space calibration into the same world
        # coordinates used by ObjectRenderer.  A reference depth keeps the
        # boundary sized around the person while the two z planes retain the
        # renderer's perspective effect.
        def world_x(x: float) -> float:
            return (x - 0.5) * reference_z * width / scale

        def world_y(y: float) -> float:
            return (0.5 - y) * reference_z * height / scale

        vertices = np.array(
            [
                (world_x(left), world_y(bottom), z_near),
                (world_x(right), world_y(bottom), z_near),
                (world_x(right), world_y(top), z_near),
                (world_x(left), world_y(top), z_near),
                (world_x(left), world_y(bottom), z_far),
                (world_x(right), world_y(bottom), z_far),
                (world_x(right), world_y(top), z_far),
                (world_x(left), world_y(top), z_far),
            ],
            dtype=np.float32,
        )
        projected = np.empty((len(vertices), 2), dtype=np.int32)
        projected[:, 0] = width // 2 + vertices[:, 0] / vertices[:, 2] * scale
        projected[:, 1] = height // 2 - vertices[:, 1] / vertices[:, 2] * scale

        for start, end in self._EDGES:
            first, second = tuple(projected[start]), tuple(projected[end])
            cv2.line(image, first, second, self.GLOW_COLOR, 7, cv2.LINE_AA)
            cv2.line(mask, first, second, 255, 7, cv2.LINE_AA)
            cv2.line(image, first, second, self.COLOR, 2, cv2.LINE_AA)
            cv2.line(mask, first, second, 255, 2, cv2.LINE_AA)

        return image, mask.astype(bool)
