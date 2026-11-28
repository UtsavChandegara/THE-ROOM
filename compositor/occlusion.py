"""Depth-aware compositing of rendered objects into camera frames."""

from __future__ import annotations

import numpy as np


class Compositor:
    """Composite an object while preserving people in front of it."""

    def composite(
        self,
        webcam_frame: np.ndarray,
        person_depth_map: np.ndarray,
        object_frame: np.ndarray,
        object_mask: np.ndarray,
        object_depth: float | None,
    ) -> np.ndarray:
        """Return a BGR frame with depth-based person/object occlusion.

        Depth Anything V2 uses relative inverse depth, so a person-depth value
        greater than ``object_depth`` is nearer and remains visible over the
        rendered object. A missing object depth means calibration is unavailable
        and the webcam frame is returned unchanged.
        """
        height, width = webcam_frame.shape[:2]
        if webcam_frame.ndim != 3 or webcam_frame.shape[2] != 3:
            raise ValueError("webcam_frame must be a BGR image with three channels")
        if person_depth_map.shape != (height, width):
            raise ValueError("person_depth_map must match the webcam frame size")
        if object_frame.shape != webcam_frame.shape:
            raise ValueError("object_frame must match the webcam frame size and channels")
        if object_mask.shape != (height, width):
            raise ValueError("object_mask must match the webcam frame size")

        composited = webcam_frame.copy()
        if object_depth is None:
            return composited

        object_pixels = object_mask.astype(bool, copy=False)
        person_is_nearer = person_depth_map > object_depth
        visible_object_pixels = object_pixels & ~person_is_nearer
        composited[visible_object_pixels] = object_frame[visible_object_pixels]
        return composited
