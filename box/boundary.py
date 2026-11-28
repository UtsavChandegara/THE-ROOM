"""Depth-based interaction boundary around the user."""

from __future__ import annotations

import math

import numpy as np

# Relative inverse-depth offsets around the shoulder anchor. These placeholder
# values need tuning against the camera and intended physical interaction zone.
NEAR_OFFSET = 0.3
FAR_OFFSET = 0.3
# Bounds use normalized image coordinates and relative depth, so a pixel-sized
# tolerance such as 15 would be far too large. Tune this value in those units.
TOLERANCE = 0.03
ENTER_TOLERANCE_MULTIPLIER = 1.0
EXIT_TOLERANCE_MULTIPLIER = 1.5


class BoxBoundary:
    """Calibrate a six-sided interaction boundary from shoulder landmarks."""

    NEAR_OFFSET = NEAR_OFFSET
    FAR_OFFSET = FAR_OFFSET
    TOLERANCE = TOLERANCE
    ENTER_TOLERANCE_MULTIPLIER = ENTER_TOLERANCE_MULTIPLIER
    EXIT_TOLERANCE_MULTIPLIER = EXIT_TOLERANCE_MULTIPLIER
    LEFT_SHOULDER_INDEX = 11
    RIGHT_SHOULDER_INDEX = 12
    WRIST_INDEX = 0
    INDEX_FINGERTIP_INDEX = 8
    MIDDLE_FINGERTIP_INDEX = 12
    HAND_POINT_INDICES = (
        WRIST_INDEX,
        INDEX_FINGERTIP_INDEX,
        MIDDLE_FINGERTIP_INDEX,
    )
    HORIZONTAL_EXTENT_MULTIPLIER = 2.0
    VERTICAL_EXTENT_MULTIPLIER = 2.0

    def __init__(self) -> None:
        self.anchor_depth: float | None = None
        self.near_bound: float | None = None
        self.far_bound: float | None = None
        self.left_bound: float | None = None
        self.right_bound: float | None = None
        self.top_bound: float | None = None
        self.bottom_bound: float | None = None
        self._hand_in_box: dict[str, bool] = {}

    @property
    def bounds(self) -> dict[str, float] | None:
        """Return the six calibrated bounds, or ``None`` until calibration."""
        values = {
            "near": self.near_bound,
            "far": self.far_bound,
            "left": self.left_bound,
            "right": self.right_bound,
            "top": self.top_bound,
            "bottom": self.bottom_bound,
        }
        if any(value is None for value in values.values()):
            return None
        return {name: float(value) for name, value in values.items()}

    @property
    def center_depth(self) -> float | None:
        """Return the midpoint of the calibrated near/far range."""
        if self.near_bound is None or self.far_bound is None:
            return None
        return (self.near_bound + self.far_bound) / 2.0

    @staticmethod
    def _sample_depth(landmark: object, depth_map: np.ndarray) -> float | None:
        """Sample an input-sized depth map at a normalized MediaPipe landmark."""
        if landmark is None or depth_map.ndim != 2:
            return None

        height, width = depth_map.shape
        if height == 0 or width == 0:
            return None
        x = min(max(round(landmark.x * (width - 1)), 0), width - 1)
        y = min(max(round(landmark.y * (height - 1)), 0), height - 1)
        depth = float(depth_map[y, x])
        return depth if math.isfinite(depth) else None

    def _clear_bounds(self) -> None:
        """Clear calibration when pose or depth data is unavailable."""
        self.anchor_depth = self.near_bound = self.far_bound = None
        self.left_bound = self.right_bound = None
        self.top_bound = self.bottom_bound = None
        self._hand_in_box.clear()

    def calibrate(self, pose_landmarks: object, depth_map: np.ndarray) -> bool:
        """Update a six-sided boundary from the user's shoulder landmarks.

        The caller chooses when to calibrate; calibration can be held fixed
        after a single successful call for a stationary interaction boundary.
        """
        if pose_landmarks is None:
            self._clear_bounds()
            return False

        landmarks = getattr(pose_landmarks, "landmark", ())
        if len(landmarks) <= self.RIGHT_SHOULDER_INDEX:
            self._clear_bounds()
            return False
        left_shoulder = landmarks[self.LEFT_SHOULDER_INDEX]
        right_shoulder = landmarks[self.RIGHT_SHOULDER_INDEX]
        left_depth = self._sample_depth(
            left_shoulder, depth_map
        )
        right_depth = self._sample_depth(
            right_shoulder, depth_map
        )
        if left_depth is None or right_depth is None:
            self._clear_bounds()
            return False

        self.anchor_depth = (left_depth + right_depth) / 2.0
        # Depth Anything uses inverse relative depth: larger values are nearer.
        self.near_bound = self.anchor_depth + self.NEAR_OFFSET
        self.far_bound = self.anchor_depth - self.FAR_OFFSET

        shoulder_width = abs(float(left_shoulder.x) - float(right_shoulder.x))
        shoulder_midpoint_x = (float(left_shoulder.x) + float(right_shoulder.x)) / 2.0
        shoulder_midpoint_y = (float(left_shoulder.y) + float(right_shoulder.y)) / 2.0
        horizontal_extent = shoulder_width * self.HORIZONTAL_EXTENT_MULTIPLIER
        vertical_extent = shoulder_width * self.VERTICAL_EXTENT_MULTIPLIER
        self.left_bound = shoulder_midpoint_x - horizontal_extent
        self.right_bound = shoulder_midpoint_x + horizontal_extent
        self.top_bound = shoulder_midpoint_y - vertical_extent
        self.bottom_bound = shoulder_midpoint_y + vertical_extent
        return True

    def _tolerance_for(self, hand_id: str) -> float:
        """Return the tolerance for the hand's current hysteresis state."""
        multiplier = (
            self.EXIT_TOLERANCE_MULTIPLIER
            if self._hand_in_box.get(hand_id, False)
            else self.ENTER_TOLERANCE_MULTIPLIER
        )
        return self.TOLERANCE * multiplier

    def is_hand_in_box(
        self, hand_landmarks: object, depth_map: np.ndarray, hand_id: str = "default"
    ) -> bool:
        """Return whether any sampled hand point is within all six bounds.

        Hysteresis allows a hand that is already in the box to travel a little
        farther beyond an edge before leaving than is allowed when re-entering.
        """
        distances = self.distance_to_bounds(hand_landmarks, depth_map, hand_id)
        in_box = distances is not None and all(
            distance == 0.0 for distance in distances.values()
        )
        self._hand_in_box[hand_id] = in_box
        return in_box

    def distance_to_bounds(
        self, hand_landmarks: object, depth_map: np.ndarray, hand_id: str = "default"
    ) -> dict[str, float] | None:
        """Return the closest sampled hand point's boundary violations.

        The wrist, index fingertip, and middle fingertip are considered. Each
        value is zero until its raw violation exceeds the state-dependent
        tolerance; the returned point has the smallest total violation.
        """
        if (
            hand_landmarks is None
            or self.near_bound is None
            or self.far_bound is None
            or self.left_bound is None
            or self.right_bound is None
            or self.top_bound is None
            or self.bottom_bound is None
        ):
            return None

        landmarks = getattr(hand_landmarks, "landmark", ())
        tolerance = self._tolerance_for(hand_id)
        candidates: list[dict[str, float]] = []
        for index in self.HAND_POINT_INDICES:
            if len(landmarks) <= index:
                continue
            point = landmarks[index]
            point_x = float(point.x)
            point_y = float(point.y)
            point_depth = self._sample_depth(point, depth_map)
            if (
                point_depth is None
                or not math.isfinite(point_x)
                or not math.isfinite(point_y)
            ):
                continue

            raw_distances = {
                "left": max(self.left_bound - point_x, 0.0),
                "right": max(point_x - self.right_bound, 0.0),
                "top": max(self.top_bound - point_y, 0.0),
                "bottom": max(point_y - self.bottom_bound, 0.0),
                "near": max(point_depth - self.near_bound, 0.0),
                "far": max(self.far_bound - point_depth, 0.0),
            }
            candidates.append(
                {
                    name: max(distance - tolerance, 0.0)
                    for name, distance in raw_distances.items()
                }
            )

        return min(candidates, key=lambda distances: sum(distances.values()), default=None)
