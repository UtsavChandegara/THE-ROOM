"""Relative monocular depth estimation with Depth Anything V2."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:
    """Estimate relative per-pixel depth from BGR camera frames."""

    MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Depth model running on: {self.device}")
        self._processor = AutoImageProcessor.from_pretrained(self.MODEL_ID)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.MODEL_ID)
        self.model = self.model.to(self.device)
        self.model.eval()

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """Return an input-sized relative depth map for a BGR frame.

        Larger values represent nearer surfaces; values are relative rather than
        metric distances, so they should only be compared within the same frame.
        """
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self._processor(images=rgb_frame, return_tensors="pt")
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        depth = self._processor.post_process_depth_estimation(
            outputs, target_sizes=[(height, width)]
        )[0]["predicted_depth"]
        # Depth Anything V2 predicts relative inverse depth: larger = closer.
        return depth.detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def visualize(depth_map: np.ndarray) -> np.ndarray:
        """Colorize a relative depth map for debugging display."""
        minimum = float(depth_map.min())
        maximum = float(depth_map.max())
        if maximum > minimum:
            normalized = (depth_map - minimum) / (maximum - minimum)
        else:
            normalized = np.zeros_like(depth_map)

        image = (normalized * 255).astype(np.uint8)
        return cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)

    def close(self) -> None:
        """Release model references held by this estimator."""
        del self.model
