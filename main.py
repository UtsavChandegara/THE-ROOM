"""Run a simple webcam preview."""

import time

import cv2

from box.boundary import BoxBoundary
from capture.webcam import WebcamCapture
from compositor.occlusion import Compositor
from intent_bridge.bridge import IntentBridge
from perception.depth_estimator import DepthEstimator
from perception.pose_detector import PoseDetector
from render.box_renderer import BoxRenderer
from render.object_renderer import ObjectRenderer


def main() -> None:
    webcam = WebcamCapture()
    pose_detector = None
    depth_estimator = None
    box_boundary = BoxBoundary()
    compositor = Compositor()
    intent_bridge = IntentBridge()
    object_renderer = ObjectRenderer()
    box_renderer = BoxRenderer()
    calibrated = False
    try:
        pose_detector = PoseDetector()
        depth_estimator = DepthEstimator()
        last_timing_log = time.time()
        while True:
            frame = webcam.get_frame()
            if frame is None:
                continue

            pose_start = time.time()
            results = pose_detector.process(frame)
            pose_duration_ms = (time.time() - pose_start) * 1000
            annotated_frame = pose_detector.draw_landmarks(frame, results)
            depth_start = time.time()
            depth_map = depth_estimator.estimate(frame)
            depth_duration_ms = (time.time() - depth_start) * 1000
            depth_preview = depth_estimator.visualize(depth_map)
            if not calibrated:
                # Retry until a pose is available, then preserve the Gesture
                # Box's initial placement for the rest of the session.
                calibrated = box_boundary.calibrate(
                    results["pose_landmarks"], depth_map
                )
            left_hand_in_box = box_boundary.is_hand_in_box(
                results["left_hand_landmarks"], depth_map, hand_id="left"
            )
            right_hand_in_box = box_boundary.is_hand_in_box(
                results["right_hand_landmarks"], depth_map, hand_id="right"
            )
            hand_in_box = left_hand_in_box or right_hand_in_box

            if left_hand_in_box:
                active_hand_landmarks = results["left_hand_landmarks"]
                active_hand_id = "left"
                active_hand_in_box = True
            elif right_hand_in_box:
                active_hand_landmarks = results["right_hand_landmarks"]
                active_hand_id = "right"
                active_hand_in_box = True
            else:
                active_hand_landmarks = results["left_hand_landmarks"]
                active_hand_id = "left"
                if active_hand_landmarks is None:
                    active_hand_landmarks = results["right_hand_landmarks"]
                    active_hand_id = "right"
                active_hand_in_box = False

            boundary_distances = box_boundary.distance_to_bounds(
                active_hand_landmarks, depth_map, hand_id=active_hand_id
            )

            intent = intent_bridge.get_intent(
                active_hand_landmarks, active_hand_in_box
            )
            if intent_bridge.recalibration_requested:
                # The next frame with a valid pose establishes a new fixed
                # Gesture Box at the user's current position.
                calibrated = False
            object_renderer.set_state(
                "still" if intent == "active_gesture" else "idle"
            )
            render_start = time.time()
            object_frame, object_mask = object_renderer.render(
                frame.shape[1], frame.shape[0]
            )
            box_frame, box_mask = box_renderer.render(
                frame.shape[1], frame.shape[0], box_boundary.bounds
            )
            render_duration_ms = (time.time() - render_start) * 1000
            label = "IN BOX" if hand_in_box else "OUT OF BOX"
            color = (0, 255, 0) if hand_in_box else (0, 0, 255)
            cv2.putText(
                annotated_frame,
                label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
                cv2.LINE_AA,
            )
            if boundary_distances is None:
                distance_label = "L:- R:- T:- B:- N:- F:-"
            else:
                distance_label = (
                    f"L:{boundary_distances['left']:.2f} "
                    f"R:{boundary_distances['right']:.2f} "
                    f"T:{boundary_distances['top']:.2f} "
                    f"B:{boundary_distances['bottom']:.2f} "
                    f"N:{boundary_distances['near']:.2f} "
                    f"F:{boundary_distances['far']:.2f}"
                )
            cv2.putText(
                annotated_frame,
                distance_label,
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            composite_start = time.time()
            composited_frame = compositor.composite(
                annotated_frame,
                depth_map,
                object_frame,
                object_mask,
                box_boundary.center_depth,
            )
            # The user is inside the boundary, so render the cage above the
            # depth-occluded object rather than allowing the person to hide it.
            composited_frame[box_mask] = box_frame[box_mask]
            composite_duration_ms = (time.time() - composite_start) * 1000
            if time.time() - last_timing_log >= 1.0:
                print(
                    "Timing (ms) - "
                    f"pose: {pose_duration_ms:.1f}, "
                    f"depth: {depth_duration_ms:.1f}, "
                    f"render: {render_duration_ms:.1f}, "
                    f"composite: {composite_duration_ms:.1f}"
                )
                last_timing_log = time.time()
            cv2.imshow("Webcam", annotated_frame)
            cv2.imshow("Depth", depth_preview)
            cv2.imshow("Object", object_frame)
            cv2.imshow("Composite", composited_frame)
            if intent_bridge.quit_requested:
                break
    finally:
        if depth_estimator is not None:
            depth_estimator.close()
        if pose_detector is not None:
            pose_detector.close()
        webcam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
