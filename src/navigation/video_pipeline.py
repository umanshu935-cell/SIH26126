"""Video Processing Pipeline & Autonomous HUD Overlay Renderer.

Processes authentic video streams frame-by-frame, renders HUD overlays
(corridor polygon, waypoints, steering dial, state badges), and exports
annotated MP4 videos and CSV navigation logs.
"""

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd

from src.config import MODEL_CHECKPOINT_PATH
from src.models.segmentation_module import SegmentationInference
from src.navigation.navigation_engine import NavigationEngine, NavigationState


def render_navigation_hud(
    bgr_frame: np.ndarray,
    nav_result: Dict,
    latency_ms: float = 0.0,
    fps: float = 0.0,
) -> np.ndarray:
    """Renders autonomous driving HUD on top of camera frame."""
    hud = bgr_frame.copy()
    h, w = hud.shape[:2]

    # 1. Draw Safe Corridor Polygon (Semi-transparent emerald green)
    corridor_pts = np.array(nav_result["corridor_polygon"], dtype=np.int32)
    if len(corridor_pts) >= 3:
        overlay = hud.copy()
        cv2.fillPoly(overlay, [corridor_pts], (46, 204, 113))
        hud = cv2.addWeighted(hud, 0.70, overlay, 0.30, 0)
        cv2.polylines(hud, [corridor_pts], isClosed=True, color=(39, 174, 96), thickness=2)

    # 2. Draw Detected Obstacles (Bounding boxes & labels)
    for obs in nav_result["detected_obstacles"]:
        bx, by, bw, bh = obs["bbox"]
        cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (0, 0, 230), 2)
        label = f"{obs['class_name']}"
        cv2.putText(
            hud,
            label,
            (bx, max(15, by - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    # 3. Draw Centerline & Waypoints
    waypoints = nav_result["waypoints"]
    if len(waypoints) >= 2:
        # Draw path line
        pts = np.array(waypoints, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(hud, [pts], isClosed=False, color=(255, 255, 0), thickness=3)

        # Draw waypoint nodes
        for idx, (wx, wy) in enumerate(waypoints):
            node_color = (0, 255, 255) if idx > 0 else (0, 165, 255)
            radius = 6 if idx == len(waypoints) - 1 else 4
            cv2.circle(hud, (wx, wy), radius, node_color, -1)
            cv2.circle(hud, (wx, wy), radius + 2, (0, 0, 0), 1)

    # 4. Draw Navigation State Badge (Top Left)
    state = nav_result["navigation_state"]
    badge_colors = {
        NavigationState.PATH_CLEAR.value: (46, 204, 113),         # Green
        NavigationState.PATH_PARTIALLY_BLOCKED.value: (0, 215, 255),  # Yellow
        NavigationState.PATH_BLOCKED.value: (0, 0, 230),            # Red
        NavigationState.NO_SUITABLE_PATH.value: (0, 140, 255),      # Orange
        NavigationState.LOW_CONFIDENCE.value: (180, 105, 255),      # Purple
        NavigationState.INSUFFICIENT_INFORMATION.value: (128, 128, 128),  # Gray
    }
    badge_color = badge_colors.get(state, (100, 100, 100))

    # Badge box
    cv2.rectangle(hud, (15, 15), (280, 55), (20, 20, 20), -1)
    cv2.rectangle(hud, (15, 15), (280, 55), badge_color, 2)
    cv2.putText(
        hud,
        f"STATE: {state}",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        badge_color,
        2,
        cv2.LINE_AA,
    )

    # 5. Draw Steering Compass Indicator (Top Center)
    heading_deg = nav_result["heading_degrees"]
    turn_dir = nav_result["turn_direction"]
    center_x = w // 2
    cv2.rectangle(hud, (center_x - 120, 15), (center_x + 120, 55), (20, 20, 20), -1)
    cv2.rectangle(hud, (center_x - 120, 15), (center_x + 120, 55), (180, 180, 180), 1)

    heading_str = f"HEADING: {heading_deg:+.1f} deg ({turn_dir})"
    cv2.putText(
        hud,
        heading_str,
        (center_x - 110, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # 6. Telemetry Panel (Top Right)
    cv2.rectangle(hud, (w - 230, 15), (w - 15, 85), (20, 20, 20), -1)
    cv2.rectangle(hud, (w - 230, 15), (w - 15, 85), (80, 80, 80), 1)

    conf_pct = nav_result["mean_confidence"] * 100
    telemetry_lines = [
        f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms",
        f"Confidence: {conf_pct:.1f}%",
        f"Obstacles: {len(nav_result['detected_obstacles'])}",
    ]
    for i, line in enumerate(telemetry_lines):
        cv2.putText(
            hud,
            line,
            (w - 220, 35 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    # 7. Safety Status Reason (Bottom Center)
    reason = nav_result.get("status_reason", "")
    if reason:
        cv2.putText(
            hud,
            reason,
            (20, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    return hud


class VideoNavigationPipeline:
    """Processes authentic video files or frame sequences and produces annotated outputs."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        architecture: str = "lraspp",
        device: Optional[str] = None,
        inferencer: Optional[SegmentationInference] = None,
    ):
        if inferencer is not None:
            self.inferencer = inferencer
        else:
            self.inferencer = SegmentationInference(
                model_path=model_path or MODEL_CHECKPOINT_PATH,
                architecture=architecture,
                device=device,
                require_trained_weights=True,
            )
        self.nav_engine = NavigationEngine()

    def process_video_file(
        self,
        input_video_path: Union[str, Path],
        output_video_path: Union[str, Path],
        output_log_path: Union[str, Path],
        target_size: tuple = (288, 384),
        max_frames: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict:
        """Processes an input video file and writes annotated MP4 and CSV logs."""
        in_path = Path(input_video_path)
        out_vid_path = Path(output_video_path)
        out_log_path = Path(output_log_path)
        out_vid_path.parent.mkdir(parents=True, exist_ok=True)
        out_log_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video file: {in_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frames_to_process = (
            min(total_frames, max_frames) if max_frames else total_frames
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(out_vid_path), fourcc, orig_fps, (width, height)
        )

        self.nav_engine.reset_temporal_state()
        logs = []
        frame_idx = 0
        total_time_sec = 0.0

        print(f"Processing video {in_path.name}: {frames_to_process} frames at {orig_fps} FPS...")

        while cap.isOpened() and frame_idx < frames_to_process:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            t0 = time.perf_counter()
            pred_mask, conf_map = self.inferencer.predict(frame, target_size=target_size)
            nav_result = self.nav_engine.process_frame(pred_mask, confidence_map=conf_map)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            current_fps = 1000.0 / dt_ms if dt_ms > 0 else 0.0
            total_time_sec += dt_ms / 1000.0

            hud_frame = render_navigation_hud(
                frame, nav_result, latency_ms=dt_ms, fps=current_fps
            )
            writer.write(hud_frame)

            # Record telemetry log
            logs.append({
                "frame_index": frame_idx,
                "timestamp_sec": round(frame_idx / orig_fps, 3),
                "navigation_state": nav_result["navigation_state"],
                "heading_degrees": nav_result["heading_degrees"],
                "turn_direction": nav_result["turn_direction"],
                "mean_confidence": nav_result["mean_confidence"],
                "obstacle_count": len(nav_result["detected_obstacles"]),
                "min_corridor_width_px": nav_result["min_width_pixels"],
                "latency_ms": round(dt_ms, 2),
                "fps": round(current_fps, 1),
                "status_reason": nav_result["status_reason"],
            })

            frame_idx += 1
            if progress_callback:
                progress_callback(frame_idx, frames_to_process, current_fps)

        cap.release()
        writer.release()

        # Save CSV log
        df_logs = pd.DataFrame(logs)
        df_logs.to_csv(out_log_path, index=False)
        print(f"Annotated video saved: {out_vid_path}")
        print(f"Navigation telemetry log saved: {out_log_path}")

        mean_fps = frame_idx / max(0.001, total_time_sec)

        return {
            "processed_frames": frame_idx,
            "total_frames": frames_to_process,
            "video_path": str(out_vid_path),
            "log_path": str(out_log_path),
            "mean_fps": round(mean_fps, 1),
            "duration_sec": round(total_time_sec, 2),
        }
