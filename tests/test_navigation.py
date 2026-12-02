"""Unit tests for Traversability, Corridor Detection, Navigation Engine, and HUD."""

import numpy as np
import pytest

from src.navigation.corridor_detector import CorridorDetector
from src.navigation.navigation_engine import NavigationEngine, NavigationState
from src.navigation.traversability import TraversabilityPolicy, TraversabilityTier
from src.navigation.video_pipeline import render_navigation_hud


def test_traversability_policy_mapping():
    """Verify tier assignment and cost generation."""
    policy = TraversabilityPolicy()

    # Dirt, Asphalt, Concrete should be Traversable
    assert policy.get_tier(1) == TraversabilityTier.TRAVERSABLE
    assert policy.get_tier(10) == TraversabilityTier.TRAVERSABLE
    assert policy.get_tier(23) == TraversabilityTier.TRAVERSABLE

    # Tree, Pole, Water, Vehicle should be Obstacle
    assert policy.get_tier(4) == TraversabilityTier.OBSTACLE
    assert policy.get_tier(5) == TraversabilityTier.OBSTACLE
    assert policy.get_tier(6) == TraversabilityTier.OBSTACLE
    assert policy.get_tier(8) == TraversabilityTier.OBSTACLE

    # Test map generation on dummy mask
    dummy_mask = np.ones((100, 100), dtype=np.uint8)  # All dirt
    dummy_mask[40:60, 40:60] = 4  # Tree obstacle in center

    cost_map, trav_rgb, obs_bin, obstacles = policy.generate_maps(dummy_mask)

    assert cost_map.shape == (100, 100)
    assert trav_rgb.shape == (100, 100, 3)
    assert obs_bin.shape == (100, 100)
    assert (cost_map[40:60, 40:60] == 1.0).all()
    assert (obs_bin[40:60, 40:60] == 255).all()
    assert len(obstacles) >= 1
    assert obstacles[0]["class_name"] == "tree"


def test_corridor_detector():
    """Verify polar ray casting identifies open corridor and bottleneck."""
    detector = CorridorDetector()
    cost_map = np.zeros((200, 200), dtype=np.float32)  # All free ground

    corridor = detector.detect_corridor(cost_map)
    assert corridor["is_corridor_viable"] is True
    assert corridor["corridor_area_pixels"] > 0
    assert len(corridor["corridor_polygon"]) > 5
    assert corridor["min_width_pixels"] > 0


def test_navigation_engine_clear_path():
    """Verify waypoints, heading angle, and PATH_CLEAR state on open terrain."""
    engine = NavigationEngine()
    # Mask of all asphalt (10)
    clear_mask = np.full((200, 200), 10, dtype=np.uint8)

    res = engine.process_frame(clear_mask)
    assert res["navigation_state"] == NavigationState.PATH_CLEAR.value
    assert -45.0 <= res["heading_degrees"] <= 45.0
    assert len(res["waypoints"]) >= 2
    # Base waypoint should be origin (center bottom: 100, 199)
    assert res["waypoints"][0] == (100, 199)


def test_navigation_engine_blocked_path():
    """Verify PATH_BLOCKED state when obstacle is directly ahead in near field."""
    engine = NavigationEngine()
    # Mask with tree (4) right in front of vehicle (y > 150, center x)
    blocked_mask = np.full((200, 200), 1, dtype=np.uint8)  # Dirt
    blocked_mask[140:195, 60:140] = 4  # Large tree blocking immediate path

    res = engine.process_frame(blocked_mask)
    assert res["navigation_state"] == NavigationState.PATH_BLOCKED.value


def test_hud_rendering():
    """Verify HUD renderer produces an image with identical shape and 3 channels."""
    engine = NavigationEngine()
    frame = np.full((200, 300, 3), 100, dtype=np.uint8)
    mask = np.full((200, 300), 1, dtype=np.uint8)

    res = engine.process_frame(mask)
    hud_frame = render_navigation_hud(frame, res, latency_ms=15.0, fps=66.0)

    assert hud_frame.shape == (200, 300, 3)
    assert hud_frame.dtype == np.uint8


def test_navigation_engine_preserves_temporal_smoothing_across_video_frames():
    """Verify consecutive frames in NavigationEngine smooth heading transitions unless reset."""
    engine = NavigationEngine(smoothing_alpha=0.40)

    # Frame 1: straight centered corridor (all asphalt)
    center_mask = np.full((200, 300), 10, dtype=np.uint8)
    res1 = engine.process_frame(center_mask)
    assert res1["frame_index"] == 1
    assert abs(res1["heading_degrees"]) < 1.0

    # Frame 2: corridor starts at bottom-center origin (150, 199) and curves strongly right
    right_mask = np.full((200, 300), 4, dtype=np.uint8)
    right_mask[165:, 110:] = 10  # Open asphalt around bottom-center origin
    right_mask[60:165, 165:] = 10  # Traversable path shifted right ahead
    res2 = engine.process_frame(right_mask)
    assert res2["frame_index"] == 2
    smoothed_heading = res2["heading_degrees"]

    # Fresh unsmoothed baseline on Frame 2 alone must have a larger positive angle
    fresh_engine = NavigationEngine(smoothing_alpha=0.40)
    unsmoothed = fresh_engine.process_frame(right_mask)["heading_degrees"]
    assert smoothed_heading > 0.0
    assert smoothed_heading < unsmoothed

    # Resetting temporal state restores unsmoothed initial behavior
    engine.reset_temporal_state()
    assert engine.frame_index == 0
    assert engine.process_frame(right_mask)["heading_degrees"] == unsmoothed
