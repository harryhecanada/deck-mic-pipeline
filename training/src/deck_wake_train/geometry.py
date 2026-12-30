from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

STEAM_DECK_MIC_SPACING_M: float = 0.075


@dataclass(frozen=True)
class ArrayPlacement:
    center: tuple[float, float, float]
    yaw_rad: float = 0.0
    mic_spacing_m: float = STEAM_DECK_MIC_SPACING_M


def deck_mic_positions(placement: ArrayPlacement) -> np.ndarray:
    """Return a (3, 2) array of [left_mic, right_mic] coordinates in meters."""
    cx, cy, cz = placement.center
    half = 0.5 * placement.mic_spacing_m
    dx = half * math.cos(placement.yaw_rad)
    dy = half * math.sin(placement.yaw_rad)
    left = np.array([cx - dx, cy - dy, cz], dtype=np.float64)
    right = np.array([cx + dx, cy + dy, cz], dtype=np.float64)
    return np.stack([left, right], axis=1)


def source_position(
    placement: ArrayPlacement,
    distance_m: float,
    azimuth_deg: float,
    elevation_m: float = 0.4,
) -> np.ndarray:
    """Compute 3D speaker position relative to the Steam Deck array center."""
    cx, cy, cz = placement.center
    theta = placement.yaw_rad + math.radians(azimuth_deg)
    # Broadside is perpendicular to the mic axis (+y when yaw=0).
    sx = cx + distance_m * math.sin(theta)
    sy = cy + distance_m * math.cos(theta)
    sz = max(0.3, cz + elevation_m)
    return np.array([sx, sy, sz], dtype=np.float64)
