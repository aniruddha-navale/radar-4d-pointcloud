"""Instantaneous ego-velocity estimation from a single radar scan (after Kellner et al., IV 2013).

For a stationary reflector seen along unit vector u, the measured Doppler is v_r = -u . v_ego.
With planar ego motion v_ego = (vx, vy) this is linear in (vx, vy):
    v_r = -cos(el) (cos(az) vx + sin(az) vy)
Moving objects and ghosts violate the model, so the fit is made robust with RANSAC.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def design_matrix(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    return -np.cos(el)[:, None] * np.stack([np.cos(az), np.sin(az)], axis=1)


def least_squares_ego(points: np.ndarray) -> np.ndarray:
    """Plain least squares over all points (baseline, not robust)."""
    A = design_matrix(points[:, 1], points[:, 2])
    v, *_ = np.linalg.lstsq(A, points[:, 3], rcond=None)
    return v


@dataclass
class EgoMotionResult:
    velocity: np.ndarray   # (vx, vy) in m/s
    inliers: np.ndarray    # boolean mask of points consistent with a static world
    n_iterations: int


def ransac_ego(points: np.ndarray, threshold: float = 0.15, iterations: int = 150,
               rng: np.random.Generator | None = None, min_azimuth_spread: float = np.deg2rad(5.0)) -> EgoMotionResult:
    """Robust ego velocity: 2-point RANSAC hypotheses, then least squares on the best inlier set."""
    rng = rng or np.random.default_rng(0)
    az, el, vr = points[:, 1], points[:, 2], points[:, 3]
    A = design_matrix(az, el)
    n = len(points)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = -1
    for _ in range(iterations):
        i, j = rng.choice(n, 2, replace=False)
        if abs(az[i] - az[j]) < min_azimuth_spread:  # nearly parallel rays: ill-conditioned
            continue
        try:
            v = np.linalg.solve(A[[i, j]], vr[[i, j]])
        except np.linalg.LinAlgError:
            continue
        inliers = np.abs(A @ v - vr) < threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers
    # refine twice: fit on inliers, recompute inliers with the better estimate
    v = np.zeros(2)
    for _ in range(2):
        v, *_ = np.linalg.lstsq(A[best_inliers], vr[best_inliers], rcond=None)
        best_inliers = np.abs(A @ v - vr) < threshold
    return EgoMotionResult(v, best_inliers, iterations)


def compensated_doppler(points: np.ndarray, ego_velocity: np.ndarray) -> np.ndarray:
    """Doppler with the ego motion removed: about 0 for static points, the object's own radial
    velocity for moving ones."""
    return points[:, 3] - design_matrix(points[:, 1], points[:, 2]) @ ego_velocity
