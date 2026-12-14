"""Moving-object detection: Doppler-based segmentation, DBSCAN clustering, boxes and velocities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN

from .ego_motion import compensated_doppler, ransac_ego


@dataclass
class DetectedObject:
    x: float
    y: float
    length: float
    width: float
    yaw: float
    vx: float               # full 2D velocity over ground (nan if not observable)
    vy: float
    v_radial: float         # mean ego-compensated radial velocity
    n_points: int
    point_indices: np.ndarray


@dataclass
class DetectorConfig:
    dynamic_threshold: float = 0.35   # m/s of ego-compensated Doppler to call a point moving
    eps: float = 2.0                  # DBSCAN radius in the (x, y, scaled Doppler) space
    min_samples: int = 2
    doppler_scale: float = 1.5        # metres per m/s: separates objects with different speeds
    # Full 2D velocity from one scan is only attempted when the geometry supports it:
    min_azimuth_spread: float = np.deg2rad(4.0)
    max_condition: float = 50.0
    min_velocity_points: int = 4


@dataclass
class DetectionResult:
    ego_velocity: np.ndarray
    dynamic_mask: np.ndarray
    cluster_labels: np.ndarray        # -1 = noise / static
    objects: list[DetectedObject]


def oriented_box(xy: np.ndarray) -> tuple[float, float, float, float, float]:
    """PCA box: centre, length (along the main axis), width, yaw."""
    c = xy.mean(axis=0)
    if len(xy) < 3:
        return c[0], c[1], 0.5, 0.5, 0.0
    cov = np.cov((xy - c).T)
    w, V = np.linalg.eigh(cov)
    main = V[:, np.argmax(w)]
    yaw = float(np.arctan2(main[1], main[0]))
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    local = (xy - c) @ R.T
    ext = local.max(axis=0) - local.min(axis=0)
    return float(c[0]), float(c[1]), float(max(ext[0], 0.5)), float(max(ext[1], 0.5)), yaw


def object_velocity(az: np.ndarray, el: np.ndarray, v_comp: np.ndarray, min_spread: float,
                    max_condition: float = 50.0, min_points: int = 4):
    """Full 2D velocity of a rigid object from the compensated Doppler of its points:
    v_comp_i = cos(el_i) (cos(az_i) vx + sin(az_i) vy).
    Each point only measures the radial component, so the object must span enough azimuth for
    the 2x2 system to be well conditioned; otherwise (nan, nan) is returned."""
    if len(az) < min_points or np.ptp(az) < min_spread:
        return np.nan, np.nan
    A = np.cos(el)[:, None] * np.stack([np.cos(az), np.sin(az)], axis=1)
    if np.linalg.cond(A) > max_condition:
        return np.nan, np.nan
    v, *_ = np.linalg.lstsq(A, v_comp, rcond=None)
    return float(v[0]), float(v[1])


def detect(points: np.ndarray, cfg: DetectorConfig | None = None, rng=None) -> DetectionResult:
    cfg = cfg or DetectorConfig()
    ego = ransac_ego(points, rng=rng)
    v_comp = compensated_doppler(points, ego.velocity)
    dynamic = np.abs(v_comp) > cfg.dynamic_threshold

    r, az, el = points[:, 0], points[:, 1], points[:, 2]
    xy = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az)], axis=1)
    labels = np.full(len(points), -1)
    objects: list[DetectedObject] = []
    idx = np.flatnonzero(dynamic)
    if len(idx) >= cfg.min_samples:
        feats = np.column_stack([xy[idx], cfg.doppler_scale * v_comp[idx]])
        cl = DBSCAN(eps=cfg.eps, min_samples=cfg.min_samples).fit_predict(feats)
        labels[idx] = cl
        for k in sorted(set(cl) - {-1}):
            members = idx[cl == k]
            cx, cy, length, width, yaw = oriented_box(xy[members])
            vx, vy = object_velocity(az[members], el[members], v_comp[members], cfg.min_azimuth_spread,
                                     cfg.max_condition, cfg.min_velocity_points)
            objects.append(DetectedObject(cx, cy, length, width, yaw, vx, vy,
                                          float(np.mean(v_comp[members])), len(members), members))
    return DetectionResult(ego.velocity, dynamic, labels, objects)
