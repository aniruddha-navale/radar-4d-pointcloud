"""Synthetic 4D imaging radar frames (range, azimuth, elevation, Doppler, RCS) with ground truth.

Frame: x forward, y left, z up, sensor at the origin of the moving ego vehicle. The measured
Doppler is the radial component of the target velocity relative to the sensor:
    v_r = u . (v_target - v_ego),   u = (cos(el) cos(az), cos(el) sin(az), sin(el))
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STATIC, DYNAMIC, CLUTTER = 0, 1, 2


@dataclass
class RadarConfig:
    max_range: float = 100.0
    fov_az: float = np.deg2rad(60.0)
    fov_el: float = np.deg2rad(15.0)
    sigma_range: float = 0.10       # m
    sigma_az: float = np.deg2rad(0.5)
    sigma_el: float = np.deg2rad(1.0)
    sigma_doppler: float = 0.05     # m/s
    clutter_fraction: float = 0.05  # multipath / ghost detections


@dataclass
class GroundTruthObject:
    obj_id: int
    cls: str
    x: float
    y: float
    length: float
    width: float
    yaw: float
    vx: float
    vy: float


@dataclass
class Frame:
    points: np.ndarray             # (N, 5): range, azimuth, elevation, doppler, rcs
    labels: np.ndarray             # (N,) STATIC / DYNAMIC / CLUTTER
    obj_ids: np.ndarray            # (N,) object id for dynamic points, -1 otherwise
    ego_velocity: np.ndarray       # (2,) true ego velocity in the sensor frame
    objects: list[GroundTruthObject] = field(default_factory=list)

    def xyz(self) -> np.ndarray:
        r, az, el = self.points[:, 0], self.points[:, 1], self.points[:, 2]
        return np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], axis=1)


def _box_points(rng, cx, cy, length, width, yaw, height, n):
    """Points on the radar-facing outline of a box (radar sees the near faces)."""
    u = rng.uniform(-0.5, 0.5, size=(n, 2)) * np.array([length, width])
    # push half of the points onto the box edges, like real reflections from body panels
    edge = rng.random(n) < 0.6
    side = rng.integers(0, 2, n)
    u[edge & (side == 0), 0] = -0.5 * length * np.sign(cx)  # face towards the sensor
    u[edge & (side == 1), 1] = 0.5 * width * np.sign(rng.standard_normal((edge & (side == 1)).sum()))
    c, s = np.cos(yaw), np.sin(yaw)
    x = cx + c * u[:, 0] - s * u[:, 1]
    y = cy + s * u[:, 0] + c * u[:, 1]
    z = rng.uniform(0.2, height, n) - 1.0  # sensor mounted ~1 m above the road
    return np.stack([x, y, z], axis=1)


def _to_polar(xyz):
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    r = np.linalg.norm(xyz, axis=1)
    return r, np.arctan2(y, x), np.arcsin(np.clip(z / np.maximum(r, 1e-6), -1, 1))


def simulate_frame(rng: np.random.Generator, cfg: RadarConfig | None = None) -> Frame:
    cfg = cfg or RadarConfig()
    ego_v = np.array([rng.uniform(3.0, 22.0), rng.normal(0.0, 0.15)])

    xyz_list, vel_list, label_list, id_list = [], [], [], []

    # ---- static world: guardrails, walls, poles, parked cars ----
    for side in (-1, 1):
        y0 = side * rng.uniform(5.5, 9.0)
        xs = np.sort(rng.uniform(4.0, cfg.max_range, rng.integers(25, 45)))
        pts = np.stack([xs, y0 + rng.normal(0, 0.1, len(xs)), rng.uniform(-0.6, -0.2, len(xs))], axis=1)
        xyz_list.append(pts)
    for _ in range(rng.integers(4, 10)):  # poles and signs
        px, py = rng.uniform(8, cfg.max_range), rng.choice([-1, 1]) * rng.uniform(6, 15)
        k = rng.integers(1, 4)
        xyz_list.append(np.stack([np.full(k, px), np.full(k, py), rng.uniform(-0.5, 2.5, k)], axis=1))
    for _ in range(rng.integers(1, 4)):  # parked cars along the road edge
        px, py = rng.uniform(10, 70), rng.choice([-1, 1]) * rng.uniform(4.0, 5.0)
        xyz_list.append(_box_points(rng, px, py, 4.5, 1.8, 0.0, 1.5, rng.integers(4, 10)))
    n_static = sum(len(p) for p in xyz_list)
    vel_list.append(np.zeros((n_static, 3)))
    label_list.append(np.full(n_static, STATIC))
    id_list.append(np.full(n_static, -1))

    # ---- dynamic road users ----
    objects: list[GroundTruthObject] = []
    kinds = [("car", 4.5, 1.8, 1.5, (5, 14)), ("pedestrian", 0.6, 0.6, 1.8, (1, 4)),
             ("cyclist", 1.8, 0.7, 1.7, (2, 5))]
    for obj_id in range(rng.integers(3, 9)):
        cls, length, width, height, (nmin, nmax) = kinds[rng.choice(3, p=[0.6, 0.25, 0.15])]
        cx = rng.uniform(8.0, 75.0)
        cy = rng.uniform(-1.0, 1.0) * min(cx * np.tan(cfg.fov_az) * 0.8, 12.0)
        if cls == "car":
            direction = rng.choice([1.0, -1.0], p=[0.6, 0.4])  # same direction or oncoming
            speed = rng.uniform(4.0, 25.0)
            yaw = 0.0 if direction > 0 else np.pi
            yaw += rng.normal(0, 0.08)
        else:
            speed = rng.uniform(1.0, 1.8) if cls == "pedestrian" else rng.uniform(3.0, 7.0)
            yaw = rng.uniform(-np.pi, np.pi)
        vx, vy = speed * np.cos(yaw), speed * np.sin(yaw)
        objects.append(GroundTruthObject(obj_id, cls, cx, cy, length, width, yaw, vx, vy))
        n = int(rng.integers(nmin, nmax + 1) * np.clip(40.0 / cx, 0.5, 1.5))
        pts = _box_points(rng, cx, cy, length, width, yaw, height, max(n, 1))
        v = np.tile([vx, vy, 0.0], (len(pts), 1))
        if cls in ("pedestrian", "cyclist"):  # micro-Doppler from limbs and wheels
            v[:, :2] += rng.normal(0, 0.4, (len(pts), 2))
        xyz_list.append(pts)
        vel_list.append(v)
        label_list.append(np.full(len(pts), DYNAMIC))
        id_list.append(np.full(len(pts), obj_id))

    xyz = np.concatenate(xyz_list)
    vel = np.concatenate(vel_list)
    labels = np.concatenate(label_list)
    ids = np.concatenate(id_list)

    r, az, el = _to_polar(xyz)
    u = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    rel_v = vel - np.array([ego_v[0], ego_v[1], 0.0])
    doppler = np.sum(u * rel_v, axis=1)

    keep = (r < cfg.max_range) & (np.abs(az) < cfg.fov_az) & (np.abs(el) < cfg.fov_el) & (r > 1.0)
    r, az, el, doppler, labels, ids = r[keep], az[keep], el[keep], doppler[keep], labels[keep], ids[keep]

    n = len(r)
    r = r + rng.normal(0, cfg.sigma_range, n)
    az = az + rng.normal(0, cfg.sigma_az, n)
    el = el + rng.normal(0, cfg.sigma_el, n)
    doppler = doppler + rng.normal(0, cfg.sigma_doppler, n)
    rcs = np.where(labels == DYNAMIC, rng.normal(5, 5, n), rng.normal(0, 6, n))

    # ghost detections with arbitrary Doppler
    n_clutter = rng.poisson(cfg.clutter_fraction * n)
    cr = rng.uniform(2, cfg.max_range, n_clutter)
    caz = rng.uniform(-cfg.fov_az, cfg.fov_az, n_clutter)
    cel = rng.uniform(-cfg.fov_el, cfg.fov_el, n_clutter)
    cd = rng.uniform(-30, 30, n_clutter)
    crcs = rng.normal(-5, 4, n_clutter)

    points = np.concatenate([np.stack([r, az, el, doppler, rcs], 1),
                             np.stack([cr, caz, cel, cd, crcs], 1)])
    labels = np.concatenate([labels, np.full(n_clutter, CLUTTER)])
    ids = np.concatenate([ids, np.full(n_clutter, -1)])
    perm = rng.permutation(len(points))
    return Frame(points[perm], labels[perm], ids[perm], ego_v, objects)
