import numpy as np
import pytest

from radar4d.detection import detect, object_velocity, oriented_box
from radar4d.ego_motion import compensated_doppler, design_matrix, least_squares_ego, ransac_ego
from radar4d.evaluate import evaluate
from radar4d.simulate import DYNAMIC, STATIC, RadarConfig, simulate_frame


def static_scan(rng, ego_v, n=200):
    az = rng.uniform(-1.0, 1.0, n)
    el = rng.uniform(-0.2, 0.2, n)
    r = rng.uniform(5, 80, n)
    vr = design_matrix(az, el) @ ego_v
    return np.stack([r, az, el, vr, np.zeros(n)], axis=1)


def test_ransac_recovers_ego_velocity_from_static_world():
    rng = np.random.default_rng(1)
    ego = np.array([12.0, 0.3])
    res = ransac_ego(static_scan(rng, ego), rng=rng)
    assert np.allclose(res.velocity, ego, atol=1e-6)
    assert res.inliers.all()


def test_ransac_is_robust_to_moving_objects_where_least_squares_is_not():
    rng = np.random.default_rng(2)
    ego = np.array([15.0, 0.0])
    pts = static_scan(rng, ego, 120)
    movers = static_scan(rng, ego, 80)
    movers[:, 3] += rng.uniform(5, 20, 80)  # 40% of points belong to moving traffic
    pts = np.vstack([pts, movers])
    assert np.linalg.norm(ransac_ego(pts, rng=rng).velocity - ego) < 0.05
    assert np.linalg.norm(least_squares_ego(pts) - ego) > 1.0


def test_compensated_doppler_is_zero_for_static_points():
    rng = np.random.default_rng(3)
    ego = np.array([8.0, -0.2])
    pts = static_scan(rng, ego)
    assert np.max(np.abs(compensated_doppler(pts, ego))) < 1e-9


def test_object_velocity_needs_azimuth_spread():
    v_true = np.array([-6.0, 3.0])
    az = np.deg2rad(np.linspace(-6, 6, 8))
    el = np.zeros_like(az)
    vc = np.cos(el) * (np.cos(az) * v_true[0] + np.sin(az) * v_true[1])
    vx, vy = object_velocity(az, el, vc, np.deg2rad(4.0), max_condition=100)
    assert vx == pytest.approx(v_true[0], abs=1e-6) and vy == pytest.approx(v_true[1], abs=1e-6)
    narrow = np.deg2rad(np.linspace(-0.5, 0.5, 8))
    assert np.isnan(object_velocity(narrow, el, vc, np.deg2rad(4.0))[0])


def test_oriented_box_of_a_rotated_rectangle():
    rng = np.random.default_rng(4)
    u = rng.uniform(-0.5, 0.5, (400, 2)) * [4.0, 1.6]
    yaw = 0.4
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = u @ R.T + [20.0, -3.0]
    cx, cy, length, width, est_yaw = oriented_box(xy)
    assert (cx, cy) == pytest.approx((20.0, -3.0), abs=0.1)
    assert length == pytest.approx(4.0, abs=0.2) and width == pytest.approx(1.6, abs=0.15)
    assert abs(np.sin(est_yaw - yaw)) < 0.05  # yaw is defined up to 180 degrees


def test_simulated_static_doppler_matches_model_without_noise():
    cfg = RadarConfig(sigma_range=0, sigma_az=0, sigma_el=0, sigma_doppler=0, clutter_fraction=0)
    f = simulate_frame(np.random.default_rng(5), cfg)
    s = f.labels == STATIC
    assert np.max(np.abs(compensated_doppler(f.points[s], f.ego_velocity))) < 1e-9
    assert np.any(f.labels == DYNAMIC)


def test_detector_finds_moving_objects():
    r = evaluate(n_frames=60, seed=7)
    assert r["ego_rmse_ransac"] < 0.1
    assert r["object_recall"] > 0.85
    assert r["object_precision"] > 0.75
    assert r["velocity_rmse_full_2d"] < r["velocity_rmse_radial_only"]


def test_detect_returns_consistent_shapes():
    f = simulate_frame(np.random.default_rng(8))
    res = detect(f.points)
    assert res.dynamic_mask.shape == (len(f.points),)
    assert res.cluster_labels.shape == (len(f.points),)
    for obj in res.objects:
        assert obj.n_points == len(obj.point_indices) >= 2
