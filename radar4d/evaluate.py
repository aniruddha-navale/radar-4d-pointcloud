"""Monte Carlo evaluation of ego-motion estimation and moving-object detection.

    python -m radar4d.evaluate --frames 500
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detection import DetectorConfig, detect
from .ego_motion import least_squares_ego
from .simulate import DYNAMIC, RadarConfig, simulate_frame

MATCH_DIST = 3.0  # m between cluster centre and object centre (radar sees mostly the near face)


def evaluate(n_frames: int = 500, seed: int = 0, det_cfg: DetectorConfig | None = None,
             radar_cfg: RadarConfig | None = None) -> dict:
    rng = np.random.default_rng(seed)
    ego_err_ransac, ego_err_ls = [], []
    tp_pts = fp_pts = fn_pts = 0
    det_total = matched_total = 0
    gt_visible = defaultdict(int)
    gt_found = defaultdict(int)
    vel_err_full, vel_err_radial = [], []
    full_resolved = full_attempted = 0
    runtimes = []

    for _ in range(n_frames):
        f = simulate_frame(rng, radar_cfg)
        t0 = time.perf_counter()
        res = detect(f.points, det_cfg, rng)
        runtimes.append(1000 * (time.perf_counter() - t0))

        ego_err_ransac.append(np.linalg.norm(res.ego_velocity - f.ego_velocity))
        ego_err_ls.append(np.linalg.norm(least_squares_ego(f.points) - f.ego_velocity))

        truth_dyn = f.labels == DYNAMIC
        tp_pts += int(np.sum(res.dynamic_mask & truth_dyn))
        fp_pts += int(np.sum(res.dynamic_mask & ~truth_dyn))
        fn_pts += int(np.sum(~res.dynamic_mask & truth_dyn))

        visible = [o for o in f.objects if np.sum(f.obj_ids == o.obj_id) >= 2]
        for o in visible:
            gt_visible[o.cls] += 1
        det_total += len(res.objects)
        if not visible or not res.objects:
            continue
        cost = np.array([[np.hypot(d.x - o.x, d.y - o.y) for d in res.objects] for o in visible])
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] > MATCH_DIST:
                continue
            o, d = visible[i], res.objects[j]
            matched_total += 1
            gt_found[o.cls] += 1
            # Baseline: assume the object moves along the line of sight (what 3D radar gives you).
            u = np.array([d.x, d.y]) / np.hypot(d.x, d.y)
            radial_only = d.v_radial * u
            full_attempted += 1
            if np.isfinite(d.vx):
                full_resolved += 1
                vel_err_full.append(np.hypot(d.vx - o.vx, d.vy - o.vy))
                vel_err_radial.append(np.hypot(radial_only[0] - o.vx, radial_only[1] - o.vy))

    rmse = lambda e: float(np.sqrt(np.mean(np.square(e)))) if len(e) else float("nan")  # noqa: E731
    precision_pts = tp_pts / max(tp_pts + fp_pts, 1)
    recall_pts = tp_pts / max(tp_pts + fn_pts, 1)
    return {
        "frames": n_frames,
        "ego_rmse_ransac": rmse(ego_err_ransac),
        "ego_rmse_least_squares": rmse(ego_err_ls),
        "dynamic_point_precision": precision_pts,
        "dynamic_point_recall": recall_pts,
        "object_precision": matched_total / max(det_total, 1),
        "object_recall": sum(gt_found.values()) / max(sum(gt_visible.values()), 1),
        "object_recall_by_class": {k: gt_found[k] / gt_visible[k] for k in sorted(gt_visible)},
        "full_velocity_resolved_fraction": full_resolved / max(full_attempted, 1),
        "velocity_rmse_full_2d": rmse(vel_err_full),
        "velocity_rmse_radial_only": rmse(vel_err_radial),
        "runtime_ms_mean": float(np.mean(runtimes)),
        "runtime_ms_p95": float(np.percentile(runtimes, 95)),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results.json")
    a = p.parse_args(argv)
    r = evaluate(a.frames, a.seed)
    print(json.dumps(r, indent=2))
    with open(a.out, "w") as f:
        json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
