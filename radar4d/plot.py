"""Bird's-eye view of one frame: raw points, Doppler segmentation, clusters, boxes and velocities.

    python -m radar4d.plot docs/frame.png
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .detection import detect  # noqa: E402
from .ego_motion import compensated_doppler  # noqa: E402
from .simulate import simulate_frame  # noqa: E402


def _box(ax, x, y, length, width, yaw, **kw):
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[-length / 2, -width / 2], [length / 2, -width / 2], [length / 2, width / 2], [-length / 2, width / 2]])
    pts = corners @ np.array([[c, s], [-s, c]]) + [x, y]
    ax.add_patch(patches.Polygon(pts[:, ::-1], closed=True, fill=False, **kw))  # plot y horizontally


def main(out: str = "docs/frame.png", seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    f = simulate_frame(rng)
    res = detect(f.points, rng=rng)
    xyz = f.xyz()
    vc = compensated_doppler(f.points, res.ego_velocity)

    fig, axes = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
    ax = axes[0]
    sc = ax.scatter(xyz[:, 1], xyz[:, 0], c=f.points[:, 3], cmap="coolwarm", s=10, vmin=-25, vmax=25)
    fig.colorbar(sc, ax=ax, label="raw Doppler [m/s]", shrink=0.6)
    ax.set_title(f"Raw 4D radar scan, {len(f.points)} points\n"
                 f"ego {f.ego_velocity[0]:.1f} m/s: every static point looks like it is moving")

    ax = axes[1]
    static = ~res.dynamic_mask
    ax.scatter(xyz[static, 1], xyz[static, 0], c="0.75", s=8, label="static (after ego-motion compensation)")
    noise = res.dynamic_mask & (res.cluster_labels == -1)
    ax.scatter(xyz[noise, 1], xyz[noise, 0], marker="x", c="0.3", s=20, label="moving but unclustered (ghosts)")
    sc = ax.scatter(xyz[res.dynamic_mask & ~noise, 1], xyz[res.dynamic_mask & ~noise, 0],
                    c=vc[res.dynamic_mask & ~noise], cmap="coolwarm", s=22, vmin=-15, vmax=15)
    fig.colorbar(sc, ax=ax, label="ego-compensated Doppler [m/s]", shrink=0.6)
    for o in f.objects:
        _box(ax, o.x, o.y, o.length, o.width, o.yaw, edgecolor="green", lw=1.0, ls="--")
    for d in res.objects:
        _box(ax, d.x, d.y, d.length, d.width, d.yaw, edgecolor="black", lw=1.4)
        if np.isfinite(d.vx):
            ax.arrow(d.y, d.x, 0.3 * d.vy, 0.3 * d.vx, color="black", width=0.15, head_width=0.8)
    ax.plot([], [], "g--", label="ground truth objects")
    ax.plot([], [], "k-", label="detected clusters (arrow: full 2D velocity, x 0.3 s)")
    ax.set_title(f"Ego velocity by RANSAC: {res.ego_velocity[0]:.2f} m/s (true {f.ego_velocity[0]:.2f})\n"
                 f"{len(res.objects)} moving objects detected, {len(f.objects)} in the scene")
    ax.legend(fontsize=8, loc="upper left")
    for a in axes:
        a.set_xlabel("y, left [m]")
        a.invert_xaxis()
        a.set_aspect("equal")
        a.grid(alpha=0.3)
        a.plot(0, 0, marker="^", color="black", ms=12)
    axes[0].set_ylabel("x, forward [m]")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/frame.png")
