# 4D Imaging Radar Point Cloud Processing

Moving-object detection from single 4D radar scans (range, azimuth, **elevation**, **Doppler**,
RCS), the way it is done for automated driving:

1. **Ego-motion from Doppler alone.** Every static reflector satisfies
   `v_r = -cos(el) (cos(az) vx + sin(az) vy)`, so the ego velocity is the robust solution of an
   overdetermined linear system. A 2-point **RANSAC** rejects moving objects and ghost detections
   (after Kellner et al., IEEE IV 2013).
2. **Static / dynamic segmentation** by thresholding the ego-motion-compensated Doppler.
3. **Clustering** of moving points with **DBSCAN** in a joint (x, y, scaled Doppler) space, so
   two objects side by side but at different speeds stay separate.
4. **Oriented boxes** (PCA) and **full 2D object velocity** from the Doppler of all points of a
   cluster, attempted only when the object spans enough azimuth for the problem to be well
   conditioned.

![frame](docs/frame.png)

## Results

500 synthetic urban frames (guardrails, poles, parked cars; 3 to 8 moving cars, pedestrians and
cyclists; ego 3 to 22 m/s; realistic noise, micro-Doppler on vulnerable road users, 5% ghost points):

| Metric | Value |
|---|---|
| Ego velocity error, RANSAC | **0.037 m/s RMSE** |
| Ego velocity error, plain least squares | 6.7 m/s RMSE (moving objects pull it off) |
| Moving-point recall / precision | 98.2% / 85.0% |
| Object recall (cars / cyclists / pedestrians) | 94.2% (98.1% / 90.7% / 79.7%) |
| Object precision | 87.4% |
| Full 2D velocity, objects where it is solvable (25%) | **1.7 m/s RMSE** |
| Same objects, radial-only velocity (3D radar baseline) | 5.4 m/s RMSE |
| Runtime per frame (Python, one core) | 3.5 ms mean, 4.1 ms p95 |

**Velocity from a single scan is a trade-off.** Each point only measures the radial component,
so an object's 2D velocity is solvable only when its points span enough azimuth. Loosening the
conditioning limits gives velocity for more objects at a higher error:

| Min azimuth spread | Max condition number | Objects with 2D velocity | 2D velocity RMSE |
|---|---|---|---|
| 2 deg | 200 | 54% | 3.3 m/s |
| 3 deg | 100 | 36% | 2.3 m/s |
| **4 deg (default)** | **50** | **25%** | **1.7 m/s** |
| 5 deg | 30 | 12% | 0.5 m/s |

For the rest, a tracker that fuses radial velocity over several frames is the right tool (see
[av-sensor-fusion-tracking](https://github.com/aniruddha-navale/av-sensor-fusion-tracking), whose EKF
uses the same range-rate measurement model).

Pedestrians are the hardest class (80% recall): they return 1 to 4 points, move slowly
(1 to 1.8 m/s, close to the 0.35 m/s motion threshold after noise) and have micro-Doppler from
their limbs.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                    # 8 tests
python -m radar4d.evaluate --frames 500
python -m radar4d.plot docs/frame.png
```

## Code

| File | Role |
|---|---|
| `radar4d/simulate.py` | 4D radar scene and measurement model with ground truth per point |
| `radar4d/ego_motion.py` | Doppler model, least squares and RANSAC ego velocity, compensation |
| `radar4d/detection.py` | segmentation, DBSCAN clustering, oriented boxes, object velocity |
| `radar4d/evaluate.py` | Monte Carlo metrics (Hungarian matching of clusters to objects) |
| `radar4d/plot.py` | bird's-eye view figure |

## Limitations and next steps

* Synthetic data. The same pipeline should be run on a public 4D radar dataset such as
  View-of-Delft or TJ4DRadSet; the interfaces take an `(N, 5)` array of range, azimuth, elevation,
  Doppler and RCS.
* Ego yaw rate is ignored (sensor assumed at the rotation centre); with a mounting offset the yaw
  rate becomes a third unknown in the same linear model.
* Single-frame detection only; accumulating several scans with ego-motion compensation would
  densify pedestrians and cyclists.
* A learned detector (PointPillars-style on radar) would be the natural comparison.

## License

MIT
