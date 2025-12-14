# MLVOT Submission Report

Progressive multi-object tracking project inspired by the provided assignment (`TP_MLVOT.pdf`). Each stage builds on the previous one: from Kalman smoothing of a single point to an IoU + Kalman + ReID MOT tracker. This report explains the methodological choices, stage-by-stage gains, and remaining limitations.

---

## Quick start
- Install environment: `uv install`
- TP1 (single-object Kalman): `uv run src/tp1/objTracking.py` → `results/tracking_output_tp1.mp4`
- TP2 (IoU MOT): `uv run src/tp2/viewer.py --video assets/randomball.avi` or `--image-dir assets/ADL-Rundle-6/img1 --detections assets/ADL-Rundle-6/det/public-dataset/det.txt` → `results/tp2_tracking_output.mp4` + `results/ADL-Rundle-6.txt`
- TP3 (IoU + Kalman prediction): `uv run src/tp3/viewer.py` → `results/tp3_tracking_output.mp4`
- TP4 (IoU + Kalman + ReID): `uv run src/tp4/viewer.py` → `results/tp4_tracking_output.mp4`
- Unit tests: `uv run pytest -q tests/` (per-TP coverage)

---

## TP1 – Single-object Kalman filter (10 pts)
**Goal**: smooth the trajectory of one object represented by its centroid, using a simplified Canny detector.

**Implementation** (`src/tp1/KalmanFilter.py`, `src/tp1/objTracking.py`)
- State model `[x, y, vx, vy]`, process noise via `std_acc`, isotropic measurement noise.
- Prediction/measurement overlays on `assets/randomball.avi`, video export `results/tracking_output_tp1.mp4`.

**Strengths observed**
- Visible suppression of measurement jitter, smooth trajectory in the output video.
- Clear implementation reused in later TPs.

**Weaknesses**
- Rudimentary detector (plain Canny): sensitive to noise and lighting changes.
- Fixed Kalman parameters (dt, noise) not auto-adapted to the true framerate.

---

## TP2 – IoU + Hungarian MOT tracker (15 pts)
**Goal**: move to multi-object tracking by associating detections (MOT file) and tracks with IoU and the Hungarian algorithm.

**Implementation** (`src/tp2/association.py`, `src/tp2/tracking.py`, `src/tp2/viewer.py`)
- IoU matrix, cost = `1 - IoU`, `linear_sum_assignment` for association.
- Track lifecycle (`max_missed_frames=5`, `min_iou=0.3`), incremental ID creation.
- Visualization and video export `results/tp2_tracking_output.mp4`, MOT log `results/ADL-Rundle-6.txt`.

**Improvements over TP1**
- Switch to bounding-box tracking with temporary-miss handling.
- MOT text output compatible with external evaluation.

**Weaknesses**
- Purely geometric association: frequent ID switches when occluded or when detections drop.
- No motion prediction: tracks are quickly dropped after a missed detection.

---

## TP3 – Kalman-guided association (20 pts)
**Goal**: predict motion before IoU association to reduce ID loss.

**Implementation** (`src/tp3/tracking.py`, `src/tp3/viewer.py`)
- Each track carries its Kalman filter; centroid is predicted before IoU scoring.
- Update on matched detection, pruning same as TP2, outputs `results/tp3_tracking_output.mp4`.

**Improvements over TP2**
- Associations stay consistent when detections drift slightly: fewer dropped tracks.
- More robust to short-term missed detections.

**Weaknesses**
- Fixed IoU weight: fragile when objects overlap strongly.
- Duplicate `_create_track` definition in `src/tp3/tracking.py` (shadowed but should be cleaned) and no quantitative evaluation (HOTA/IDF1 not measured).

---

## TP4 – IoU + Kalman + ReID tracker (25 pts)
**Goal**: add appearance similarity to limit ID switches during occlusions.

**Implementation** (`src/tp4/reid.py`, `src/tp4/association.py`, `src/tp4/tracking.py`, `src/tp4/viewer.py`)
- Embedding extraction with OSNet ONNX (`assets/reid_osnet_x025_market1501.onnx`), L2 normalization.
- Combined similarity: `score = 0.7 * IoU + 0.3 * (1/(1+dist))`, still assigned via Hungarian.
- Kalman prediction retained to anticipate position, export `results/tp4_tracking_output.mp4`.

**Improvements over TP3**
- IDs remain stable during close interactions or short occlusions (visible in the video).
- New tracks start with an appearance vector, which helps re-identification on re-entry.

**Weaknesses**
- High compute cost (ONNX per frame) and dependency on the external model.
- Fixed appearance weight (0.3): no dynamic adaptation to detection quality.
- No lost-track buffer to reconnect after long occlusion.

---

## Overall critical review
- **Detection quality**: tracking is limited by `assets/.../det.txt` and the TP1 Canny detector. Better detections or score normalization would improve association.
- **Missing evaluation**: HOTA/IDF1/ID switches are not reported because TrackEval is not integrated. Videos and text outputs show visual progress, but quantification is pending.
- **Fixed tuning**: `min_iou`, appearance weight, and drop thresholds are constant. Adaptive tuning (box size/confidence) or a quick grid search would help.
- **Architecture**: viewer and utility code duplicated across TP2/TP3/TP4; factorizing MOT parsing, video export, and cropping would clarify further development.
- **Robustness**: no “lost” track buffer and no Mahalanobis gating; the algorithm remains sensitive to false positives and long occlusions.

---

## Future optimization paths
- Integrate TrackEval to compare TPs (HOTA/IDF1) and quantify the ReID gain.
- Auto-adjust appearance vs IoU weight, or experiment with learned gating.
- Add a buffer for temporarily lost tracks with ReID-only re-association.
- Factor common components (MOT I/O, video writing, cropping) into a shared module to prepare extensions (alternative detectors, online evaluation).
