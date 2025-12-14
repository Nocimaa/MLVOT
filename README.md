Login: antoine.malmezac
UID: 026147

# MLVOT Tracking Exercises

This repository documents the four TP (travaux pratiques) stages of the IoU/Kalman-based multi-object tracking pipeline. Each TP adds a new capability, keeps its own tracker implementation under `src/tpN/`, and supplies regression tests under `tests/test_tpN.py`.

---

## Environment setup

1. Use the `uv` helper to install the declared dependencies in one command:
   ```bash
   uv install
   ```
2. Required libraries (`numpy`, `opencv-python-headless`, `scipy`, `onnxruntime`, `torch`, `torchvision`, `pytest`) are pinned in `pyproject.toml`; rerun `uv install` whenever you edit that file.
3. Output artifacts (`tracking_output.mp4`, `<sequence>.txt`) are written into `results/` relative to the repo root.

---

## TP1 – Kalman-only smoothing

**Purpose**
 - Demonstrate the Kalman filter acting on a single detected object.
 - Maintain a state vector `[x, y, vx, vy]` and show predicted vs measured centroids.

**Code**
 - `src/tp1/KalmanFilter.py`: pure numpy implementation, constant-acceleration model, prediction/update.
 - `src/tp1/objTracking.py`: runs `Detector.detect` on `assets/randomball.avi`, draws colored markers for predictions and measurements, saves `results/tracking_output.mp4`.

**Execution**
 ```bash
 uv run src/tp1/objTracking.py
 ```
 It opens the video, overlays predictions/measures, writes a tracked video, and terminates automatically after the clip.

**Validation**
 ```bash
 uv run pytest tests/test_kalman_filter.py -q
 ```

---

## TP2 – IoU tracker with result export

**Purpose**
 - Track detected circles via greedy IoU association.
 - Log per-frame tracks to a MOT-style `.txt` for post-analysis.

**Code**
 - `src/tp2/association.py`: builds IoU matrix, runs Hungarian assignment, returns matches/unmatched lists.
 - `src/tp2/tracking.py`: manages track lifecycle (matched resets, unmatched deletes, new detections).
 - `src/tp2/viewer.py`: loads detections/video, draws bounding boxes/IDs, writes `results/tp2_tracking_output.mp4` and `<sequence>.txt`.

**Execution**
 ```bash
 uv run src/tp2/viewer.py --video assets/randomball.avi
 # or with detections from a frame folder
 uv run src/tp2/viewer.py --image-dir assets/ADL-Rundle-6/img1 --detections assets/ADL-Rundle-6/det/public-dataset/det.txt
 ```
 The viewer can be told to display frames with `--display`; otherwise it runs headless and still exports the `.txt`.

**Validation**
 ```bash
 uv run pytest tests/test_tp2.py -q
 ```

---

## TP3 – Kalman-predicted IoU tracking

**Purpose**
 - Predict each track via the Kalman filter before computing IoU, so association anticipates motion.
 - Keep the `results/<sequence>.txt` output while switching from raw detections to predicted states.

**Code**
 - `src/tp3/tracking.py`: remembers each track’s Kalman filter, calls `predict` before assignment, updates with matched detections, prunes stale tracks.
 - `src/tp3/viewer.py`: identical to TP2’s viewer but reimports the TP3 tracker.

**Execution**
 ```bash
 uv run src/tp3/viewer.py
 ```
 This script already points to `assets/ADL-Rundle-6/img1` and `assets/ADL-Rundle-6/det/public-dataset/det.txt`. Use `results/<sequence>.txt` to inspect trajectories.

**Validation**
 ```bash
 uv run pytest tests/test_tp3.py -q
 ```

---

## TP4 – Appearance-aware IoU+Kalman tracking (ReID)

**Purpose**
 - Extend TP3 by adding ReID embeddings so association uses both IoU and appearance similarity.
 - Normalize feature vectors and combine them with IoU via a tunable weighted sum.

**Code**
 - `src/tp4/reid.py`: loads `assets/reid_osnet_x025_market1501.onnx` with ONNX Runtime, resizes patches to 64×128, converts BGR→RGB, normalizes, and outputs L2-normalized embeddings.
 - `src/tp4/association.py`: calculates IoU matrix, normalized appearance scores (`1/(1+distance)`), and mixes them using `α/β` weights before Hungarian assignment.
 - `src/tp4/tracking.py`: stores each track’s embedding, integrates appearance-weighted assignment, retains Kalman predict/update, and spins up new tracks with their features.
 - `src/tp4/viewer.py`: crops detections, extracts OSNet embeddings, records `results/tp4_tracking_output.mp4`, and writes `<sequence>.txt`.

**Execution**
 ```bash
 uv run src/tp4/viewer.py
 ```
 The script targets the ADL-Rundle-6 image set and outputs both video/text results; you can visualize `results/tp4_tracking_output.mp4` to confirm ReID-aware IDs.

**Validation**
 ```bash
 uv run pytest tests/test_tp4.py -q
 ```

---

## Testing all TP stages

To run every TP test in one go:
```bash
uv run pytest tests/test_kalman_filter.py tests/test_tp2.py tests/test_tp3.py tests/test_tp4.py -q
```
Make sure `pytest` is installed inside the environment before running the full suite.

## Outputs

- Videos: each TP writes `<results>/tracking_output.mp4` or `<results>/tpN_tracking_output.mp4`.
- Logs: each TP writes `<results>/<sequence>.txt` (MOT format: `frame,id,bb_left,...,confidence,x,y,z`), where ReID sets a synthetic confidence `1.0`.

## Notes

- Keep the viewer scripts in separate TP directories so you can run them independently.
- Replace the default image/detection paths via CLI arguments for TP2 if you want other sequences.
- Run TP4 last since it depends on the ONNX ReID model; the other TPs do not need ONNX.

## Critical review and improvement opportunities

- **Shared utilities:** The TP folders duplicate the same video/detection plumbing. Extracting shared helpers (result writing, detection parsing, cropping) into common modules will reduce maintenance effort and make new TP variants easier to add.
- **Testing surface:** Current tests only exercise low-level helpers. Adding integration tests that run a short sequence through each viewer (maybe with mocked frames or cached ONNX outputs) would raise errors earlier and document expected outputs.
- **ReID resilience:** The ONNX OSNet encoder assumes perfect crops; squeezing boxes directly into 64×128 may distort appearance when boxes exceed frame bounds. Consider padding/clamping, maintaining aspect ratios, or allowing configurable input sizes so the encoder sees realistic patches.
- **Dependency handling:** TP4 now requires `onnxruntime` plus the ONNX model. Provide a lightweight fallback (precomputed embeddings or a CPU-safe model) and clear error messages if the checkpoint or runtime is missing, which would help when TGs run the tracker without GPU support.
- **Association scoring:** A fixed IoU/appearance weight can underperform when IoU is low or features drift. A trained gating strategy or automatic weight tuning (based on confidence or motion) would yield more robust matches in crowded scenes.
- **Track lifecycle & re-linking:** Tracks are dropped immediately after exceeding the miss threshold and never resurrected. Keeping a short-lived “lost” buffer with appearance vectors would help re-link lost objects that reappear soon after occlusion, reducing ID switches.
