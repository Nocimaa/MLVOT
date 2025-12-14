from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import cv2
import numpy as np

if __package__:
    from .detections import DETDetection, load_detections
    from .tracking import Track, TrackManager
    from .reid import ReIDEncoder
else:
    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))
    from tp4.detections import DETDetection, load_detections
    from tp4.tracking import Track, TrackManager
    from tp4.reid import ReIDEncoder


BBox = Tuple[float, float, float, float]


def _build_detection_map(detections: Iterable[DETDetection]) -> Dict[int, Sequence[BBox]]:
    frames: Dict[int, list[BBox]] = defaultdict(list)
    for detection in detections:
        frames[detection.frame].append(
            (detection.bb_left, detection.bb_top, detection.bb_width, detection.bb_height)
        )
    return {frame: tuple(boxes) for frame, boxes in frames.items()}


def _create_writer(
    width: int, height: int, fps: float, directory: str, filename: str = "tp4_tracking_output.mp4"
) -> cv2.VideoWriter:
    os.makedirs(directory, exist_ok=True)
    output_path = Path(directory) / filename
    return cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )


def _draw_tracks(frame: np.ndarray, tracks: Sequence[Track]) -> None:
    for track in tracks:
        x, y, w, h = map(int, track.bbox)
        color = (0, 255, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            f"ID {track.track_id}",
            (x, max(0, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )


def _extract_patches(frame: np.ndarray, boxes: Sequence[BBox]) -> list[np.ndarray]:
    patches: list[np.ndarray] = []
    height, width = frame.shape[:2]
    for bbox in boxes:
        x, y, w, h = bbox
        x1 = max(int(x), 0)
        y1 = max(int(y), 0)
        x2 = min(int(x + w), width)
        y2 = min(int(y + h), height)
        if y2 <= y1 or x2 <= x1:
            patch = frame[max(0, min(height - 1, y1)) : max(0, min(height, y1 + 1)),
                          max(0, min(width - 1, x1)) : max(0, min(width, x1 + 1))]
        else:
            patch = frame[y1:y2, x1:x2]
        patches.append(patch)
    return patches


def run_tracking(
    *,
    detection_path: Path,
    video_path: Path | None = None,
    image_dir: Path | None = None,
    display: bool = False,
    results_dir: str = "results",
    sequence_name: str | None = None,
) -> None:
    if bool(video_path) == bool(image_dir):
        raise ValueError("Provide exactly one of --video or --image-dir.")

    detections = load_detections(detection_path)
    detection_map = _build_detection_map(detections)
    manager = TrackManager()
    reid = ReIDEncoder()
    fps = 30.0
    writer = None
    cap = None
    records: list[Tuple[int, int, float, float, float, float, float, float, float, float]] = []
    seq_name = sequence_name or (video_path or image_dir).stem
    frame_i = 1

    if video_path:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or fps
        writer = _create_writer(width, height, fps, results_dir)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_detections = detection_map.get(frame_i, ())
            patches = _extract_patches(frame, frame_detections)
            detection_features = reid.extract_features(patches)
            manager.update(frame_detections, detection_features)
            _draw_tracks(frame, manager.tracks)
            writer.write(frame)
            records.extend(
                (frame_i, track.track_id, *track.bbox, 1.0, -1.0, -1.0, -1.0)
                for track in manager.tracks
            )
            if display:
                cv2.imshow("Track Viewer", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_i += 1

    else:
        assert image_dir is not None
        image_files = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not image_files:
            raise RuntimeError(f"No images found in {image_dir}")
        first_frame = None
        for path in image_files:
            frame = cv2.imread(str(path))
            if frame is not None:
                first_frame = frame
                break
        if first_frame is None:
            raise RuntimeError(f"No valid images found in {image_dir}")
        height, width = first_frame.shape[:2]
        writer = _create_writer(width, height, fps, results_dir)

        for path in image_files:
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            frame_detections = detection_map.get(frame_i, ())
            patches = _extract_patches(frame, frame_detections)
            detection_features = reid.extract_features(patches)
            manager.update(frame_detections, detection_features)
            _draw_tracks(frame, manager.tracks)
            writer.write(frame)
            records.extend(
                (frame_i, track.track_id, *track.bbox, 1.0, -1.0, -1.0, -1.0)
                for track in manager.tracks
            )
            if display:
                cv2.imshow("Track Viewer", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_i += 1

    if writer:
        writer.release()
    if cap:
        cap.release()
    if display:
        cv2.destroyAllWindows()
    _write_results(records, results_dir, seq_name)


def _write_results(
    records: Iterable[Tuple[int, int, float, float, float, float, float, float, float, float]],
    results_dir: str,
    sequence_name: str,
) -> None:
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(results_dir) / f"{sequence_name}.txt"
    with output_path.open("w", encoding="utf-8") as writer:
        for record in records:
            writer.write(",".join(str(value) for value in record))
            writer.write("\n")


IMAGE_DIR = Path("assets/ADL-Rundle-6/img1")
DETECTIONS_FILE = Path("assets/ADL-Rundle-6/det/public-dataset/det.txt")
RESULTS_DIR = "results"


if __name__ == "__main__":
    run_tracking(
        image_dir=IMAGE_DIR,
        detection_path=DETECTIONS_FILE,
        display=False,
        results_dir=RESULTS_DIR,
        sequence_name=IMAGE_DIR.parent.name,
    )
