from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from tp1 import KalmanFilter

from .association import BBox, assign_detections


def _bbox_centroid(bbox: BBox) -> Tuple[float, float]:
    x, y, w, h = bbox
    return x + w * 0.5, y + h * 0.5


@dataclass
class Track:
    track_id: int
    bbox: BBox
    kalman: KalmanFilter
    feature: np.ndarray
    missed_frames: int = 0

    def predict_bbox(self) -> BBox:
        state = self.kalman.predict()
        cx, cy = float(state[0, 0]), float(state[1, 0])
        w, h = self.bbox[2], self.bbox[3]
        return (cx - w * 0.5, cy - h * 0.5, w, h)

    def update(self, bbox: BBox, feature: np.ndarray) -> None:
        self.bbox = bbox
        cx, cy = _bbox_centroid(bbox)
        self.kalman.update(np.array([[cx], [cy]]))
        self.feature = feature


class TrackManager:
    def __init__(self, max_missed_frames: int = 5, min_iou: float = 0.3) -> None:
        self.max_missed_frames = max_missed_frames
        self.min_iou = min_iou
        self.appearance_weight = 0.3
        self.tracks: List[Track] = []
        self._next_id = 1
        self._kalman_kwargs = dict(
            dt=0.1,
            u_x=1.0,
            u_y=1.0,
            std_acc=1.0,
            x_std_meas=0.5,
            y_std_meas=0.5,
        )

    def _create_track(self, bbox: BBox, feature: np.ndarray) -> Track:
        kalman = KalmanFilter(**self._kalman_kwargs)
        cx, cy = _bbox_centroid(bbox)
        kalman.x = np.array([[cx], [cy], [0.0], [0.0]])
        track = Track(
            track_id=self._next_id, bbox=bbox, kalman=kalman, feature=feature, missed_frames=0
        )
        self._next_id += 1
        return track

    def update(
        self,
        detections: Sequence[BBox],
        detection_features: Sequence[np.ndarray],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        predicted_boxes = [track.predict_bbox() for track in self.tracks]
        track_features = [track.feature for track in self.tracks]
        matches = assign_detections(
            predicted_boxes,
            detections,
            track_features=track_features,
            detection_features=detection_features,
            min_iou=self.min_iou,
            appearance_weight=self.appearance_weight,
        )
        matched_tracks = {track_idx for track_idx, _ in matches}
        matched_detections = {det_idx for _, det_idx in matches}

        unmatched_tracks = [idx for idx in range(len(self.tracks)) if idx not in matched_tracks]
        unmatched_detections = [idx for idx in range(len(detections)) if idx not in matched_detections]

        for track_idx, det_idx in matches:
            track = self.tracks[track_idx]
            track.missed_frames = 0
            track.update(detections[det_idx], detection_features[det_idx])

        for track_idx in unmatched_tracks:
            self.tracks[track_idx].missed_frames += 1

        self.tracks = [
            track
            for track in self.tracks
            if track.missed_frames < self.max_missed_frames
        ]

        for det_idx in unmatched_detections:
            self.tracks.append(
                self._create_track(detections[det_idx], detection_features[det_idx])
            )

        return matches, unmatched_tracks, unmatched_detections

    def _tracked_boxes(self) -> List[BBox]:
        return [track.bbox for track in self.tracks]
