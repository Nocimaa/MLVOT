from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .association import BBox, assign_detections


@dataclass
class Track:
    track_id: int
    bbox: BBox
    missed_frames: int = 0


class TrackManager:
    def __init__(self, max_missed_frames: int = 5, min_iou: float = 0.3) -> None:
        self.max_missed_frames = max_missed_frames
        self.min_iou = min_iou
        self.tracks: List[Track] = []
        self._next_id = 1

    def _create_track(self, bbox: BBox) -> Track:
        track = Track(track_id=self._next_id, bbox=bbox, missed_frames=0)
        self._next_id += 1
        return track

    def update(
        self, detections: Sequence[BBox]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        matches = assign_detections(self._tracked_boxes(), detections, self.min_iou)
        matched_tracks = {track_idx for track_idx, _ in matches}
        matched_detections = {det_idx for _, det_idx in matches}

        unmatched_tracks = [idx for idx in range(len(self.tracks)) if idx not in matched_tracks]
        unmatched_detections = [idx for idx in range(len(detections)) if idx not in matched_detections]

        for track_idx, det_idx in matches:
            track = self.tracks[track_idx]
            track.bbox = detections[det_idx]
            track.missed_frames = 0

        for track_idx in unmatched_tracks:
            self.tracks[track_idx].missed_frames += 1

        self.tracks = [
            track
            for track in self.tracks
            if track.missed_frames < self.max_missed_frames
        ]

        for det_idx in unmatched_detections:
            self.tracks.append(self._create_track(detections[det_idx]))

        return matches, unmatched_tracks, unmatched_detections

    def _tracked_boxes(self) -> List[BBox]:
        return [track.bbox for track in self.tracks]
