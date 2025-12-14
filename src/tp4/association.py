"""Association helpers for TP4 with appearance-aware similarity."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

BBox = Tuple[float, float, float, float]


def _to_xyxy(bbox: BBox) -> Tuple[float, float, float, float]:
    x1, y1, w, h = bbox
    return x1, y1, x1 + w, y1 + h


def iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = _to_xyxy(box_a)
    bx1, by1, bx2, by2 = _to_xyxy(box_b)

    inter_left = max(ax1, bx1)
    inter_top = max(ay1, by1)
    inter_right = min(ax2, bx2)
    inter_bottom = min(ay2, by2)

    width = max(0.0, inter_right - inter_left)
    height = max(0.0, inter_bottom - inter_top)
    intersection = width * height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def similarity_matrix(
    tracked_boxes: Sequence[BBox], detections: Sequence[BBox]
) -> np.ndarray:
    matrix = np.zeros((len(tracked_boxes), len(detections)), dtype=float)
    for i, track in enumerate(tracked_boxes):
        for j, detection in enumerate(detections):
            matrix[i, j] = iou(track, detection)
    return matrix


def appearance_similarity(
    track_features: Sequence[np.ndarray], detection_features: Sequence[np.ndarray]
) -> np.ndarray:
    if len(track_features) == 0 or len(detection_features) == 0:
        return np.zeros((len(track_features), len(detection_features)), dtype=float)
    track_arr = np.stack(track_features)
    detection_arr = np.stack(detection_features)
    dists = np.linalg.norm(track_arr[:, None, :] - detection_arr[None, :, :], axis=2)
    return 1.0 / (1.0 + dists)


def combined_similarity(
    tracked_boxes: Sequence[BBox],
    detections: Sequence[BBox],
    track_features: Sequence[np.ndarray] | None = None,
    detection_features: Sequence[np.ndarray] | None = None,
    appearance_weight: float = 0.3,
    iou_weight: float = 0.7,
) -> np.ndarray:
    iou_matrix = similarity_matrix(tracked_boxes, detections)
    if (
        track_features is not None
        and detection_features is not None
        and len(track_features)
        and len(detection_features)
    ):
        appearance_matrix = appearance_similarity(track_features, detection_features)
        return iou_weight * iou_matrix + appearance_weight * appearance_matrix
    return iou_matrix


def assign_detections(
    tracked_boxes: Sequence[BBox],
    detections: Sequence[BBox],
    track_features: Sequence[np.ndarray] | None = None,
    detection_features: Sequence[np.ndarray] | None = None,
    min_iou: float = 0.0,
    appearance_weight: float = 0.3,
) -> Iterable[Tuple[int, int]]:
    if not tracked_boxes or not detections:
        return []
    similarity = combined_similarity(
        tracked_boxes,
        detections,
        track_features,
        detection_features,
        appearance_weight=appearance_weight,
        iou_weight=1.0 - appearance_weight,
    )
    cost = 1.0 - similarity
    rows, cols = linear_sum_assignment(cost)
    assignments: list[Tuple[int, int]] = []
    for track_idx, det_idx in zip(rows, cols):
        if similarity[track_idx, det_idx] >= min_iou:
            assignments.append((track_idx, det_idx))
    return assignments
