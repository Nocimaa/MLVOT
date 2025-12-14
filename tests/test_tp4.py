from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from tp4 import (
    DETDetection,
    TrackManager,
    assign_detections,
    appearance_similarity,
    iou,
    iter_detections,
    load_detections,
    similarity_matrix,
)


def _write_sample_file(path: Path) -> Path:
    content = textwrap.dedent(
        """\
        1, -1, 100, 150, 30, 40, 0.85, -1, -1, -1
        1, -1, 120, 160, 30, 35, 0.9, -1, -1, -1
        2, -1, 110, 145, 32, 42, 0.78, -1, -1, -1
        """
    )
    path.write_text(content, encoding="utf-8")
    return path


def test_detection_loader_and_iterator(tmp_path: Path) -> None:
    sample = tmp_path / "detections.txt"
    _write_sample_file(sample)

    loaded = load_detections(sample)
    assert len(loaded) == 3
    assert isinstance(loaded[0], DETDetection)
    assert loaded[0].confidence == 0.85
    iterated = list(iter_detections(sample))
    assert iterated == loaded


def test_appearance_similarity_cosine() -> None:
    feature = np.ones(1280, dtype=float)
    similarity = appearance_similarity([feature], [feature.copy()])
    assert similarity.shape == (1, 1)
    assert np.isclose(similarity[0, 0], 1.0)


def test_association_similarity_combines_iou_and_appearance() -> None:
    tracked = [(0, 0, 10, 10)]
    detections = [(0, 0, 10, 10)]
    features = [np.ones(1280, dtype=float)]

    matrix = similarity_matrix(tracked, detections)
    assert matrix[0, 0] == 1.0
    combined = assign_detections(
        tracked,
        detections,
        track_features=features,
        detection_features=features,
        min_iou=0.0,
        appearance_weight=0.5,
    )
    assert combined == [(0, 0)]


def test_track_manager_kalman_with_reid_features() -> None:
    manager = TrackManager(max_missed_frames=1, min_iou=0.0)
    feature = np.ones(1280, dtype=float)

    matches, unmatched_tracks, unmatched_detections = manager.update(
        [(0, 0, 5, 5)], [feature]
    )
    assert matches == []
    assert unmatched_tracks == []
    assert unmatched_detections == [0]
    assert len(manager.tracks) == 1

    matches, unmatched_tracks, unmatched_detections = manager.update(
        [(1, 1, 5, 5)], [feature]
    )
    assert matches == [(0, 0)]
    assert unmatched_tracks == []
    assert unmatched_detections == []
    assert manager.tracks[0].bbox == (1, 1, 5, 5)

    matches, unmatched_tracks, unmatched_detections = manager.update([], [])
    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_detections == []
    assert manager.tracks == []
