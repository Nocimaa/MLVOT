from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from tp3 import (
    DETDetection,
    TrackManager,
    assign_detections,
    iou,
    iter_detections,
    load_detections,
    similarity_matrix,
)


def _write_sample_file(path: Path) -> Path:
    content = textwrap.dedent(
        """\
        # sample detections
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


def test_association_similarity_and_assignment() -> None:
    tracked = [(0, 0, 10, 10), (20, 0, 10, 10)]
    detections = [(5, 5, 5, 5), (18, -2, 6, 6)]

    matrix = similarity_matrix(tracked, detections)
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] > matrix[0, 1]
    assert matrix[1, 1] > matrix[1, 0]
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0

    matches = assign_detections(tracked, detections, min_iou=0.0)
    assert (0, 0) in matches
    assert (1, 1) in matches
    assert len(matches) == 2


def test_track_manager_lifecycle() -> None:
    manager = TrackManager(max_missed_frames=1, min_iou=0.0)

    matches, unmatched_tracks, unmatched_detections = manager.update([(0, 0, 5, 5)])
    assert matches == []
    assert unmatched_tracks == []
    assert unmatched_detections == [0]
    assert len(manager.tracks) == 1
    assert manager.tracks[0].track_id == 1

    matches, unmatched_tracks, unmatched_detections = manager.update([(1, 1, 5, 5)])
    assert matches == [(0, 0)]
    assert unmatched_tracks == []
    assert unmatched_detections == []
    assert manager.tracks[0].bbox == (1, 1, 5, 5)

    matches, unmatched_tracks, unmatched_detections = manager.update([])
    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_detections == []
    assert manager.tracks == []
