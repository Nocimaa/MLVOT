from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List


@dataclass(frozen=True)
class DETDetection:
    frame: int
    det_id: int
    bb_left: float
    bb_top: float
    bb_width: float
    bb_height: float
    confidence: float
    x: float
    y: float
    z: float


def _parse_line(line: str) -> DETDetection:
    tokens = [token.strip() for token in line.split(",")]
    if len(tokens) < 10:
        raise ValueError("Each detection line requires 10 comma-separated values.")
    frame = int(float(tokens[0]))
    det_id = int(float(tokens[1]))
    bb_left, bb_top, bb_width, bb_height, confidence, x, y, z = (
        float(value) for value in tokens[2:10]
    )
    return DETDetection(
        frame=frame,
        det_id=det_id,
        bb_left=bb_left,
        bb_top=bb_top,
        bb_width=bb_width,
        bb_height=bb_height,
        confidence=confidence,
        x=x,
        y=y,
        z=z,
    )


def iter_detections(path: Path | str) -> Iterator[DETDetection]:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as stream:
        for raw_line in stream:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            yield _parse_line(stripped)


def load_detections(path: Path | str) -> List[DETDetection]:
    return list(iter_detections(path))
