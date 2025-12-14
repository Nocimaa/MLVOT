from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort


class ReIDEncoder:
    def __init__(
        self,
        model_path: Path | str = "assets/reid_osnet_x025_market1501.onnx",
        providers: Sequence[str] | None = None,
    ):
        self.model_path = Path(model_path)
        self.providers = providers or ort.get_available_providers()
        self.session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.roi_size = (128, 64)
        self.means = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.stds = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.feature_dim = self.session.get_outputs()[0].shape[-1]

    def _preprocess(self, patch: np.ndarray) -> np.ndarray:
        roi_input = cv2.resize(patch, (self.roi_size[1], self.roi_size[0]))
        roi_input = cv2.cvtColor(roi_input, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        roi_input = (roi_input - self.means) / self.stds
        return np.transpose(roi_input, (2, 0, 1)).astype(np.float32)

    def extract_features(self, patches: Sequence[np.ndarray]) -> np.ndarray:
        if not patches:
            return np.zeros((0, self.feature_dim), dtype=float)
        preprocessed = np.stack([self._preprocess(patch) for patch in patches])
        outputs = self.session.run([self.output_name], {self.input_name: preprocessed})[0]
        norms = np.linalg.norm(outputs, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return outputs / norms
