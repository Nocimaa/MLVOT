"""
Basic unit tests for the TP1 Kalman filter implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from tp1.KalmanFilter import KalmanFilter


def test_predict_initial_state_advances_with_control() -> None:
    kalman = KalmanFilter(dt=0.1, u_x=1.0, u_y=-1.0, std_acc=0.5, x_std_meas=0.1, y_std_meas=0.1)

    predicted = kalman.predict()

    assert predicted.shape == (4, 1)
    assert np.isclose(predicted[0, 0], 0.005)  # 0.5 * dt^2 * u_x
    assert np.isclose(predicted[1, 0], -0.005)  # 0.5 * dt^2 * u_y
    assert np.isclose(predicted[2, 0], 0.1)  # dt * u_x
    assert np.isclose(predicted[3, 0], -0.1)  # dt * u_y


def test_update_moves_state_toward_measurement() -> None:
    kalman = KalmanFilter(dt=0.1, u_x=0.0, u_y=0.0, std_acc=0.1, x_std_meas=0.1, y_std_meas=0.1)
    kalman.predict()
    measurement = np.array([[10.0], [20.0]])

    updated = kalman.update(measurement)

    assert updated.shape == (4, 1)
    assert updated[0, 0] > 0  # moved toward measurement
    assert updated[1, 0] > 0
    assert abs(updated[0, 0]) < 10  # not fully equal because of prior and Kalman gain
    assert abs(updated[1, 0]) < 20
