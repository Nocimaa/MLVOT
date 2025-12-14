"""
Kalman Filter implementation tailored for 2D single-object tracking.

The state vector is [x, y, vx, vy]^T and assumes constant acceleration
controlled by the provided acceleration inputs.
"""

from __future__ import annotations

import numpy as np



class KalmanFilter:
    """Simple 2D Kalman Filter with position/velocity state."""

    def __init__(
        self,
        dt: float,
        u_x: float,
        u_y: float,
        std_acc: float,
        x_std_meas: float,
        y_std_meas: float,
    ) -> None:
        self.dt = dt
        self.u = np.array([[u_x], [u_y]], dtype=float)

        self.A = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )

        dt2 = (dt**2) * 0.5
        self.B = np.array(
            [
                [dt2, 0],
                [0, dt2],
                [dt, 0],
                [0, dt],
            ],
            dtype=float,
        )

        self.H = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=float,
        )

        q = std_acc**2
        dt4 = (dt**4) / 4.0
        dt3 = (dt**3) / 2.0
        dt2 = dt**2
        self.Q = q * np.array(
            [
                [dt4, 0, dt3, 0],
                [0, dt4, 0, dt3],
                [dt3, 0, dt2, 0],
                [0, dt3, 0, dt2],
            ],
            dtype=float,
        )

        self.R = np.array(
            [
                [x_std_meas**2, 0],
                [0, y_std_meas**2],
            ],
            dtype=float,
        )

        self.x = np.zeros((4, 1), dtype=float)
        self.P = np.eye(self.A.shape[0], dtype=float)

    def predict(self, control_input: np.ndarray | None = None) -> np.ndarray:
        """Project the state ahead using the system dynamics."""
        if control_input is not None:
            control_input = np.asarray(control_input, dtype=float).reshape(2, 1)
            self.u = control_input

        self.x = self.A @ self.x + self.B @ self.u
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x.copy()

    def update(self, measurement: np.ndarray) -> np.ndarray:
        """Correct the state estimate using a new measurement."""
        z = np.asarray(measurement, dtype=float).reshape(2, 1)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ (z - self.H @ self.x)

        I = np.eye(self.A.shape[0])
        self.P = (I - K @ self.H) @ self.P
        return self.x.copy()
