"""Constant-velocity Kalman filter for one box.

State: [cx, cy, w, h, vcx, vcy, vw, vh]. Velocities are pixels per SECOND and every
prediction takes the elapsed time, so the same settings work at any frame rate.
Noise is a fraction of the box height, so near and far targets are treated alike.
"""

import numpy as np

from .geometry import to_center, to_corners

MEASURE_STD = 0.05       # detector jitter, in box heights
ACCEL_CENTER = 0.5       # how fast a target may change velocity, in heights/s per sqrt(s)
ACCEL_SIZE = 0.15        # box size changes more slowly than position
START_SPEED_STD = 1.0    # unknown starting speed, in heights/s

H = np.eye(4, 8)         # we measure position and size, never velocity


class BoxFilter:
    def __init__(self, box: np.ndarray):
        self.x = np.concatenate([to_center(box), np.zeros(4)])
        height = self.x[3]
        std = np.array([2 * MEASURE_STD] * 4 + [START_SPEED_STD] * 2 + [START_SPEED_STD / 4] * 2)
        self.P = np.diag((std * height) ** 2)

    @property
    def box(self) -> np.ndarray:
        return to_corners(self.x[:4])

    def predict(self, dt: float) -> None:
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        accel = np.array([ACCEL_CENTER, ACCEL_CENTER, ACCEL_SIZE, ACCEL_SIZE]) * self.x[3]
        q = np.diag(accel**2)
        Q = np.block([[q * dt**3 / 3, q * dt**2 / 2], [q * dt**2 / 2, q * dt]])
        self.x = F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = F @ self.P @ F.T + Q

    def update(self, box: np.ndarray) -> None:
        R = np.eye(4) * (MEASURE_STD * self.x[3]) ** 2
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ (to_center(box) - H @ self.x)
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = (np.eye(8) - K @ H) @ self.P

    def freeze_size(self) -> None:
        """Stop the box growing or shrinking while nobody is measuring it."""
        self.x[6:8] = 0

    def warp(self, A: np.ndarray) -> None:
        """Move the state with the camera. A is the 2x3 map from last frame to this one."""
        M, shift = A[:, :2], A[:, 2]
        scale = np.sqrt(abs(np.linalg.det(M)))
        T = np.zeros((8, 8))
        T[0:2, 0:2] = T[4:6, 4:6] = M
        T[2:4, 2:4] = T[6:8, 6:8] = np.eye(2) * scale
        self.x = T @ self.x
        self.x[:2] += shift
        self.P = T @ self.P @ T.T
