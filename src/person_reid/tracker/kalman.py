"""8-state constant-velocity Kalman filter in bounding-box space (cx, cy, a, h)."""

from __future__ import annotations

import numpy as np
import scipy.linalg


class KalmanFilter:
    """Kalman filter for tracking bounding boxes in image space.

    State vector: [cx, cy, a, h, vx, vy, va, vh], where (cx, cy) is box center,
    a = width / height is aspect ratio, and h is height.
    """

    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim, dtype=np.float32)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float32)

        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    @staticmethod
    def xyxy_to_xyah(box_xyxy: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to [cx, cy, aspect_ratio, height]."""
        w = max(float(box_xyxy[2] - box_xyxy[0]), 1.0)
        h = max(float(box_xyxy[3] - box_xyxy[1]), 1.0)
        cx = float(box_xyxy[0]) + 0.5 * w
        cy = float(box_xyxy[1]) + 0.5 * h
        return np.array([cx, cy, w / h, h], dtype=np.float32)

    @staticmethod
    def xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
        """Convert [cx, cy, aspect_ratio, height] back to [x1, y1, x2, y2]."""
        cx, cy, a, h = float(xyah[0]), float(xyah[1]), max(float(xyah[2]), 1e-3), max(float(xyah[3]), 1.0)
        w = a * h
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)

    def initiate(self, measurement_xyah: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Create track state (mean, covariance) from an unassociated measurement."""
        mean_pos = measurement_xyah.astype(np.float32)
        mean_vel = np.zeros_like(mean_pos, dtype=np.float32)
        mean = np.r_[mean_pos, mean_vel]

        h = float(measurement_xyah[3])
        std = np.array(
            [
                2 * self._std_weight_position * h,
                2 * self._std_weight_position * h,
                1e-2,
                2 * self._std_weight_position * h,
                10 * self._std_weight_velocity * h,
                10 * self._std_weight_velocity * h,
                1e-5,
                10 * self._std_weight_velocity * h,
            ],
            dtype=np.float32,
        )
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter prediction step."""
        h = float(mean[3])
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel])).astype(np.float32)
        new_mean = self._motion_mat @ mean
        new_cov = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return new_mean, new_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement_xyah: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter measurement update step."""
        projected_mean = self._update_mat @ mean
        h = float(mean[3])
        innovation_std = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-1,
                self._std_weight_position * h,
            ],
            dtype=np.float32,
        )
        projected_cov = (
            self._update_mat @ covariance @ self._update_mat.T
            + np.diag(np.square(innovation_std))
        )

        chol_factor, lower = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            (covariance @ self._update_mat.T).T,
            check_finite=False,
        ).T
        innovation = measurement_xyah - projected_mean

        new_mean = mean + innovation @ kalman_gain.T
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean.astype(np.float32), new_cov.astype(np.float32)
