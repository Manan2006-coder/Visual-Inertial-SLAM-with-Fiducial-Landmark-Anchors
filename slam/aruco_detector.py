"""ArUco marker detection and 6-DoF relative pose estimation (IPPE-Square)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


@dataclass
class MarkerObservation:
    frame_idx: int
    marker_id: int
    T_cam_marker: np.ndarray     # 4x4 homogeneous transform C_T_M
    reproj_error_px: float
    corners_px: np.ndarray       # (4, 2)


def rt_to_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


class ArucoPoseDetector:
    """Detect DICT_4X4_50 markers and solve planar square 6-DoF poses."""

    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        marker_size_m: float = 0.115,
        dictionary_id: int = cv2.aruco.DICT_4X4_50,
        max_reproj_px: float = 4.0,
        min_side_px: float = 18.0,
    ) -> None:
        self.K = np.asarray(camera_matrix, dtype=float)
        self.D = np.asarray(dist_coeffs, dtype=float).reshape(-1)
        self.marker_size_m = float(marker_size_m)
        self.max_reproj_px = float(max_reproj_px)
        self.min_side_px = float(min_side_px)

        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

        half = self.marker_size_m / 2.0
        # OpenCV ArUco corner order: top-left, top-right, bottom-right, bottom-left
        self.obj_points = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32,
        )

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        draw: bool = False,
        allowed_ids: Iterable[int] | None = None,
    ) -> tuple[list[MarkerObservation], np.ndarray | None]:
        """Detect markers in a frame, estimate C_T_M, and optionally return annotated BGR."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners_list, ids, _ = self.detector.detectMarkers(gray)
        annotated = frame_bgr.copy() if draw else None
        observations: list[MarkerObservation] = []

        if ids is None:
            return observations, annotated

        allowed_set = set(allowed_ids) if allowed_ids is not None else None
        for corners, mid_arr in zip(corners_list, ids):
            marker_id = int(mid_arr[0])
            if allowed_set is not None and marker_id not in allowed_set:
                continue

            pts_2d = corners.reshape(4, 2).astype(np.float32)
            # Filter tiny distant detections with noisy pose
            side_lengths = [np.linalg.norm(pts_2d[(i + 1) % 4] - pts_2d[i]) for i in range(4)]
            if min(side_lengths) < self.min_side_px:
                continue

            ok, rvec, tvec = cv2.solvePnP(
                self.obj_points,
                pts_2d,
                self.K,
                self.D,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok or float(tvec[2, 0]) <= 0.05:
                continue

            proj, _ = cv2.projectPoints(self.obj_points, rvec, tvec, self.K, self.D)
            reproj_err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - pts_2d, axis=1)))
            if reproj_err > self.max_reproj_px:
                continue

            R, _ = cv2.Rodrigues(rvec)
            T_cam_marker = rt_to_se3(R, tvec)
            observations.append(
                MarkerObservation(
                    frame_idx=frame_idx,
                    marker_id=marker_id,
                    T_cam_marker=T_cam_marker,
                    reproj_error_px=reproj_err,
                    corners_px=pts_2d,
                )
            )

            if annotated is not None:
                pts_int = pts_2d.astype(int).reshape(-1, 1, 2)
                cv2.polylines(annotated, [pts_int], True, (0, 255, 0), 2)
                cv2.drawFrameAxes(annotated, self.K, self.D, rvec, tvec, self.marker_size_m * 0.6)
                cx, cy = int(np.mean(pts_2d[:, 0])), int(np.mean(pts_2d[:, 1]))
                cv2.putText(
                    annotated,
                    f"ID {marker_id} ({reproj_err:.1f}px)",
                    (cx - 35, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

        return observations, annotated
