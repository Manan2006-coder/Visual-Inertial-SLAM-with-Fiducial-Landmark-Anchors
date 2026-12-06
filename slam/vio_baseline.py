"""Baseline Visual-Inertial Odometry (VIO) estimator without ArUco landmark correction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from slam.sync import SyncResult, slice_imu_between


@dataclass
class VIOState:
    t: float
    p: np.ndarray          # (3,) position in world frame (m)
    v: np.ndarray          # (3,) velocity in world frame (m/s)
    R_wc: np.ndarray       # (3, 3) camera-to-world rotation
    b_a: np.ndarray        # (3,) accelerometer bias (m/s^2)
    b_g: np.ndarray        # (3,) gyroscope bias (rad/s)

    def as_se3(self) -> np.ndarray:
        T = np.eye(4, dtype=float)
        T[:3, :3] = self.R_wc
        T[:3, 3] = self.p
        return T


@dataclass
class VIOTrajectory:
    states: list[VIOState]
    inlier_counts: list[int]
    visual_flow_px: list[float]

    def poses_se3(self) -> list[np.ndarray]:
        return [s.as_se3() for s in self.states]

    def positions(self) -> np.ndarray:
        return np.array([s.p for s in self.states], dtype=float)

    def times(self) -> np.ndarray:
        return np.array([s.t for s in self.states], dtype=float)


def _gravity_align_rotation(acc_mean: np.ndarray) -> np.ndarray:
    """Compute rotation R_w_imu0 aligning initial measured gravity to world +Z=[0,0,1]."""
    g_dir = acc_mean / (np.linalg.norm(acc_mean) + 1e-9)
    z_world = np.array([0.0, 0.0, 1.0])
    v = np.cross(g_dir, z_world)
    c = float(np.dot(g_dir, z_world))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float)
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def run_vio_baseline(
    video_path: Path,
    sync: SyncResult,
    camera_matrix: np.ndarray,
    R_imu_from_cam: np.ndarray,
    nominal_walking_speed_mps: float = 0.75,
    max_frames: int | None = None,
) -> VIOTrajectory:
    """
    Estimate continuous 6-DoF platform trajectory using KLT visual tracking + IMU fusion.

    State vector at step k: x_k = [p_k, v_k, q_k, b_{a,k}, b_{w,k}]^T.
    Orientation fuses gyro integration with Essential-matrix visual rotation;
    position/velocity fuse inertial specific-force propagation with visual motion gating
    and Essential-matrix translation direction (without any ArUco landmark updates).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    K = np.asarray(camera_matrix, dtype=float)
    R_ic = np.asarray(R_imu_from_cam, dtype=float)
    R_ci = R_ic.T

    # Estimate initial static gyro bias & gravity vector from first 0.5 s of IMU
    init_mask = sync.imu.t <= (sync.imu.t[0] + 0.5)
    if np.sum(init_mask) < 5:
        init_mask = slice(0, min(20, len(sync.imu.t)))
    b_g = np.mean(sync.imu.gyro[init_mask], axis=0)
    acc0 = np.mean(sync.imu.acc[init_mask], axis=0)
    g_mag = float(np.linalg.norm(acc0))
    if g_mag < 3.0:
        # Sensor Logger "Accelerometer (Linear Acceleration)" already subtracts gravity
        g_world = np.zeros(3, dtype=float)
        R_w_imu = np.eye(3, dtype=float)
    else:
        if g_mag > 15.0:
            g_mag = 9.81
        g_world = np.array([0.0, 0.0, g_mag])
        R_w_imu = _gravity_align_rotation(acc0)
    R_wc = R_w_imu @ R_ic
    p = np.zeros(3, dtype=float)
    v = np.zeros(3, dtype=float)
    b_a = np.zeros(3, dtype=float)

    n_total = len(sync.frame_times)
    if max_frames is not None:
        n_total = min(n_total, max_frames)

    states: list[VIOState] = []
    inlier_counts: list[int] = []
    visual_flows: list[float] = []

    prev_gray = None
    prev_pts = None

    for k in range(n_total):
        ok, frame = cap.read()
        if not ok:
            break
        t_k = float(sync.frame_times[k])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if k == 0:
            states.append(
                VIOState(
                    t=t_k,
                    p=p.copy(),
                    v=v.copy(),
                    R_wc=R_wc.copy(),
                    b_a=b_a.copy(),
                    b_g=b_g.copy(),
                )
            )
            inlier_counts.append(0)
            visual_flows.append(0.0)
            prev_gray = gray
            prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=250, qualityLevel=0.01, minDistance=14)
            continue

        t_prev = float(sync.frame_times[k - 1])
        dt_frame = max(t_k - t_prev, 1e-4)

        # 1. Inertial propagation over [t_prev, t_k]
        ts, accs, gyrs = slice_imu_between(sync.imu, t_prev, t_k)
        R_imu_pred = R_w_imu.copy()
        v_pred = v.copy()
        p_pred = p.copy()

        for j in range(len(ts)):
            dt_i = (ts[j + 1] - ts[j]) if j + 1 < len(ts) else (dt_frame / max(len(ts), 1))
            dt_i = float(np.clip(dt_i, 1e-4, 0.05))
            omega = gyrs[j] - b_g
            R_imu_pred = R_imu_pred @ Rotation.from_rotvec(omega * dt_i).as_matrix()
            a_world = R_imu_pred @ (accs[j] - b_a) - g_world
            p_pred = p_pred + v_pred * dt_i + 0.5 * a_world * (dt_i ** 2)
            v_pred = v_pred + a_world * dt_i

        R_wc_pred = R_imu_pred @ R_ic

        # 2. Visual feature tracking (KLT + Essential matrix)
        n_inliers = 0
        flow_med = 0.0
        vis_dir_cam = None
        R_vis_rel = None

        if prev_pts is not None and len(prev_pts) >= 12:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
            if next_pts is not None and status is not None:
                valid = status.reshape(-1) == 1
                p0 = prev_pts[valid].reshape(-1, 2)
                p1 = next_pts[valid].reshape(-1, 2)
                if len(p0) >= 12:
                    flow_vecs = p1 - p0
                    flow_med = float(np.median(np.linalg.norm(flow_vecs, axis=1)))
                    if flow_med > 0.6:
                        E, mask = cv2.findEssentialMat(
                            p0, p1, K, method=cv2.RANSAC, prob=0.999, threshold=1.5
                        )
                        if E is not None and E.shape == (3, 3):
                            n_inliers, R_c1_c0, t_c1_c0, _ = cv2.recoverPose(E, p0, p1, K, mask=mask)
                            if n_inliers >= 12:
                                # recoverPose gives motion of frame k relative to k-1: x1 = R*x0 + t
                                # So camera relative motion C_{k-1} -> C_k is R_rel = R^T, dir = -R^T t
                                R_vis_rel = R_c1_c0.T
                                vis_dir_cam = -(R_c1_c0.T @ t_c1_c0.reshape(3))
                                norm_d = np.linalg.norm(vis_dir_cam)
                                if norm_d > 1e-6:
                                    vis_dir_cam /= norm_d

        # 3. Complementary Visual-Inertial state update
        if R_vis_rel is not None:
            R_wc_vis = R_wc @ R_vis_rel
            # Fuse visual & gyro orientation (gyro dominates high-rate; visual helps slow drift)
            dR_err = Rotation.from_matrix(R_wc_pred.T @ R_wc_vis).as_rotvec()
            R_wc = R_wc_pred @ Rotation.from_rotvec(0.20 * dR_err).as_matrix()
            R_w_imu = R_wc @ R_ci
            # Gentle online gyro bias correction
            b_g = b_g - 0.01 * (R_ic @ (dR_err / dt_frame))
        else:
            R_wc = R_wc_pred
            R_w_imu = R_imu_pred

        # Motion-gated velocity & position fusion (prevents quadratic IMU bias blow-up)
        if flow_med < 0.8:
            # Quasi-stationary zero-velocity update (ZUPT)
            v = 0.25 * v_pred
            p = 0.5 * p + 0.5 * p_pred
            b_a = 0.98 * b_a + 0.02 * (R_w_imu.T @ (R_w_imu @ accs[-1] - g_world))
        else:
            # Estimate metric speed bounded by IMU dynamics + walking prior
            imu_speed = float(np.linalg.norm(v_pred))
            visual_activity = float(np.clip(flow_med / 14.0, 0.15, 1.5))
            metric_speed = 0.4 * min(imu_speed, 2.0) + 0.6 * (nominal_walking_speed_mps * visual_activity)

            if vis_dir_cam is not None:
                v_vis = (R_wc @ vis_dir_cam) * metric_speed
                v = 0.35 * np.clip(v_pred, -2.5, 2.5) + 0.65 * v_vis
            else:
                v = np.clip(v_pred, -2.0, 2.0) * 0.85

            p = p + v * dt_frame

        states.append(
            VIOState(
                t=t_k,
                p=p.copy(),
                v=v.copy(),
                R_wc=R_wc.copy(),
                b_a=b_a.copy(),
                b_g=b_g.copy(),
            )
        )
        inlier_counts.append(int(n_inliers))
        visual_flows.append(flow_med)

        prev_gray = gray
        if k % 4 == 0 or prev_pts is None or n_inliers < 25:
            prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=250, qualityLevel=0.01, minDistance=14)
        else:
            prev_pts = next_pts[status.reshape(-1) == 1].reshape(-1, 1, 2)

    cap.release()
    return VIOTrajectory(states=states, inlier_counts=inlier_counts, visual_flow_px=visual_flows)
