"""Camera-IMU data loading and temporal synchronization via angular-rate cross-correlation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.signal import correlate


@dataclass
class ImuSample:
    t: np.ndarray        # (N,) seconds relative to IMU start
    acc: np.ndarray      # (N, 3) m/s^2
    gyro: np.ndarray     # (N, 3) rad/s


@dataclass
class SyncResult:
    frame_times: np.ndarray      # (M,) seconds in aligned timeline
    imu: ImuSample               # aligned so imu.t matches frame_times
    time_offset_sec: float       # dt added to raw camera time to match IMU clock
    sync_confidence: float       # normalized cross-correlation peak in [0, 1]
    cam_omega_mag: np.ndarray    # visual rotation speed magnitude (rad/s)
    imu_omega_mag: np.ndarray    # IMU gyro speed magnitude resampled at frame_times


def _parse_time_col(row: dict[str, str]) -> float:
    normalized = {
        str(key).strip().lower().replace("\ufeff", ""): value
        for key, value in row.items()
        if key is not None
    }
    if "t_sec" in normalized and normalized["t_sec"] != "":
        return float(normalized["t_sec"])
    if "seconds_elapsed" in normalized and normalized["seconds_elapsed"] != "":
        return float(normalized["seconds_elapsed"])
    if "time (s)" in normalized and normalized["time (s)"] != "":
        return float(normalized["time (s)"])
    if "time" in normalized and normalized["time"] != "":
        val = float(normalized["time"])
        # Heuristic: Sensor Logger `time` is epoch nanoseconds (~1e18)
        return val * 1e-9 if val > 1e12 else val
    raise KeyError(
        "IMU CSV must contain 't_sec', 'seconds_elapsed', 'time', or 'Time (s)'."
    )


def _parse_vector(row: dict[str, str], suffix: str) -> list[float]:
    normalized = {
        str(key).strip().lower().replace("\ufeff", ""): value
        for key, value in row.items()
        if key is not None
    }
    candidates = {
        "x": (
            "x",
            f"{suffix} x",
            f"{suffix} x (m/s^2)",
            f"{suffix} x (rad/s)",
        ),
        "y": (
            "y",
            f"{suffix} y",
            f"{suffix} y (m/s^2)",
            f"{suffix} y (rad/s)",
        ),
        "z": (
            "z",
            f"{suffix} z",
            f"{suffix} z (m/s^2)",
            f"{suffix} z (rad/s)",
        ),
    }
    result = []
    for axis in ("x", "y", "z"):
        key = next((name for name in candidates[axis] if name in normalized), None)
        if key is None:
            raise KeyError(f"IMU CSV is missing {axis}-axis column for {suffix}.")
        result.append(float(normalized[key]))
    return result


def load_imu_csv(session_dir: Path) -> ImuSample:
    """Load merged `imu.csv` or Sensor Logger's separate Accelerometer.csv + Gyroscope.csv."""
    merged = session_dir / "imu.csv"
    if merged.exists():
        t_list, acc_list, gyro_list = [], [], []
        with merged.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t_list.append(_parse_time_col(row))
                acc_list.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
                gyro_list.append([float(row["gx"]), float(row["gy"]), float(row["gz"])])
        t = np.asarray(t_list, dtype=float)
        t -= t[0]
        return ImuSample(t=t, acc=np.asarray(acc_list, dtype=float), gyro=np.asarray(gyro_list, dtype=float))

    acc_path = session_dir / "Accelerometer.csv"
    gyro_path = session_dir / "Gyroscope.csv"
    if not (acc_path.exists() and gyro_path.exists()):
        raise FileNotFoundError(
            f"Expected 'imu.csv' or 'Accelerometer.csv' + 'Gyroscope.csv' in {session_dir}"
        )

    def _read_sensor_logger(path: Path) -> tuple[np.ndarray, np.ndarray]:
        ts, vals = [], []
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ts.append(_parse_time_col(row))
                normalized_keys = {str(key).strip().lower(): key for key in row.keys() if key is not None}
                if "x" in normalized_keys:
                    vals.append([float(row[normalized_keys["x"]]),
                                 float(row[normalized_keys["y"]]),
                                 float(row[normalized_keys["z"]])])
                else:
                    suffix = "acceleration" if "accelerometer" in path.name.lower() else "gyroscope"
                    vals.append(_parse_vector(row, suffix))
        return np.asarray(ts, dtype=float), np.asarray(vals, dtype=float)

    t_acc, v_acc = _read_sensor_logger(acc_path)
    t_gyr, v_gyr = _read_sensor_logger(gyro_path)
    t0 = min(t_acc[0], t_gyr[0])
    t_acc -= t0
    t_gyr -= t0

    # Interpolate accelerometer onto gyroscope timestamps (or vice versa, whichever is denser)
    if len(t_gyr) >= len(t_acc):
        acc_interp = np.column_stack([np.interp(t_gyr, t_acc, v_acc[:, i]) for i in range(3)])
        return ImuSample(t=t_gyr, acc=acc_interp, gyro=v_gyr)
    gyro_interp = np.column_stack([np.interp(t_acc, t_gyr, v_gyr[:, i]) for i in range(3)])
    return ImuSample(t=t_acc, acc=v_acc, gyro=gyro_interp)


def load_frame_timestamps(session_dir: Path, video_path: Path) -> np.ndarray:
    """Load camera frame timestamps from frames.csv or fallback to video FPS metadata."""
    frames_csv = session_dir / "frames.csv"
    if frames_csv.exists():
        ts = []
        with frames_csv.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ts.append(float(row.get("t_sec", row.get("timestamp_sec", 0.0))))
        arr = np.asarray(ts, dtype=float)
        if len(arr) > 0:
            return arr - arr[0]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return np.arange(n_frames, dtype=float) / float(fps)


def estimate_camera_angular_speed(
    video_path: Path,
    frame_times: np.ndarray,
    camera_matrix: np.ndarray,
    max_frames: int = 300,
) -> np.ndarray:
    """Estimate visual angular speed magnitude ||omega_cam|| (rad/s) from optical flow."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    n = min(len(frame_times), max_frames)
    omega_mag = np.zeros(n, dtype=float)
    prev_gray = None
    prev_pts = None

    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            omega_mag = omega_mag[:k]
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None or prev_pts is None or len(prev_pts) < 30:
            prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=200, qualityLevel=0.01, minDistance=12)
            prev_gray = gray
            continue

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
        if next_pts is not None and status is not None:
            valid = status.reshape(-1) == 1
            p0 = prev_pts[valid].reshape(-1, 2)
            p1 = next_pts[valid].reshape(-1, 2)
            if len(p0) >= 12:
                E, mask = cv2.findEssentialMat(p0, p1, camera_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.5)
                if E is not None and E.shape == (3, 3):
                    _, R, _, _ = cv2.recoverPose(E, p0, p1, camera_matrix, mask=mask)
                    rvec, _ = cv2.Rodrigues(R)
                    dt = max(float(frame_times[k] - frame_times[k - 1]), 1e-4)
                    omega_mag[k] = float(np.linalg.norm(rvec) / dt)

        prev_gray = gray
        if k % 5 == 0 or next_pts is None:
            prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=200, qualityLevel=0.01, minDistance=12)
        else:
            prev_pts = next_pts[status.reshape(-1) == 1].reshape(-1, 1, 2)

    cap.release()
    return omega_mag


def synchronize_camera_imu(
    session_dir: Path,
    video_path: Path,
    camera_matrix: np.ndarray,
    max_lag_sec: float | None = None,
    manual_offset_sec: float | None = None,
) -> SyncResult:
    """Align camera timestamps with IMU via gyro vs visual angular-rate cross-correlation."""
    frame_times = load_frame_timestamps(session_dir, video_path)
    imu = load_imu_csv(session_dir)

    cam_omega = estimate_camera_angular_speed(video_path, frame_times, camera_matrix)
    n_sync = len(cam_omega)
    t_sync = frame_times[:n_sync]

    if manual_offset_sec is not None:
        best_dt = float(manual_offset_sec)
        confidence = 1.0
    else:
        grid_dt = 0.01  # 10 ms resolution
        cam_dur = float(t_sync[-1] - t_sync[0]) if len(t_sync) > 1 else 0.0
        imu_dur = float(imu.t[-1] - imu.t[0]) if len(imu.t) > 1 else 0.0
        if cam_dur < 1.0 or imu_dur < 1.0:
            best_dt, confidence = 0.0, 0.0
        else:
            cam_grid = np.arange(float(t_sync[0]), float(t_sync[-1]), grid_dt)
            imu_grid = np.arange(float(imu.t[0]), float(imu.t[-1]), grid_dt)
            cam_u = np.interp(cam_grid, t_sync, cam_omega)
            imu_mag_raw = np.linalg.norm(imu.gyro, axis=1)
            imu_u = np.interp(imu_grid, imu.t, imu_mag_raw)

            cam_z = cam_u - np.mean(cam_u)
            cam_norm = np.linalg.norm(cam_z) + 1e-9

            # Slide camera window over full IMU timeline using valid/full normalized correlation
            if len(imu_grid) >= len(cam_grid):
                lags = np.arange(0, len(imu_grid) - len(cam_grid) + 1) * grid_dt + (imu_grid[0] - cam_grid[0])
                raw_corr = correlate(imu_u, cam_z, mode="valid")
                # Local window energy of imu_u for proper normalized cross-correlation in [0, 1]
                imu_sq = np.cumsum(np.insert(imu_u ** 2, 0, 0.0))
                imu_sm = np.cumsum(np.insert(imu_u, 0, 0.0))
                w = len(cam_grid)
                win_energy = (imu_sq[w:] - imu_sq[:-w]) - ((imu_sm[w:] - imu_sm[:-w]) ** 2) / w
                denom = cam_norm * np.sqrt(np.maximum(win_energy, 1e-9))
                corr = raw_corr / denom
            else:
                imu_z = imu_u - np.mean(imu_u)
                denom = (cam_norm * np.linalg.norm(imu_z)) + 1e-9
                corr = correlate(imu_z, cam_z, mode="full") / denom
                lags = np.arange(-(len(cam_grid) - 1), len(imu_grid)) * grid_dt

            if max_lag_sec is not None:
                mask = np.abs(lags) <= max_lag_sec
                if np.any(mask):
                    corr = corr[mask]
                    lags = lags[mask]
            best_idx = int(np.argmax(corr))
            best_dt = float(lags[best_idx])
            confidence = float(np.clip(corr[best_idx], 0.0, 1.0))

    # Align so frame_times are expressed on the IMU timeline
    aligned_frame_times = frame_times + best_dt
    imu_mag_at_frames = np.interp(
        aligned_frame_times[:n_sync],
        imu.t,
        np.linalg.norm(imu.gyro, axis=1),
    )

    return SyncResult(
        frame_times=aligned_frame_times,
        imu=imu,
        time_offset_sec=best_dt,
        sync_confidence=confidence,
        cam_omega_mag=cam_omega,
        imu_omega_mag=imu_mag_at_frames,
    )


def slice_imu_between(imu: ImuSample, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return IMU timestamps, acc, gyro within [t0, t1] (with boundary endpoints)."""
    mask = (imu.t >= t0) & (imu.t <= t1)
    ts = imu.t[mask]
    acc = imu.acc[mask]
    gyr = imu.gyro[mask]
    if len(ts) == 0:
        idx = int(np.clip(np.searchsorted(imu.t, 0.5 * (t0 + t1)), 0, len(imu.t) - 1))
        return np.array([t0, t1]), np.vstack([imu.acc[idx], imu.acc[idx]]), np.vstack([imu.gyro[idx], imu.gyro[idx]])
    return ts, acc, gyr
