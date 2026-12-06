"""Camera intrinsic calibration and static IMU bias/gravity verification."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# Standard Android rear-camera to Android IMU body rotation matrices R_IC
# (v_imu = R_IC @ v_cam).
# Android IMU frame (device held upright in portrait facing user):
#   +X_imu: right edge, +Y_imu: top edge, +Z_imu: out of screen toward user.
# OpenCV Camera frame (+X_c right in image, +Y_c down in image, +Z_c forward out of rear camera):
# - Landscape-Left (phone rotated 90 deg CCW from portrait, top edge on left, USB on right):
#     +X_c -> +Y_imu (Wait: top is left? No: top edge points left = -X_c! Let's derive cleanly:)
#     Landscape-Left (natural landscape, top of phone points LEFT):
#       image right (+X_c) = phone bottom (-Y_imu)
#       image down  (+Y_c) = phone right (+X_imu) ... wait:
#     Let's define both standard orientations explicitly and verify via gravity alignment:
ORIENTATION_MATRICES = {
    # Portrait upright: +X_c -> +X_imu, +Y_c -> -Y_imu, +Z_c -> -Z_imu
    "portrait": np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    ),
    # Landscape-left (phone rotated 90 deg CCW so top edge is on the left):
    #   image right (+X_c) = -Y_imu, image down (+Y_c) = -X_imu, image forward (+Z_c) = -Z_imu
    "landscape_left": np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    ),
    # Landscape-right (phone rotated 90 deg CW so top edge is on the right):
    #   image right (+X_c) = +Y_imu, image down (+Y_c) = +X_imu, image forward (+Z_c) = -Z_imu
    "landscape_right": np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    ),
}


def extract_sharp_checkerboard_frames(
    video_path: Path,
    pattern_size: tuple[int, int] = (9, 6),
    stride: int = 10,
    max_frames: int = 35,
    min_sharpness: float = 40.0,
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int]]:
    """Sample sharp frames with detectable chessboard corners from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open calibration video: {video_path}")

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2)

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    idx = 0
    while len(imgpoints) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride != 0:
            idx += 1
            continue
        idx += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])

        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < min_sharpness:
            continue

        found, corners = cv2.findChessboardCorners(
            gray,
            pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found:
            continue

        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints.append(refined)

    cap.release()
    if img_size is None or len(imgpoints) < 5:
        raise RuntimeError(
            f"Found only {len(imgpoints)} valid checkerboard frames (need >= 5)."
        )
    return objpoints, imgpoints, img_size


def calibrate_camera_from_video(
    video_path: Path,
    square_size_m: float = 0.024,
    pattern_size: tuple[int, int] = (9, 6),
    stride: int = 10,
    max_frames: int = 35,
    orientation: str = "landscape_left",
) -> dict[str, Any]:
    """Run OpenCV camera calibration on a video and return calibration dictionary."""
    objpoints, imgpoints, img_size = extract_sharp_checkerboard_frames(
        video_path=video_path,
        pattern_size=pattern_size,
        stride=stride,
        max_frames=max_frames,
    )
    scaled_obj = [o * float(square_size_m) for o in objpoints]
    rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        scaled_obj, imgpoints, img_size, None, None
    )

    per_view_errors = []
    for obj, img, rvec, tvec in zip(scaled_obj, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rvec, tvec, mtx, dist)
        err = float(cv2.norm(img, proj, cv2.NORM_L2) / np.sqrt(len(proj)))
        per_view_errors.append(err)

    r_ic = ORIENTATION_MATRICES.get(orientation, ORIENTATION_MATRICES["landscape_left"])

    return {
        "image_width": img_size[0],
        "image_height": img_size[1],
        "pattern_cols": pattern_size[0],
        "pattern_rows": pattern_size[1],
        "square_size_m": float(square_size_m),
        "frames_used": len(imgpoints),
        "rms_reprojection_error_px": float(rms),
        "mean_per_view_error_px": float(np.mean(per_view_errors)),
        "camera_matrix": mtx.tolist(),
        "dist_coeffs": dist.reshape(-1).tolist(),
        "phone_orientation": orientation,
        "R_imu_from_cam": r_ic.tolist(),
    }


def estimate_static_imu_bias(imu_csv_path: Path, max_seconds: float = 5.0) -> dict[str, Any]:
    """Estimate initial gyro bias and gravity magnitude from a stationary IMU clip."""
    times, acc, gyro = [], [], []
    with imu_csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        t0 = None
        for row in reader:
            t = float(row.get("t_sec", row.get("seconds_elapsed", 0.0)))
            if t0 is None:
                t0 = t
            if t - t0 > max_seconds:
                break
            times.append(t)
            acc.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
            gyro.append([float(row["gx"]), float(row["gy"]), float(row["gz"])])

    acc_arr = np.asarray(acc, dtype=float)
    gyro_arr = np.asarray(gyro, dtype=float)
    g_mean = np.mean(acc_arr, axis=0)
    return {
        "samples": len(times),
        "gyro_bias_rad_s": np.mean(gyro_arr, axis=0).tolist(),
        "gyro_std_rad_s": np.std(gyro_arr, axis=0).tolist(),
        "accel_mean_m_s2": g_mean.tolist(),
        "gravity_norm_m_s2": float(np.linalg.norm(g_mean)),
    }


def save_calibration(calib: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    return out_path


def load_calibration(calib_path: Path) -> dict[str, Any]:
    return json.loads(calib_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Moto G64 5G camera from checkerboard video.")
    parser.add_argument("--video", type=Path, required=True, help="Path to checkerboard .mp4 video")
    parser.add_argument("--square-mm", type=float, default=24.0, help="Measured checkerboard square size in mm")
    parser.add_argument("--cols", type=int, default=9, help="Inner corners horizontally")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners vertically")
    parser.add_argument("--orientation", choices=list(ORIENTATION_MATRICES), default="landscape_left")
    parser.add_argument("--out", type=Path, default=Path("calibration/calib.json"))
    args = parser.parse_args()

    calib = calibrate_camera_from_video(
        video_path=args.video,
        square_size_m=args.square_mm / 1000.0,
        pattern_size=(args.cols, args.rows),
        orientation=args.orientation,
    )
    save_calibration(calib, args.out)
    print(f"Saved calibration to {args.out}")
    print(f"Frames used: {calib['frames_used']}, RMS error: {calib['rms_reprojection_error_px']:.4f} px")


if __name__ == "__main__":
    main()
