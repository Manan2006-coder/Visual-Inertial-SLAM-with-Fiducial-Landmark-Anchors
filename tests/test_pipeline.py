"""End-to-end synthetic test validating sync, VIO baseline, ArUco detection, Graph SLAM, relocalization, evaluation, and FastAPI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from evaluation.metrics import evaluate_session
from slam.pipeline import run_session_pipeline
from slam.se3 import se3_inv
from slam.sync import load_imu_csv


def test_sensor_logger_named_csv_headers(tmp_path: Path) -> None:
    with (tmp_path / "Accelerometer.csv").open("w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["Time (s)", "Acceleration x (m/s^2)", "Acceleration y (m/s^2)", "Acceleration z (m/s^2)"])
        cw.writerow([0.1, 1.0, 2.0, 9.8])
        cw.writerow([0.2, 1.1, 2.1, 9.7])

    with (tmp_path / "Gyroscope.csv").open("w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["Time (s)", "Gyroscope x (rad/s)", "Gyroscope y (rad/s)", "Gyroscope z (rad/s)"])
        cw.writerow([0.1, 0.01, 0.02, 0.03])
        cw.writerow([0.2, 0.11, 0.12, 0.13])

    imu = load_imu_csv(tmp_path)
    assert imu.t.shape == (2,)
    assert imu.acc.shape == (2, 3)
    assert imu.gyro.shape == (2, 3)
    np.testing.assert_allclose(imu.acc[0], [1.0, 2.0, 9.8])
    np.testing.assert_allclose(imu.gyro[1], [0.11, 0.12, 0.13])


def _make_synthetic_session(session_dir: Path, calib_path: Path, reverse_start: bool = False) -> Path:
    """Render a synthetic 60-frame walking loop viewing 4 ArUco wall markers + matching IMU."""
    session_dir.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    fx = fy = 520.0
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    D = np.zeros(5, dtype=float)
    R_ic = np.eye(3, dtype=float)

    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(
        json.dumps(
            {
                "image_width": w,
                "image_height": h,
                "square_size_m": 0.024,
                "rms_reprojection_error_px": 0.1,
                "camera_matrix": K.tolist(),
                "dist_coeffs": D.tolist(),
                "phone_orientation": "portrait",
                "R_imu_from_cam": R_ic.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Place 4 markers in front of a textured background at Z = 2.5 m
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_size = 0.25
    half = marker_size / 2.0
    # Marker centers in world frame (camera looks along +Z_W here for simple synthetic rendering)
    markers_world = {
        0: np.array([0.0, 0.0, 2.5]),
        1: np.array([1.2, 0.0, 2.5]),
        2: np.array([1.2, 0.8, 2.5]),
        3: np.array([0.0, 0.8, 2.5]),
    }

    # Pre-generate high-res marker textures
    tex_px = 200
    marker_imgs = {
        mid: cv2.aruco.generateImageMarker(aruco_dict, mid, tex_px) for mid in markers_world
    }

    # Background textured wall features so KLT optical flow tracks robustly
    rng = np.random.default_rng(42)
    wall_pts = rng.uniform([-2.0, -1.5], [3.0, 2.2], size=(80, 2))
    wall_pts_3d = np.column_stack([wall_pts, np.full(len(wall_pts), 2.55)])

    n_frames = 50
    fps = 20.0
    ts_frames = np.arange(n_frames) / fps
    # Smooth rectangular camera trajectory in XY plane looking at +Z
    angles = np.linspace(0.0, 2.0 * np.pi, n_frames)
    if reverse_start:
        angles = np.roll(angles, 15)
    gt_positions = np.column_stack(
        [0.4 + 0.5 * np.cos(angles), 0.3 + 0.35 * np.sin(angles), np.zeros(n_frames)]
    )

    video_path = session_dir / "video.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    for k in range(n_frames):
        img = np.full((h, w, 3), 235, dtype=np.uint8)
        cam_p = gt_positions[k]
        # Camera pose: identity rotation looking along +Z_W
        R_wc = np.eye(3)
        rvec_w = np.zeros(3)
        tvec_w = -R_wc.T @ cam_p

        # Draw textured dots on wall for optical flow
        proj_wall, _ = cv2.projectPoints(wall_pts_3d, rvec_w, tvec_w, K, D)
        for pt in proj_wall.reshape(-1, 2):
            px, py = int(round(pt[0])), int(round(pt[1]))
            if 5 <= px < w - 5 and 5 <= py < h - 5:
                cv2.circle(img, (px, py), 3, (80, 80, 80), -1)

        # Warp each ArUco marker into camera image
        for mid, center in markers_world.items():
            corners_3d = np.array(
                [
                    center + [-half, -half, 0.0],
                    center + [half, -half, 0.0],
                    center + [half, half, 0.0],
                    center + [-half, half, 0.0],
                ],
                dtype=np.float32,
            )
            proj_c, _ = cv2.projectPoints(corners_3d, rvec_w, tvec_w, K, D)
            dst = proj_c.reshape(4, 2).astype(np.float32)
            src = np.array([[0, 0], [tex_px - 1, 0], [tex_px - 1, tex_px - 1], [0, tex_px - 1]], dtype=np.float32)
            H_mat = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(marker_imgs[mid], H_mat, (w, h), borderValue=255)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, dst.astype(int), 255)
            img[mask > 0] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[mask > 0]

        writer.write(img)
    writer.release()

    with (session_dir / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["frame_idx", "t_sec"])
        for i, t in enumerate(ts_frames):
            cw.writerow([i, f"{t:.6f}"])

    # Write 100 Hz synthetic IMU with slight bias
    t_imu = np.arange(0.0, ts_frames[-1] + 0.05, 0.01)
    with (session_dir / "imu.csv").open("w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["t_sec", "ax", "ay", "az", "gx", "gy", "gz"])
        for t in t_imu:
            cw.writerow([f"{t:.6f}", "0.02", "-0.01", "9.81", "0.001", "-0.002", "0.001"])

    gt_path = session_dir / "ground_truth.json"
    gt_path.write_text(
        json.dumps(
            {
                "trajectory_waypoints_m": gt_positions.tolist(),
                "markers_m": {str(mid): pos.tolist() for mid, pos in markers_world.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return gt_path


def test_full_slam_relocalization_and_api(tmp_path: Path) -> None:
    calib_path = tmp_path / "calib.json"
    s1 = tmp_path / "exp3_loop"
    gt1 = _make_synthetic_session(s1, calib_path, reverse_start=False)

    diag = run_session_pipeline(
        session_dir=s1,
        calib_path=calib_path,
        mode="slam",
        marker_size_m=0.25,
        anchor_marker_id=0,
        manual_sync_offset_sec=0.0,
    )
    assert diag["frames_processed"] == 50
    assert len(diag["unique_markers_mapped"]) >= 3
    assert diag["loop_closure_residual_after_m"] <= diag["loop_closure_residual_before_m"] + 1e-4

    eval_sum = evaluate_session(s1, ground_truth_path=gt1, closed_loop=True)
    assert eval_sum["aruco_slam"]["ate_rmse_m"] < 0.25
    assert (s1 / "output" / "comparison_plot.png").exists()

    # Repeat run relocalization against exp3's saved marker map
    s2 = tmp_path / "exp4_repeat"
    _make_synthetic_session(s2, calib_path, reverse_start=True)
    diag2 = run_session_pipeline(
        session_dir=s2,
        calib_path=calib_path,
        mode="relocalize",
        marker_size_m=0.25,
        anchor_map_path=s1 / "output" / "marker_map.json",
        manual_sync_offset_sec=0.0,
    )
    assert diag2["relocalization"]["relocalized"] is True
    assert diag2["relocalization"]["reloc_frame_idx"] == 0


def test_fastapi_endpoints() -> None:
    from app.server import app

    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "IE415 Visual" in r.text

    rs = client.get("/api/status")
    assert rs.status_code == 200
    assert "laptop_ip" in rs.json()
