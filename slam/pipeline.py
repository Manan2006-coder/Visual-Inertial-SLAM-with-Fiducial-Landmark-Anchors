"""End-to-end Visual-Inertial SLAM pipeline runner for CLI and Web UI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from calibration.calibrate import load_calibration
from slam.aruco_detector import ArucoPoseDetector, MarkerObservation
from slam.graph_slam import run_aruco_graph_slam
from slam.relocalizer import load_marker_map, relocalize_run, save_marker_map
from slam.se3 import se3_inv
from slam.sync import synchronize_camera_imu
from slam.vio_baseline import run_vio_baseline


def _find_video(session_dir: Path) -> Path:
    for ext in (".mp4", ".mov", ".avi", ".mkv"):
        candidates = sorted(session_dir.glob(f"*{ext}"))
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"No video file (.mp4/.mov/.avi/.mkv) found in {session_dir}")


def _detect_video_aruco(
    video_path: Path,
    detector: ArucoPoseDetector,
    max_frames: int | None = None,
    preview_dir: Path | None = None,
    max_previews: int = 8,
) -> tuple[list[MarkerObservation], int, list[str]]:
    """Run ArUco detector across all frames and export annotated sample frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    observations: list[MarkerObservation] = []
    preview_files: list[str] = []
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for old in preview_dir.glob("preview_*.jpg"):
            old.unlink()

    frame_idx = 0
    while max_frames is None or frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        need_preview = preview_dir is not None and len(preview_files) < max_previews
        obs_list, annotated = detector.detect_frame(frame, frame_idx=frame_idx, draw=need_preview)
        observations.extend(obs_list)

        if need_preview and obs_list and annotated is not None and (frame_idx % 8 == 0 or len(preview_files) == 0):
            fname = f"preview_f{frame_idx:04d}.jpg"
            cv2.imwrite(str(preview_dir / fname), annotated)
            preview_files.append(fname)

        frame_idx += 1

    cap.release()
    return observations, frame_idx, preview_files


def run_session_pipeline(
    session_dir: Path,
    calib_path: Path,
    mode: str = "slam",
    marker_size_m: float = 0.115,
    anchor_map_path: Path | None = None,
    anchor_marker_id: int | None = 0,
    manual_sync_offset_sec: float | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """
    Execute sync -> Baseline VIO -> ArUco Detection -> Factor-Graph SLAM / Relocalization.

    Outputs JSON artifacts under `session_dir/output/` and returns the diagnostics summary.
    """
    t_start = time.perf_counter()
    video_path = _find_video(session_dir)
    calib = load_calibration(calib_path)
    K = np.asarray(calib["camera_matrix"], dtype=float)
    D = np.asarray(calib["dist_coeffs"], dtype=float)
    R_ic = np.asarray(calib["R_imu_from_cam"], dtype=float)

    out_dir = session_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Temporal Synchronization
    sync = synchronize_camera_imu(
        session_dir=session_dir,
        video_path=video_path,
        camera_matrix=K,
        manual_offset_sec=manual_sync_offset_sec,
    )

    # 2. Baseline VIO (without marker corrections)
    vio_traj = run_vio_baseline(
        video_path=video_path,
        sync=sync,
        camera_matrix=K,
        R_imu_from_cam=R_ic,
        max_frames=max_frames,
    )
    vio_poses = vio_traj.poses_se3()
    n_processed = len(vio_poses)

    # 3. ArUco Detection
    detector = ArucoPoseDetector(K, D, marker_size_m=marker_size_m)
    observations, _, preview_files = _detect_video_aruco(
        video_path=video_path,
        detector=detector,
        max_frames=n_processed,
        preview_dir=out_dir / "previews",
    )

    # 4. Anchor / Map setup & Graph Optimization
    anchor_poses: dict[int, np.ndarray] = {}
    if anchor_map_path is not None and anchor_map_path.exists():
        anchor_poses = load_marker_map(anchor_map_path)
    elif anchor_marker_id is not None:
        # Pin specified anchor marker at room origin [0, 0, 0] facing -Y or aligned with first sight
        for obs in observations:
            if obs.marker_id == anchor_marker_id:
                anchor_poses[anchor_marker_id] = vio_poses[obs.frame_idx] @ obs.T_cam_marker
                break

    reloc_info: dict[str, Any] = {"relocalized": False, "time_to_relocalize_sec": None, "matched_ids": []}
    if mode == "baseline":
        slam_poses = vio_poses
        marker_poses: dict[int, np.ndarray] = {}
        lc_before = lc_after = init_cost = final_cost = 0.0
        opt_iters = 0
    elif mode == "relocalize":
        if not anchor_poses:
            raise ValueError("Relocalization mode requires an existing anchor_map_path.")
        reloc_res = relocalize_run(
            vio_poses_se3=vio_poses,
            frame_times=sync.frame_times[:n_processed],
            observations=observations,
            saved_map_se3=anchor_poses,
        )
        reloc_info = {
            "relocalized": reloc_res.relocalized,
            "reloc_frame_idx": reloc_res.reloc_frame_idx,
            "time_to_relocalize_sec": reloc_res.time_to_relocalize_sec,
            "matched_ids": reloc_res.matched_marker_ids,
        }
        if reloc_res.slam_result is not None:
            slam_poses = reloc_res.slam_result.poses_se3
            marker_poses = reloc_res.slam_result.marker_poses_se3
            lc_before = reloc_res.slam_result.loop_closure_residual_before_m
            lc_after = reloc_res.slam_result.loop_closure_residual_after_m
            init_cost = reloc_res.slam_result.initial_cost
            final_cost = reloc_res.slam_result.final_cost
            opt_iters = reloc_res.slam_result.optimizer_iterations
        else:
            slam_poses = vio_poses
            marker_poses = anchor_poses
            lc_before = lc_after = init_cost = final_cost = 0.0
            opt_iters = 0
    else:
        slam_res = run_aruco_graph_slam(
            vio_poses_se3=vio_poses,
            observations=observations,
            anchor_poses_se3=anchor_poses,
        )
        slam_poses = slam_res.poses_se3
        marker_poses = slam_res.marker_poses_se3
        lc_before = slam_res.loop_closure_residual_before_m
        lc_after = slam_res.loop_closure_residual_after_m
        init_cost = slam_res.initial_cost
        final_cost = slam_res.final_cost
        opt_iters = slam_res.optimizer_iterations

    # Align baseline to SLAM's initial frame so both start at the same origin for fair plot comparison
    if slam_poses and vio_poses:
        shift = slam_poses[0] @ se3_inv(vio_poses[0])
        aligned_vio_poses = [shift @ T for T in vio_poses]
    else:
        aligned_vio_poses = vio_poses

    runtime_sec = time.perf_counter() - t_start
    frames_with_markers = len({obs.frame_idx for obs in observations})
    detection_rate = float(frames_with_markers / max(n_processed, 1))

    # Persist outputs
    save_marker_map(marker_poses, out_dir / "marker_map.json")
    (out_dir / "trajectories.json").write_text(
        json.dumps(
            {
                "times_sec": sync.frame_times[:n_processed].tolist(),
                "baseline_positions": [T[:3, 3].tolist() for T in aligned_vio_poses],
                "slam_positions": [T[:3, 3].tolist() for T in slam_poses],
                "baseline_poses": [T.tolist() for T in aligned_vio_poses],
                "slam_poses": [T.tolist() for T in slam_poses],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    diagnostics = {
        "session": session_dir.name,
        "mode": mode,
        "frames_processed": n_processed,
        "imu_samples": len(sync.imu.t),
        "imu_rate_hz": float(len(sync.imu.t) / max(sync.imu.t[-1] - sync.imu.t[0], 1e-6)),
        "sync_offset_sec": sync.time_offset_sec,
        "sync_confidence": sync.sync_confidence,
        "marker_detections_total": len(observations),
        "unique_markers_mapped": sorted(marker_poses.keys()),
        "frames_with_markers": frames_with_markers,
        "marker_detection_rate": detection_rate,
        "mean_reproj_error_px": float(np.mean([o.reproj_error_px for o in observations])) if observations else 0.0,
        "loop_closure_residual_before_m": lc_before,
        "loop_closure_residual_after_m": lc_after,
        "optimizer_initial_cost": init_cost,
        "optimizer_final_cost": final_cost,
        "optimizer_iterations": opt_iters,
        "runtime_sec": runtime_sec,
        "processing_fps": float(n_processed / max(runtime_sec, 1e-6)),
        "preview_images": preview_files,
        "relocalization": reloc_info,
    }
    (out_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IE415 Visual-Inertial SLAM pipeline.")
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--calib", type=Path, default=Path("calibration/calib.json"))
    parser.add_argument("--mode", choices=["baseline", "slam", "relocalize"], default="slam")
    parser.add_argument("--marker-mm", type=float, default=115.0)
    parser.add_argument("--anchor-map", type=Path, default=None)
    parser.add_argument("--anchor-id", type=int, default=0)
    args = parser.parse_args()

    diag = run_session_pipeline(
        session_dir=args.session,
        calib_path=args.calib,
        mode=args.mode,
        marker_size_m=args.marker_mm / 1000.0,
        anchor_map_path=args.anchor_map,
        anchor_marker_id=args.anchor_id,
    )
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
