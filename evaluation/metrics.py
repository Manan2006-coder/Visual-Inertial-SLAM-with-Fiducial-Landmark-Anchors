"""Quantitative evaluation metrics and comparison plotting (Section 9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def path_length(positions: np.ndarray) -> float:
    """Total Euclidean trajectory length in meters."""
    if len(positions) < 2:
        return 0.0
    diffs = np.diff(positions, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def compute_trajectory_metrics(
    est_positions: np.ndarray,
    gt_positions: np.ndarray | None = None,
    closed_loop: bool = False,
) -> dict[str, Any]:
    """
    Compute position RMSE, max error, endpoint drift, and drift per meter travelled.
    If `gt_positions` has fewer waypoints than `est_positions`, samples are matched by
    normalized path arc-length / time index for waypoint ground-truth evaluation.
    """
    est = np.asarray(est_positions, dtype=float)
    total_len = path_length(est)

    metrics: dict[str, Any] = {
        "num_poses": int(len(est)),
        "path_length_m": total_len,
    }

    if closed_loop and len(est) >= 2:
        end_drift = float(np.linalg.norm(est[-1] - est[0]))
        metrics["endpoint_drift_m"] = end_drift
        metrics["drift_per_meter"] = float(end_drift / max(total_len, 1e-6))

    if gt_positions is not None and len(gt_positions) >= 2:
        gt = np.asarray(gt_positions, dtype=float)
        # Resample ground truth to match est length along uniform normalized progress
        u_gt = np.linspace(0.0, 1.0, len(gt))
        u_est = np.linspace(0.0, 1.0, len(est))
        gt_resampled = np.column_stack([np.interp(u_est, u_gt, gt[:, i]) for i in range(3)])

        # Align initial origin if trajectory started in local VIO coordinates
        est_aligned = est - est[0] + gt_resampled[0]
        errors = np.linalg.norm(est_aligned - gt_resampled, axis=1)
        ep_drift = float(np.linalg.norm(est_aligned[-1] - gt_resampled[-1]))
        metrics.update(
            {
                "ate_rmse_m": float(np.sqrt(np.mean(errors ** 2))),
                "ate_mean_m": float(np.mean(errors)),
                "ate_max_m": float(np.max(errors)),
                "endpoint_drift_m": ep_drift,
                "drift_per_meter": float(ep_drift / max(total_len, 1e-6)),
                "per_step_errors_m": errors.tolist(),
            }
        )

    return metrics


def evaluate_marker_map(
    est_markers: dict[int, np.ndarray],
    gt_markers: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Compute per-marker and mean 3D Euclidean localization error against surveyed markers."""
    per_marker = {}
    errs = []
    for mid, p_gt in gt_markers.items():
        if mid in est_markers:
            e = float(np.linalg.norm(est_markers[mid] - p_gt))
            per_marker[str(mid)] = e
            errs.append(e)
    return {
        "evaluated_markers": len(errs),
        "mean_marker_pos_error_m": float(np.mean(errs)) if errs else None,
        "max_marker_pos_error_m": float(np.max(errs)) if errs else None,
        "per_marker_error_m": per_marker,
    }


def evaluate_session(session_dir: Path, ground_truth_path: Path | None = None, closed_loop: bool = False) -> dict[str, Any]:
    """Compare Baseline VIO vs ArUco-SLAM for a processed session and export report plots."""
    out_dir = session_dir / "output"
    traj = json.loads((out_dir / "trajectories.json").read_text(encoding="utf-8"))
    diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
    mmap = json.loads((out_dir / "marker_map.json").read_text(encoding="utf-8"))

    baseline_pos = np.asarray(traj["baseline_positions"], dtype=float)
    slam_pos = np.asarray(traj["slam_positions"], dtype=float)

    gt_pos = None
    gt_markers: dict[int, np.ndarray] = {}
    if ground_truth_path is not None and ground_truth_path.exists():
        gt_data = json.loads(ground_truth_path.read_text(encoding="utf-8"))
        if "trajectory_waypoints_m" in gt_data:
            gt_pos = np.asarray(gt_data["trajectory_waypoints_m"], dtype=float)
        for mid, coords in gt_data.get("markers_m", {}).items():
            gt_markers[int(mid)] = np.asarray(coords, dtype=float)

    base_metrics = compute_trajectory_metrics(baseline_pos, gt_pos, closed_loop=closed_loop)
    slam_metrics = compute_trajectory_metrics(slam_pos, gt_pos, closed_loop=closed_loop)

    est_markers = {int(k): np.asarray(v["position_m"], dtype=float) for k, v in mmap.get("markers", {}).items()}
    marker_eval = evaluate_marker_map(est_markers, gt_markers) if gt_markers else {}

    summary = {
        "session": session_dir.name,
        "baseline": {k: v for k, v in base_metrics.items() if k != "per_step_errors_m"},
        "aruco_slam": {k: v for k, v in slam_metrics.items() if k != "per_step_errors_m"},
        "marker_map_eval": marker_eval,
        "loop_closure_residual_before_m": diag.get("loop_closure_residual_before_m"),
        "loop_closure_residual_after_m": diag.get("loop_closure_residual_after_m"),
        "marker_detection_rate": diag.get("marker_detection_rate"),
        "processing_fps": diag.get("processing_fps"),
        "runtime_sec": diag.get("runtime_sec"),
    }
    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export clean publication-ready comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    ax0 = axes[0]
    ax0.plot(baseline_pos[:, 0], baseline_pos[:, 1], "r--", linewidth=1.8, label="Baseline VIO (no markers)")
    ax0.plot(slam_pos[:, 0], slam_pos[:, 1], "b-", linewidth=2.2, label="ArUco-Anchored SLAM")
    if gt_pos is not None:
        ax0.plot(gt_pos[:, 0], gt_pos[:, 1], "g:", linewidth=2.0, label="Ground Truth")
    if est_markers:
        mx = [p[0] for p in est_markers.values()]
        my = [p[1] for p in est_markers.values()]
        ax0.scatter(mx, my, c="orange", marker="s", s=70, edgecolors="black", label="Mapped ArUco")
        for mid, pos in est_markers.items():
            ax0.annotate(f"M{mid}", (pos[0], pos[1]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax0.set_title("Top-Down Trajectory & Landmark Map (XY)")
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.axis("equal")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    ax1 = axes[1]
    if "per_step_errors_m" in base_metrics and "per_step_errors_m" in slam_metrics:
        ax1.plot(base_metrics["per_step_errors_m"], "r--", label="Baseline VIO Error")
        ax1.plot(slam_metrics["per_step_errors_m"], "b-", label="ArUco-SLAM Error")
        ax1.set_title("Translational Error e_p(k) Over Frames")
        ax1.set_ylabel("Position Error (m)")
    else:
        b_disp = np.linalg.norm(baseline_pos - baseline_pos[0], axis=1)
        s_disp = np.linalg.norm(slam_pos - slam_pos[0], axis=1)
        ax1.plot(b_disp, "r--", label="Baseline Displacement")
        ax1.plot(s_disp, "b-", label="ArUco-SLAM Displacement")
        ax1.set_title("Displacement From Start Over Frames")
        ax1.set_ylabel("Distance from Origin (m)")
    ax1.set_xlabel("Frame Index k")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "comparison_plot.png", dpi=150)
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SLAM vs Baseline VIO.")
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=None)
    parser.add_argument("--closed-loop", action="store_true")
    args = parser.parse_args()
    res = evaluate_session(args.session, args.gt, closed_loop=args.closed_loop)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
