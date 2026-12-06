"""Persistent marker-map storage and cross-run camera relocalization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from slam.aruco_detector import MarkerObservation
from slam.graph_slam import GraphSLAMResult, run_aruco_graph_slam
from slam.se3 import average_se3, se3_inv


@dataclass
class RelocalizationResult:
    relocalized: bool
    reloc_frame_idx: int | None
    time_to_relocalize_sec: float | None
    matched_marker_ids: list[int]
    slam_result: GraphSLAMResult | None


def save_marker_map(marker_poses_se3: dict[int, np.ndarray], out_path: Path) -> Path:
    """Persist world-frame 6-DoF ArUco marker poses to JSON."""
    payload = {"markers": {}}
    for mid, T in sorted(marker_poses_se3.items()):
        euler = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
        payload["markers"][str(mid)] = {
            "T_world_marker": T.tolist(),
            "position_m": T[:3, 3].tolist(),
            "euler_xyz_deg": euler.tolist(),
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_marker_map(map_path: Path) -> dict[int, np.ndarray]:
    """Load persisted world-frame 6-DoF ArUco marker poses from JSON."""
    data = json.loads(map_path.read_text(encoding="utf-8"))
    return {
        int(mid): np.asarray(entry["T_world_marker"], dtype=float)
        for mid, entry in data.get("markers", {}).items()
    }


def relocalize_run(
    vio_poses_se3: list[np.ndarray],
    frame_times: np.ndarray,
    observations: list[MarkerObservation],
    saved_map_se3: dict[int, np.ndarray],
) -> RelocalizationResult:
    """
    Relocalize a repeat run against a previously saved marker map and refine trajectory.

    Returns time to first known-marker sighting, aligned initial frame, and optimized poses.
    """
    if not saved_map_se3 or not observations:
        return RelocalizationResult(False, None, None, [], None)

    by_frame: dict[int, list[MarkerObservation]] = {}
    for obs in observations:
        if obs.marker_id in saved_map_se3:
            by_frame.setdefault(obs.frame_idx, []).append(obs)

    if not by_frame:
        return RelocalizationResult(False, None, None, [], None)

    first_frame = min(by_frame.keys())
    first_obs = by_frame[first_frame]
    matched_ids = sorted({o.marker_id for o in first_obs})

    # Compute world camera pose at first relocalization frame: W_T_Ck = W_T_Mi * (Ck_T_Mi)^-1
    cam_estimates = [
        saved_map_se3[o.marker_id] @ se3_inv(o.T_cam_marker) for o in first_obs
    ]
    weights = [1.0 / max(1.0, o.reproj_error_px) for o in first_obs]
    T_wc_reloc = average_se3(cam_estimates, weights)

    # Shift entire VIO trajectory into the saved map's world frame
    T_align = T_wc_reloc @ se3_inv(vio_poses_se3[first_frame])
    aligned_vio = [T_align @ T for T in vio_poses_se3]

    # Run graph optimization keeping the saved marker poses anchored
    slam_res = run_aruco_graph_slam(
        vio_poses_se3=aligned_vio,
        observations=observations,
        anchor_poses_se3=saved_map_se3,
    )
    t_reloc = float(frame_times[first_frame] - frame_times[0]) if len(frame_times) > first_frame else 0.0

    return RelocalizationResult(
        relocalized=True,
        reloc_frame_idx=first_frame,
        time_to_relocalize_sec=t_reloc,
        matched_marker_ids=matched_ids,
        slam_result=slam_res,
    )
