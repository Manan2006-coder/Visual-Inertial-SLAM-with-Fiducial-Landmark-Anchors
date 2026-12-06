"""Joint pose-and-landmark SE(3) factor-graph SLAM with ArUco anchor & loop-closure constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from slam.aruco_detector import MarkerObservation
from slam.se3 import (
    average_se3,
    interpolate_se3,
    se3_inv,
    se3_relative_residual,
    se3_to_vec6,
    vec6_to_se3,
)


@dataclass
class GraphSLAMResult:
    poses_se3: list[np.ndarray]            # Full-rate W_T_Ck (N, 4, 4)
    marker_poses_se3: dict[int, np.ndarray]  # Optimized W_T_Mi per marker ID
    keyframe_indices: list[int]
    initial_cost: float
    final_cost: float
    loop_closure_residual_before_m: float
    loop_closure_residual_after_m: float
    num_marker_factors: int
    optimizer_iterations: int


def _compute_loop_closure_residual(
    poses: list[np.ndarray],
    marker_poses: dict[int, np.ndarray],
    observations: list[MarkerObservation],
) -> float:
    """Mean 3D landmark re-observation position discrepancy ||W_T_Ck * Ck_T_Mi - W_T_Mi||."""
    errs = []
    for obs in observations:
        if obs.frame_idx < len(poses) and obs.marker_id in marker_poses:
            pred_marker = poses[obs.frame_idx] @ obs.T_cam_marker
            errs.append(float(np.linalg.norm(pred_marker[:3, 3] - marker_poses[obs.marker_id][:3, 3])))
    return float(np.mean(errs)) if errs else 0.0


def run_aruco_graph_slam(
    vio_poses_se3: list[np.ndarray],
    observations: list[MarkerObservation],
    anchor_poses_se3: dict[int, np.ndarray] | None = None,
    keyframe_stride: int = 3,
    odom_weight_t: float = 10.0,
    odom_weight_r: float = 8.0,
    marker_weight_t: float = 25.0,
    marker_weight_r: float = 12.0,
    anchor_weight: float = 150.0,
    max_nfev: int = 60,
) -> GraphSLAMResult:
    """
    Jointly optimize keyframe camera poses {X_k} and ArUco landmark poses {L_i}:
        min_{X_k, L_i} sum ||r_VIO(X_k, X_{k+1})||^2 + sum ||r_marker(X_k, L_i, z_ki)||^2 + priors.
    """
    n_frames = len(vio_poses_se3)
    if n_frames == 0:
        raise ValueError("vio_poses_se3 must be non-empty.")

    # Select keyframes at regular stride; map each marker observation to nearest keyframe
    kf_set = set(range(0, n_frames, max(1, keyframe_stride))) | {0, n_frames - 1}
    keyframes = sorted(kf_set)
    frame_to_kf = {f_idx: kf_idx for kf_idx, f_idx in enumerate(keyframes)}

    # Keep observations on keyframes (or attach closest frame within +/-1 if stride > 1)
    valid_obs: list[MarkerObservation] = []
    seen_kf_marker: set[tuple[int, int]] = set()
    for obs in observations:
        if obs.frame_idx in frame_to_kf:
            key = (obs.frame_idx, obs.marker_id)
            if key not in seen_kf_marker:
                valid_obs.append(obs)
                seen_kf_marker.add(key)

    # Collect relative VIO odometry measurements between consecutive keyframes
    odom_edges: list[tuple[int, int, np.ndarray]] = []
    for k in range(len(keyframes) - 1):
        f0, f1 = keyframes[k], keyframes[k + 1]
        T_rel = se3_inv(vio_poses_se3[f0]) @ vio_poses_se3[f1]
        odom_edges.append((k, k + 1, T_rel))
    marker_ids = sorted({obs.marker_id for obs in valid_obs})
    if not marker_ids:
        # No ArUco landmarks observed: return VIO trajectory unchanged
        return GraphSLAMResult(
            poses_se3=[T.copy() for T in vio_poses_se3],
            marker_poses_se3={},
            keyframe_indices=keyframes,
            initial_cost=0.0,
            final_cost=0.0,
            loop_closure_residual_before_m=0.0,
            loop_closure_residual_after_m=0.0,
            num_marker_factors=0,
            optimizer_iterations=0,
        )

    marker_to_idx = {mid: idx for idx, mid in enumerate(marker_ids)}

    # Align initial VIO trajectory to the first available anchor marker (if given)
    init_poses = [vio_poses_se3[f].copy() for f in keyframes]
    fixed_anchors = anchor_poses_se3 or {}

    # Estimate metric scale correction for VIO odometry using consecutive same-marker sightings
    obs_by_marker: dict[int, list[MarkerObservation]] = {}
    for obs in valid_obs:
        obs_by_marker.setdefault(obs.marker_id, []).append(obs)
    scale_ratios: list[float] = []
    for m_obs in obs_by_marker.values():
        m_obs_sorted = sorted(m_obs, key=lambda o: o.frame_idx)
        for a, b in zip(m_obs_sorted[:-1], m_obs_sorted[1:]):
            d_vio = float(np.linalg.norm(vio_poses_se3[b.frame_idx][:3, 3] - vio_poses_se3[a.frame_idx][:3, 3]))
            # Camera positions relative to static marker: p_cam_in_m = -(R_cm^T t_cm)
            p_a = -(a.T_cam_marker[:3, :3].T @ a.T_cam_marker[:3, 3])
            p_b = -(b.T_cam_marker[:3, :3].T @ b.T_cam_marker[:3, 3])
            d_cam = float(np.linalg.norm(p_b - p_a))
            if d_vio > 0.05 and d_cam > 0.05:
                scale_ratios.append(d_cam / d_vio)
    if scale_ratios:
        vio_scale = float(np.clip(np.median(scale_ratios), 0.2, 5.0))
        scaled_poses = [init_poses[0].copy()]
        for k in range(1, len(init_poses)):
            T_rel = se3_inv(init_poses[k - 1]) @ init_poses[k]
            T_rel[:3, 3] *= vio_scale
            scaled_poses.append(scaled_poses[-1] @ T_rel)
        init_poses = scaled_poses
        # Update odometry edges to metric-scaled VIO increments
        odom_edges = [
            (k, k + 1, se3_inv(init_poses[k]) @ init_poses[k + 1])
            for k in range(len(keyframes) - 1)
        ]

    aligned_shift = np.eye(4, dtype=float)
    for obs in valid_obs:
        if obs.marker_id in fixed_anchors:
            kf_i = frame_to_kf[obs.frame_idx]
            W_T_C_anchor = fixed_anchors[obs.marker_id] @ se3_inv(obs.T_cam_marker)
            aligned_shift = W_T_C_anchor @ se3_inv(init_poses[kf_i])
            break
    init_poses = [aligned_shift @ T for T in init_poses]

    # Initialize unseen markers using aligned initial camera poses
    init_markers: dict[int, np.ndarray] = {}
    for mid in marker_ids:
        if mid in fixed_anchors:
            init_markers[mid] = fixed_anchors[mid].copy()
        else:
            guesses = [
                init_poses[frame_to_kf[obs.frame_idx]] @ obs.T_cam_marker
                for obs in valid_obs
                if obs.marker_id == mid
            ]
            init_markers[mid] = average_se3(guesses)

    n_kf = len(keyframes)
    n_mk = len(marker_ids)
    n_vars = 6 * (n_kf + n_mk)

    # Pack initial parameter vector x0
    x0 = np.zeros(n_vars, dtype=float)
    for k, T in enumerate(init_poses):
        x0[6 * k : 6 * (k + 1)] = se3_to_vec6(T)
    for mid, m_idx in marker_to_idx.items():
        off = 6 * (n_kf + m_idx)
        x0[off : off + 6] = se3_to_vec6(init_markers[mid])

    # Prior anchors: surveyed markers if provided, otherwise first observed marker or pose 0
    prior_anchors: list[tuple[str, int, np.ndarray]] = []
    if fixed_anchors:
        for mid, T_anchor in fixed_anchors.items():
            if mid in marker_to_idx:
                prior_anchors.append(("marker", marker_to_idx[mid], T_anchor))
    if not prior_anchors:
        # Anchor initial camera pose X_0 so the gauge freedom is pinned cleanly
        prior_anchors.append(("pose", 0, init_poses[0]))

    n_res = 6 * len(odom_edges) + 6 * len(valid_obs) + 6 * len(prior_anchors)

    # Pre-build sparse Jacobian mask for fast TRF optimization
    sparsity = lil_matrix((n_res, n_vars), dtype=int)
    row = 0
    for k0, k1, _ in odom_edges:
        sparsity[row : row + 6, 6 * k0 : 6 * (k0 + 1)] = 1
        sparsity[row : row + 6, 6 * k1 : 6 * (k1 + 1)] = 1
        row += 6
    for obs in valid_obs:
        kf_i = frame_to_kf[obs.frame_idx]
        mk_i = n_kf + marker_to_idx[obs.marker_id]
        sparsity[row : row + 6, 6 * kf_i : 6 * (kf_i + 1)] = 1
        sparsity[row : row + 6, 6 * mk_i : 6 * (mk_i + 1)] = 1
        row += 6
    for kind, idx, _ in prior_anchors:
        var_i = idx if kind == "pose" else (n_kf + idx)
        sparsity[row : row + 6, 6 * var_i : 6 * (var_i + 1)] = 1
        row += 6

    w_odom = np.array([odom_weight_t] * 3 + [odom_weight_r] * 3, dtype=float)
    w_marker = np.array([marker_weight_t] * 3 + [marker_weight_r] * 3, dtype=float)

    def residual_fn(x: np.ndarray) -> np.ndarray:
        poses_cur = [vec6_to_se3(x[6 * k : 6 * (k + 1)]) for k in range(n_kf)]
        markers_cur = [vec6_to_se3(x[6 * (n_kf + m) : 6 * (n_kf + m + 1)]) for m in range(n_mk)]
        res = np.empty(n_res, dtype=float)
        r_idx = 0

        for k0, k1, T_rel_meas in odom_edges:
            T_rel_est = se3_inv(poses_cur[k0]) @ poses_cur[k1]
            res[r_idx : r_idx + 6] = w_odom * se3_relative_residual(T_rel_est, T_rel_meas)
            r_idx += 6

        for obs in valid_obs:
            kf_i = frame_to_kf[obs.frame_idx]
            mk_i = marker_to_idx[obs.marker_id]
            T_cm_est = se3_inv(poses_cur[kf_i]) @ markers_cur[mk_i]
            # Confidence weight inversely proportional to reprojection error
            conf = 1.0 / max(1.0, obs.reproj_error_px)
            res[r_idx : r_idx + 6] = conf * w_marker * se3_relative_residual(T_cm_est, obs.T_cam_marker)
            r_idx += 6

        for kind, idx, T_target in prior_anchors:
            T_cur = poses_cur[idx] if kind == "pose" else markers_cur[idx]
            res[r_idx : r_idx + 6] = anchor_weight * se3_relative_residual(T_cur, T_target)
            r_idx += 6

        return res

    # Measure pre-optimization loop-closure discrepancy
    full_init_poses = [aligned_shift @ T for T in vio_poses_se3]
    lc_before = _compute_loop_closure_residual(full_init_poses, init_markers, valid_obs)

    r0 = residual_fn(x0)
    init_cost = float(0.5 * np.dot(r0, r0))

    opt = least_squares(
        residual_fn,
        x0,
        method="trf",
        jac_sparsity=sparsity,
        loss="huber",
        f_scale=0.15,
        max_nfev=max_nfev,
    )

    opt_kf_poses = [vec6_to_se3(opt.x[6 * k : 6 * (k + 1)]) for k in range(n_kf)]
    opt_markers = {
        mid: vec6_to_se3(opt.x[6 * (n_kf + m_idx) : 6 * (n_kf + m_idx + 1)])
        for mid, m_idx in marker_to_idx.items()
    }

    # Reconstruct smooth full-rate trajectory across non-keyframe frames
    full_opt_poses: list[np.ndarray] = [None] * n_frames  # type: ignore[list-item]
    for kf_i, f_idx in enumerate(keyframes):
        full_opt_poses[f_idx] = opt_kf_poses[kf_i]

    for kf_i in range(len(keyframes) - 1):
        f0, f1 = keyframes[kf_i], keyframes[kf_i + 1]
        if f1 - f0 <= 1:
            continue
        T0, T1 = opt_kf_poses[kf_i], opt_kf_poses[kf_i + 1]
        for f in range(f0 + 1, f1):
            alpha = (f - f0) / float(f1 - f0)
            full_opt_poses[f] = interpolate_se3(T0, T1, alpha)

    lc_after = _compute_loop_closure_residual(full_opt_poses, opt_markers, valid_obs)

    return GraphSLAMResult(
        poses_se3=full_opt_poses,
        marker_poses_se3=opt_markers,
        keyframe_indices=keyframes,
        initial_cost=init_cost,
        final_cost=float(opt.cost),
        loop_closure_residual_before_m=lc_before,
        loop_closure_residual_after_m=lc_after,
        num_marker_factors=len(valid_obs),
        optimizer_iterations=int(opt.nfev),
    )
