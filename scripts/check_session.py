"""Quick pre-flight validator for Moto G64 5G recorded sessions (video + IMU)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from slam.pipeline import _find_video
from slam.sync import load_frame_timestamps, load_imu_csv


def check_session(session_dir: Path) -> None:
    video_path = _find_video(session_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    sharpness_samples = []
    for i in range(0, min(n_frames, 120), 10):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness_samples.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    cap.release()

    frame_ts = load_frame_timestamps(session_dir, video_path)
    imu = load_imu_csv(session_dir)
    imu_dur = float(imu.t[-1] - imu.t[0])
    imu_hz = len(imu.t) / max(imu_dur, 1e-6)
    g_mean = float(np.mean(np.linalg.norm(imu.acc, axis=1)))

    print(f"Session:      {session_dir}")
    print(f"Video:        {video_path.name} ({w}x{h} @ {fps:.2f} fps, {n_frames} frames, {frame_ts[-1]:.2f}s)")
    print(f"Sharpness:    median={np.median(sharpness_samples):.1f} (target > 40)")
    print(f"IMU samples:  {len(imu.t)} over {imu_dur:.2f}s (~{imu_hz:.1f} Hz)")
    print(f"Mean |accel|: {g_mean:.3f} m/s^2 (expected ~9.81)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--session", type=Path, required=True)
    args = p.parse_args()
    check_session(args.session)
