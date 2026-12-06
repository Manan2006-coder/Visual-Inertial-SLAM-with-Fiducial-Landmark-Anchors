"""Create a ready-to-run synthetic demo session under datasets/demo_synthetic/ for UI testing."""

from __future__ import annotations

from pathlib import Path
from tests.test_pipeline import _make_synthetic_session


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    demo_dir = root / "datasets" / "demo_synthetic"
    demo_calib = demo_dir / "calib.json"
    _make_synthetic_session(demo_dir, demo_calib, reverse_start=False)
    print(f"Created demo session at: {demo_dir}")
    print("In the Web UI, select 'demo_synthetic', set Marker Size (mm) = 250, and click 'Initiate Processing'.")


if __name__ == "__main__":
    main()
