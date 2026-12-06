# Room & Recording Field Checklist (Manan & Parth)

## A. Pre-Recording Setup (Do Once)
1. Print `printables/checkerboard_9x6_A4.pdf` at **100% / Actual Size**; measure 1 square side with a ruler (e.g. `24.0 mm`).
2. Print `printables/aruco_markers_0_to_9_A4.pdf` at **100% / Actual Size**; measure the black square edge length in mm (e.g. `115.0 mm`).
3. Configure **OpenCamera** on Moto G64 5G:
   - Camera2 API = ON
   - Resolution = `1280×720`, FPS = `30`
   - Video stabilization = **OFF**
   - Video subtitles = **Record subtitles (.SRT)**
   - Lock Focus/Exposure before each take
4. Configure **Sensor Logger** on Moto G64 5G:
   - Accelerometer + Gyroscope ON at `fastest` (~100–200 Hz)
5. Tape **8–10 markers** (`IDs 0..9`) flat onto walls/fixed objects at ~`1.2–1.5 m` height.
6. Measure marker `(x, y, z)` positions & taped floor path corners in `datasets/ground_truth_template.json`.

---

## B. Calibration Recording (20–30 s)
- Hold checkerboard steady or walk smoothly around taped checkerboard at varying angles/distances (0.5–2.0 m) covering all corners of the `1280×720` frame.
- Run:
  ```powershell
  python -m calibration.calibrate --video datasets/calib_video.mp4 --square-mm <MEASURED_MM> --orientation landscape_left --out calibration/calib.json
  ```
- Target: `rms_reprojection_error_px < 0.8 px`.

---

## C. The 5 Mandatory Experiments (Start every clip with a 1-second wrist-wiggle for sync!)
1. **`exp1_simple` (Simple path):** Straight or L-shaped walk along taped floor line (~5–8 m).
2. **`exp2_marker_loss` (Marker-loss path):** Walk past Marker `0` & `1`, turn/walk ~6–10 seconds looking at a blank wall/floor with **0 markers visible**, then turn back to see markers again.
3. **`exp3_closed_loop` (Closed-loop path):** Walk full perimeter loop around the room returning to Marker `0` (exports `output/marker_map.json`!).
4. **`exp4_repeat_run` (Repeat run / Relocalization):** Start from a *different* spot/angle in the same room, load `exp3_closed_loop/output/marker_map.json`, run in `relocalize` mode.
5. **`exp5_difficult` (Difficult condition):** Repeat a short path under low lighting, fast brisk motion, or oblique/partially occluded markers.
