# IE415: Visual–Inertial SLAM with Fiducial Landmark Anchors

**Team:** Manan Amreliya (`202401014`) & Parth Sanghani (`202401187`)<br>
**Architecture:** Section 4.3 — Phone–Laptop Hybrid (`Moto G64 5G` + `Dell Windows 10`)

---

## 1. Repository Structure
```text
IE415-Visual-Inertial-SLAM/
├── app/                    # FastAPI hybrid backend + browser dashboard (laptop & phone)
├── calibration/            # Camera calibration & static IMU bias scripts
├── datasets/               # Recorded experiment sessions + metadata + outputs
├── docs/                   # Proposal, System Design, and Technical Report
├── evaluation/             # Quantitative metrics & comparison plot generator
├── printables/             # Generated A4 checkerboard & ArUco marker sheets (PDF)
├── scripts/                # Printable generator & helper utilities
├── slam/                   # Sync, VIO Baseline, ArUco Pose, Factor-Graph SLAM, Relocalizer
├── tests/                  # Automated end-to-end synthetic pipeline tests
└── requirements.txt
```

---

## 2. Quick Setup (Dell Windows 10)
```powershell
pip install -r requirements.txt
python scripts/generate_printables.py
```
Print:
- `printables/checkerboard_9x6_A4.pdf` (100% / Actual Size; measure 1 square in mm with a ruler)
- `printables/aruco_markers_0_to_9_A4.pdf` (100% / Actual Size; measure black square side in mm)

---

## 3. Moto G64 5G Acquisition Protocol (OpenCamera + Sensor Logger)
1. **OpenCamera Settings (Critical — lock intrinsics):**
   - **Settings → Camera API:** `Camera2 API`
   - **Video resolution:** `1280×720`, **Frame rate:** `30`
   - **Video stabilization:** **OFF**
   - **Video subtitles:** **Record subtitles (.SRT)**
   - Before pressing Record, **tap screen → Lock Focus/Exposure**.
2. **Sensor Logger (Play Store):**
   - Enable **Accelerometer** + **Gyroscope** at fastest rate (~100–200 Hz).
   - Optionally configure **HTTP Push** to `http://<laptop-ip>:8000/api/live/imu` for live hybrid streaming.
3. **Sync Wiggle:**
   - Start both recordings (or start Sensor Logger, then OpenCamera) and perform a brief **1-second left-right wrist rotation** at the start so `slam/sync.py` locks clock alignment automatically.

---

## 4. Camera Calibration
Record a 20–30 s checkerboard video with Moto G64 5G at `1280×720` (landscape-left), copy it to `datasets/calib_video.mp4`, and run:
```powershell
python -m calibration.calibrate --video datasets/calib_video.mp4 --square-mm 24 --orientation landscape_left --out calibration/calib.json
```

---

## 5. Launch the Hybrid Phone–Laptop Web Dashboard
```powershell
python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
```
- On Dell laptop: open `http://localhost:8000`
- On Moto G64 5G (same Wi-Fi / hotspot): open `http://<laptop-ip>:8000` (URL shown at top of dashboard)

You can upload `.mp4` + `Accelerometer.csv` + `Gyroscope.csv` directly from your phone's browser, initiate **Baseline VIO** / **ArUco-Anchored SLAM** / **Relocalization**, inspect annotated marker detections, and view interactive 3D/2D trajectories and diagnostics.

---

## 6. CLI Processing & Quantitative Evaluation
```powershell
# Run SLAM on a session
python -m slam.pipeline --session datasets/exp3_closed_loop --calib calibration/calib.json --mode slam --marker-mm 115

# Run Repeat-Run Relocalization using saved map from exp3
python -m slam.pipeline --session datasets/exp4_repeat_run --calib calibration/calib.json --mode relocalize --anchor-map datasets/exp3_closed_loop/output/marker_map.json --marker-mm 115

# Evaluate against measured floor ground truth
python -m evaluation.metrics --session datasets/exp3_closed_loop --gt datasets/exp3_closed_loop/ground_truth.json --closed-loop
```

---

## 7. Run Automated Verification Tests
```powershell
python -m pytest -v
```
