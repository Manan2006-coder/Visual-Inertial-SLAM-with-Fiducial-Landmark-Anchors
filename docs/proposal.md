# IE415 Course Project Proposal
**Course:** IE415: Control of Autonomous Systems<br>
**Project Title:** Visual–Inertial SLAM with Fiducial Landmark Anchors<br>
**Team Members:**
- **Manan Amreliya** (`202401014`)
- **Parth Sanghani** (`202401187`)

---

## 1. Problem Interpretation
An autonomous or handheld sensing platform moves through an indoor room containing fixed, uniquely identifiable ArUco fiducial markers placed on walls and stationary surfaces. Our goal is to build a complete indoor localization and mapping system that:
1. Estimates continuous 6-DoF platform motion (position, velocity, orientation, and IMU biases) using synchronized visual and inertial sensing—continuing to track even during segments where no ArUco marker is visible.
2. Detects ArUco markers (`cv2.aruco`, `DICT_4X4_50`) and estimates their relative 6-DoF pose ${}^{C_k}T_{M_i}$ with respect to the camera.
3. Integrates ArUco observations directly into the SLAM pipeline as **anchors** (pinning local coordinates to the room frame), **landmarks** (jointly optimized in the map), **loop-closure constraints** (eliminating accumulated drift), and **relocalization references** across separate runs.
4. Quantitatively evaluates the ArUco-anchored Visual–Inertial SLAM system against a visual–inertial baseline (without marker corrections) and physical ground truth.

---

## 2. Selected Architecture: 4.3 Phone–Laptop Hybrid
We adopt **Architecture C (Section 4.3: Phone–Laptop Hybrid)**:
- **Mobile Sensing & Interaction Node (Motorola Moto G64 5G, Android):**
  - Records calibrated RGB video (`1280×720` @ 30 fps, Camera2 API, EIS disabled, focus locked) via **OpenCamera** with `.SRT` subtitle timestamps.
  - Records high-rate 3-axis Accelerometer and Gyroscope streams (`100–200 Hz`) with monotonic nanosecond timestamps via **Sensor Logger**.
  - Acts as a handheld control/inspection client via the laptop-hosted Web UI over local Wi-Fi, and transfers session data via Wi-Fi upload or USB cable.
- **Desktop Estimation & Visualization Server (Dell Windows 10 Laptop, Python):**
  - Performs clock synchronization (gyroscope vs. optical-flow cross-correlation), camera calibration, ArUco pose estimation, visual–inertial state estimation (Error-State EKF / VIO baseline), and sparse SE(3) factor-graph optimization (`scipy.optimize.least_squares`).
  - Hosts a unified **FastAPI + Plotly Web Interface** accessible from both the Dell laptop and the Moto G64 5G browser.

**Justification:** Separating lightweight high-rate acquisition on the phone from computationally heavier SLAM, optimization, and 3D visualization on the laptop avoids Android NDK/C++ SLAM build fragility while supporting both replayable offline datasets and rapid hybrid workflow iteration.

---

## 3. Hardware & Software Stack
| Component | Specification |
|---|---|
| Mobile Platform | Motorola Moto G64 5G (Rear camera + 6-axis IMU) |
| Mobile Capture Software | OpenCamera (Camera2 API, EIS OFF) + Sensor Logger (CSV/ZIP) |
| Processing Platform | Dell Windows 10 Laptop (Python 3.14.6) |
| Vision & Fiducials | `opencv-contrib-python` (`cv2.aruco`, KLT optical flow, Essential/PnP) |
| Estimation & Optimization | `numpy`, `scipy` (`scipy.optimize.least_squares`, `Rotation`) |
| Hybrid Web UI & Plotting | `fastapi`, `uvicorn`, `plotly`, `matplotlib` |
| Physical Setup | Printed `9×6` calibration checkerboard + 10 printed ArUco markers (`DICT_4X4_50`), tape-measured room ground truth |

---

## 4. Team Responsibilities
| Team Member | Primary Ownership | Shared Responsibilities |
|---|---|---|
| **Manan Amreliya (202401014)** | Mobile acquisition setup (OpenCamera + Sensor Logger), camera calibration & camera–IMU axis alignment, timestamp synchronization (`sync.py`), ArUco detection & PnP module (`aruco_detector.py`), FastAPI hybrid UI integration | Room setup & ground-truth surveying, running the 5 experiments, demo video & final presentation |
| **Parth Sanghani (202401187)** | Baseline Visual–Inertial Odometry estimator (`vio_baseline.py`), SE(3) Factor-Graph SLAM & loop-closure optimizer (`graph_slam.py`), persistent map saving & relocalization (`relocalizer.py`), quantitative evaluation & plotting (`metrics.py`) | System design documentation, technical report math & analysis, live demo rehearsal |

---

## 5. Development Milestones
- **M1:** Architecture 4.3 setup, repo scaffold, printable checkerboard & ArUco markers.
- **M2:** Moto G64 5G capture protocol, calibration (`calib.json`), and gyro/optical-flow synchronization (`sync.py`).
- **M3:** ArUco marker detection and IPPE-Square relative pose estimation (`aruco_detector.py`).
- **M4:** Baseline VIO trajectory estimator without marker corrections (`vio_baseline.py`).
- **M5:** Joint pose-and-landmark factor graph SLAM (`graph_slam.py`) + persistent map relocalization (`relocalizer.py`).
- **M6:** Hybrid FastAPI Web UI satisfying all 7 expected user-facing capabilities.
- **M7:** Room experiments (Simple, Marker-Loss, Closed-Loop, Repeat Run, Difficult Condition), quantitative evaluation, technical report, demo video, and live demonstration.
