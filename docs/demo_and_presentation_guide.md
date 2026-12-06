# Demo Video & Presentation Guide (Deliverables 7 & 8)

## 1. Demonstration Video Script (2.5 – 3.5 Minutes)
Record with **OBS Studio / Windows Game Bar (`Win + G`)** on Dell laptop + phone screen recording / handheld clip:
1. **0:00–0:30 — Setup & Architecture 4.3 Overview:** Show room with printed ArUco markers (`IDs 0–9`), Moto G64 5G running OpenCamera + Sensor Logger, and FastAPI server running on Dell Windows 10.
2. **0:30–1:10 — Hybrid Acquisition & Upload:** Show Moto G64 5G recording a short closed-loop walk (including the 1 s sync wiggle), then uploading `.mp4` + IMU CSVs directly from the phone's browser to `http://<laptop-ip>:8000`.
3. **1:10–2:10 — Processing & Visual Inspection:** Click **Initiate Processing** (`ArUco-Anchored Graph SLAM`), inspect annotated ArUco frames with 3D axes, and rotate the interactive 3D/2D map comparing **Baseline VIO (red dashed)** vs **ArUco-SLAM (blue solid)**.
4. **2:10–2:50 — Repeat-Run Relocalization & Metrics:** Load `marker_map.json` on a repeat run, show relocalization time & loop-closure residual drop, and display `evaluation_summary.json` / `comparison_plot.png`.

---

## 2. Final Presentation Slide Outline (10 Slides)
1. **Title & Team:** IE415 Visual–Inertial SLAM with Fiducial Anchors — Manan Amreliya (`202401014`) & Parth Sanghani (`202401187`)
2. **Problem Statement & Learning Objectives:** Indoor SLAM + 4 roles of ArUco markers
3. **Architecture 4.3 (Phone–Laptop Hybrid):** Moto G64 5G ↔ Dell Windows 10 data flow & justification
4. **Coordinate Frames & Calibration:** $W, I_k, C_k, M_i$ transforms, ${}^I R_C$, checkerboard RMS reprojection error
5. **Temporal Synchronization:** Cross-correlating gyro $\|\boldsymbol{\omega}_{\text{IMU}}\|$ vs optical flow $\|\boldsymbol{\omega}_{\text{cam}}\|$
6. **Methodology & Math:** State vector $\mathbf{x}_k$, Baseline VIO vs Sparse SE(3) Factor-Graph optimization
7. **User-Facing Hybrid Build:** Live screenshot/demo of Web Console & all 7 required UI functions
8. **Experiments 1–5 & Ground Truth:** Room layout diagram, marker survey table, 5 test protocols
9. **Quantitative Results:** Baseline vs ArUco-SLAM tables, `comparison_plot.png`, loop-closure residuals, relocalization latency
10. **Error Analysis, Component Attribution & Future Extensions:** Why baseline drifts, marker observability impact, limitations
