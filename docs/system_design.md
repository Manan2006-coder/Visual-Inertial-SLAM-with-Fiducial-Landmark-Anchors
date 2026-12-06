# System Design Document — IE415 Visual–Inertial SLAM
**Team:** Manan Amreliya (`202401014`), Parth Sanghani (`202401187`)<br>
**Architecture:** 4.3 Phone–Laptop Hybrid (`Moto G64 5G` ↔ `Dell Windows 10`)

---

## 1. System Architecture & Data Flow
```
[Moto G64 5G (Android)]
  ├── OpenCamera (1280x720 @ 30fps, Camera2 API, EIS OFF, Focus Locked) -> video.mp4
  ├── Sensor Logger (100-200Hz Accelerometer + Gyroscope) -> Accelerometer.csv, Gyroscope.csv (or HTTP Push)
  └── Mobile Browser -> http://<laptop-ip>:8000 (Start/Stop, Upload, Live Status)
            │
            │  Wi-Fi HTTP Upload / Live Push / USB File Copy
            ▼
[Dell Windows 10 Laptop (FastAPI + Python SLAM Engine)]
  ├── calibration/calibrate.py  -> calib.json (K, dist_coeffs, R_imu_from_cam)
  ├── slam/sync.py              -> gyro vs optical-flow cross-correlation (dt offset)
  ├── slam/vio_baseline.py      -> KLT Optical Flow + Essential Matrix + IMU fusion (Baseline)
  ├── slam/aruco_detector.py    -> DICT_4X4_50 detection + SOLVEPNP_IPPE_SQUARE (Ck_T_Mi)
  ├── slam/graph_slam.py        -> Sparse SE(3) Factor-Graph Optimization (X_k, L_i)
  ├── slam/relocalizer.py       -> Persistent marker_map.json save/load & cross-run relocalization
  ├── evaluation/metrics.py     -> ATE RMSE, drift/m, loop-closure residual, plots
  └── app/server.py + index.html-> Interactive 3D/2D Map, Marker Previews, Diagnostics
```

---

## 2. Coordinate Frames & Rigid-Body Transformations
1. **World / Room Frame ($W$):** Fixed room coordinate frame with $+Z_W$ aligned opposite to gravity (upward) and anchored to surveyed/initial Anchor Marker $M_0$.
2. **IMU Body Frame ($I_k$):** Moto G64 5G hardware sensor frame ($+X_I$ right edge, $+Y_I$ top edge, $+Z_I$ out of screen).
3. **Camera Frame ($C_k$):** OpenCV pinhole frame ($+X_C$ image right, $+Y_C$ image down, $+Z_C$ optical axis forward). Related to $I_k$ by fixed rotation ${}^I R_C$ (`R_imu_from_cam` in `calib.json`), e.g. for `landscape_left`:
   $$
   {}^I R_C = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 0 & 0 \\ 0 & 0 & -1 \end{bmatrix}.
   $$
4. **ArUco Marker Frame ($M_i$):** Centered at marker $i$ with $+X_{M_i}, +Y_{M_i}$ in the marker plane and $+Z_{M_i}$ normal to the marker face.

Key transformations:
- Camera-relative marker observation: ${}^{C_k}T_{M_i} \in SE(3)$ via `cv2.solvePnP(..., SOLVEPNP_IPPE_SQUARE)`.
- Global camera pose from known anchor: ${}^W T_{C_k} = {}^W T_{M_i}({}^{C_k}T_{M_i})^{-1}$.
- Unseen marker initialization: ${}^W T_{M_i} = {}^W T_{C_k}{}^{C_k}T_{M_i}$.

---

## 3. Calibration & Synchronization Procedure
- **Camera Intrinsics:** Recorded 9×6 checkerboard (`24 mm` square target) video on Moto G64 5G with EIS disabled and focus locked; sharp frames (Laplacian variance filter) passed to `cv2.calibrateCamera` to obtain $K$, radial/tangential distortion $D$, and RMS reprojection error.
- **Static IMU Bias & Gravity Alignment:** Initial 0.5 s stationary segment estimates initial gyroscope bias $\mathbf{b}_{\omega,0}$ and gravity magnitude $\|\mathbf{g}\|$, aligning $W$'s $+Z_W$ axis via Rodrigues alignment.
- **Temporal Synchronization:** Visual angular rate $\|\boldsymbol{\omega}_{\text{cam}}(t)\|$ (from frame-to-frame Essential matrix rotation) is cross-correlated against IMU gyroscope magnitude $\|\boldsymbol{\omega}_{\text{IMU}}(t)\|$ during an initial 1-second wrist-rotation motion to recover clock offset $\Delta t$.

---

## 4. State Estimation & Factor-Graph Formulation
- **State Vector:** $\mathbf{x}_k = [\mathbf{p}_k, \mathbf{v}_k, \mathbf{q}_k, \mathbf{b}_{a,k}, \mathbf{b}_{\omega,k}]^T$.
- **Baseline (`vio_baseline.py`):** Integrates bias-corrected gyroscope and specific force across $[t_{k-1}, t_k]$, fused with KLT optical-flow + Essential matrix relative pose and ZUPT motion gating. Operates continuously with zero ArUco input.
- **Joint Factor Graph (`graph_slam.py`):** Minimizes sparse SE(3) nonlinear least squares (`scipy.optimize.least_squares` with Huber loss):
  $$\min_{\{X_k, L_i\}} \sum_k \|\mathbf{r}_{\text{VIO}}(X_k, X_{k+1})\|_{\Sigma_k}^2 + \sum_{(k,i)\in\mathcal{O}} \|\mathbf{r}_{\text{marker}}(X_k, L_i, z_{ki})\|_{\Lambda_{ki}}^2 + \sum_{a \in \mathcal{A}} \|\mathbf{r}_{\text{anchor}}(L_a, L_a^{\text{ref}})\|_{\Gamma_a}^2.$$

---

## 5. Component Attribution (Section 13 Compliance)
| Component | Status | Notes |
|---|---|---|
| OpenCV (`cv2.calibrateCamera`, `cv2.aruco`, `calcOpticalFlowPyrLK`, `findEssentialMat`, `solvePnP`) | Reused library primitives | Used for feature tracking, camera calibration, and IPPE-Square marker pose |
| `scipy.optimize.least_squares` & `Rotation` | Reused numeric solver | Sparse Trust-Region Reflective solver backend |
| Temporal cross-correlation sync (`slam/sync.py`) | **Implemented from scratch** | Aligns dual-app OpenCamera + Sensor Logger clocks |
| Complementary VIO baseline (`slam/vio_baseline.py`) | **Implemented from scratch** | State propagation, gravity alignment, ZUPT, visual-inertial fusion |
| Sparse SE(3) Factor-Graph SLAM (`slam/graph_slam.py`) | **Implemented from scratch** | Custom SE(3) tangent residuals, Jacobian sparsity mask, loop-closure tracking |
| Persistent Map & Relocalization (`slam/relocalizer.py`) | **Implemented from scratch** | Multi-marker SE(3) averaging & cross-run alignment |
| Hybrid FastAPI Web UI & Evaluator (`app/`, `evaluation/`) | **Implemented from scratch** | Hybrid upload, live IMU push, 3D/2D Plotly dashboard, quantitative metrics |
