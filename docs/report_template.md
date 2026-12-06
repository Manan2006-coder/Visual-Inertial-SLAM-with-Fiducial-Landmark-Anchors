# IE415 Technical Report: Visual–Inertial SLAM with Fiducial Landmark Anchors

**Team:** Manan Amreliya (`202401014`) & Parth Sanghani (`202401187`)<br>
**Architecture:** 4.3 Phone–Laptop Hybrid (`Moto G64 5G` + `Dell Windows 10`)

---

## 1. Introduction & Problem Statement
*(Summarize the indoor localization & mapping objective and role of ArUco markers as anchors, landmarks, loop-closure identifiers, and relocalization references.)*

## 2. Mathematical Formulation
- State vector: $\mathbf{x}_k = [\mathbf{p}_k, \mathbf{v}_k, \mathbf{q}_k, \mathbf{b}_{a,k}, \mathbf{b}_{\omega,k}]^T$
- Marker constraint: ${}^W T_{C_k} = {}^W T_{M_i}({}^{C_k} T_{M_i})^{-1}$ and ${}^W T_{M_i} = {}^W T_{C_k}{}^{C_k} T_{M_i}$
- Joint factor-graph optimization objective:
  $$\min_{\{X_k, L_i\}} \sum_k \|\mathbf{r}_{\text{VIO}}(X_k, X_{k+1})\|_{\Sigma_k}^2 + \sum_{(k,i)\in\mathcal{O}} \|\mathbf{r}_{\text{marker}}(X_k, L_i, z_{ki})\|_{\Lambda_{ki}}^2$$

## 3. System Implementation (Architecture 4.3)
*(Reference `docs/system_design.md`, camera calibration RMS error from `calibration/calib.json`, IMU sampling rate, and gyro-vs-optical-flow sync offset $\Delta t$.)*

## 4. Experimental Setup
- Number of markers: 8–10 (`DICT_4X4_50`), measured printed size: `___ mm`
- Marker placement table (ID, wall, height $z$, $(x, y, z)$ surveyed coordinates)
- Ground truth measurement method (taped floor path + laser/tape survey)

## 5. Quantitative Results & Baseline Comparison
| Experiment | Method | ATE RMSE (m) | Endpoint Drift (m) | Drift/m | Loop Residual (m) | Detection Rate | Runtime / FPS |
|---|---|---|---|---|---|---|---|
| Exp 1: Simple Path | Baseline VIO | | | | — | — | |
| Exp 1: Simple Path | ArUco-SLAM | | | | | | |
| Exp 2: Marker-Loss | Baseline VIO | | | | — | — | |
| Exp 2: Marker-Loss | ArUco-SLAM | | | | | | |
| Exp 3: Closed-Loop | Baseline VIO | | | | — | — | |
| Exp 3: Closed-Loop | ArUco-SLAM | | | | | | |
| Exp 4: Repeat Run | Relocalization | | | | — | | (Time to reloc: `___ s`) |
| Exp 5: Difficult Cond. | ArUco-SLAM | | | | | | |

*(Embed `comparison_plot.png` from each experiment's `output/` directory.)*

## 6. Error Analysis, Limitations & Extensions
- Why baseline VIO drifts during marker-loss segments (monocular scale ambiguity + MEMS accelerometer bias).
- How ArUco landmark factors restore observability and close loops.
- Observed failure modes under rapid motion blur, oblique angles, and low light.
- Possible extensions (online keyframe sliding-window EKF, multi-room maps, uncertainty ellipsoids).

## 7. Conclusion & Component Attribution
*(Summarize results and include Section 13 component ownership table.)*
