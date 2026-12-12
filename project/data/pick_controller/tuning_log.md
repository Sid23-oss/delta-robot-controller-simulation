# FTSMC tuning log

## Tuning history: earlier rounds (reconstructed from their run logs) and why things changed

Every round used the same design steps 1-3 (alpha, beta from T_s; k1, k2 from the measured disturbance
bound; PD bandwidth-matched). What changed between rounds, and why:

| Round | Setup | Result | Diagnosis -> change |
|---|---|---|---|
| A | exact sgn(s), 120 Hz low-pass q_dot; chatter check = HF RMS > 2 N m or HF fraction > 5 % of the *step* window | 8 iterations, k2 668 -> 18.7 (x0.6 each): HF RMS 5.4 -> 0.9 N m but the error band was lost from k2 ~ 31 (step_robust final error 2.6 mm). **Failed; this run also wrote the failing gains (bug)** | (1) a step is broadband, so the HF fraction of a step window cannot pass even with tiny gains -> fraction only on smooth trajectories, step chatter = HF RMS after settling. (2) chattering is noise near s = 0 through k1 sqrt(s) (infinite gain at 0), not switching -> boundary layer sgn(s) -> sat(s/phi), phi from the measured noise floor of s. (3) tune.py must never write gains that failed. |
| B | phi = 3 sigma(s) = 0.017 (low-pass), phi x1.6 then k x0.7 rules | steps pass (settle 0.12 s, HF 1.0-1.4 N m); trajectory HF stuck at 3.1-3.5 N m whatever k2 (3.48 -> 3.06 with k2 halved) | HF independent of the switching gains -> **experiment**: friction/payload on/off: HF 2.2 N m even nominal (friction hypothesis rejected); sensor noise off: 3.48 -> 0.27 N m (-92 %) -> it is velocity noise through the derivative path (M (alpha + beta gamma (abs(e)+eps)^(gamma-1) + layer slope) ~ 175 N m s/rad vs PD's Kd 91). 60 Hz low-pass: HF 2.2 but tracking error doubled (0.36 mm RMS, 0.95 mm peak). -> **model-based Kalman observer** for q_dot (encoder q + noisy q_dot + model acceleration, disturbance state with random-walk rate = L): HF 0.86 N m and tracking 0.177 -> 0.049 mm RMS. |
| C | observer; phi = 3 sigma(s) = 0.0006 (the observer cut the noise floor 25x) | trajectory HF 9 N m (frac 11 %), steps 2.4-2.8 N m, tracking 0.0045 mm RMS | the layer became thinner than what the *sampled* super-twisting can hold: s is only kept within ~(k1^2 + k2) h^2 (Levant) -> switching chattering. -> phi = max(3 sigma(s), 10 (k1^2 + k2) h^2) = 0.018. |
| D | phi = 0.018 | all checks pass in iteration 1 (below) | gains written to config.yaml |

Other fixes found on the way (not gain changes): the dynamics model was checked against the simulator
before any tuning (verify_dynamics.py): the lumped-rod model had 9-11 % torque mismatch, the exact-rod
correction 0.4 % (made default); a payload double count in the test harness was fixed (40 % -> 6 %).
_run 2026-11-02 05:51:54_

---

# Round D (final) - full run log

## 1. Sliding surface from the settling time
- target T_s = 0.1 s from e0 = 0.05 rad, gamma = 0.6, crossover e_c = 0.002 rad (beta = alpha e_c^(1-gamma))
- T_s = ln((alpha |e0|^(1-gamma) + beta) / beta) / (alpha (1-gamma))  ->  alpha = 38.281, beta = 3.1871, T_s = 0.1000 s

## 2. Disturbance bound (worst-case plant: +30 % payload, joint friction, sensor noise)
- measured with computed torque + sliding feedback only (k1 = k2 = 0) on the trajectory tour
- |d| max per joint = [10.43, 10.59, 10.57] rad/s^2, |d_dot| p99.5 = [482.2, 541.7, 533.9] rad/s^3 (p99 [318.6, 405.5, 395.2], max [1200.3, 1153.2, 1181.9])
- L = 541.7 rad/s^3 (p99.5: the max is Coulomb-friction reversals, steps the ST handles as a short reaching phase)  ->  k1 = 1.5 sqrt(L) = 34.91, k2 = 1.1 L = 595.9, v_max = 1.5 x 10.6 = 15.9 rad/s^2
- noise floor of s while holding (robust plant, sensor noise, kalman velocity estimate): std = [0.00021, 0.0002, 0.0002] rad/s -> 3.0 std = 0.00062 rad/s
- sampled super-twisting keeps s only within ~(k1^2 + k2) h^2 (Levant): 10.0 x (34.9^2 + 596) x 1e-03^2 = 0.01815 rad/s
- boundary layer phi = max of the two = 0.01815 rad/s (sgn(s) -> sat(s/phi))
- velocity estimate: kalman (model-based observer, disturbance random-walk rate = L = 541.7 rad/s^3)
- reaching phase: finite-time for the super-twisting law; measured in the step tests below (reach_s = time until |s| <= phi on every joint)

## 3. PD baseline
- same natural frequency as FTSMC's linear part (omega = alpha = 38.28 rad/s), critically damped, effective inertia diag(M(home)) mean = 1.189 kg m^2  ->  Kp = 1742.0, Kd = 91.01, + gravity compensation

## 4. Iterations in the simulator

### Iteration 1: alpha=38.281 beta=3.1871 gamma=0.6 k1=34.91 k2=595.9 v_max=15.9 phi=0.0181  (T_s = 0.1000 s)
- step_nominal: settle_s=0.116, reach_s=0.114, peak_err_mm=50, final_err_mm=0.00152, peak_tau_Nm=57.15, hf_rms_Nm=0.793, hf_frac=None, saturated_frac=0
- step_robust: settle_s=0.122, reach_s=0.121, peak_err_mm=50, final_err_mm=0.001308, peak_tau_Nm=79, hf_rms_Nm=0.5065, hf_frac=None, saturated_frac=0
- traj_robust: settle_s=0, reach_s=3.348, peak_err_mm=0.04989, final_err_mm=0.001269, peak_tau_Nm=100.2, hf_rms_Nm=1.764, hf_frac=0.004863, saturated_frac=0, rms_err_moving_mm=0.007362, peak_err_moving_mm=0.04989, settle_after_end_s=0
- all checks pass -> keep these gains

## 5. Final gains written to config.yaml
- ftsmc: {"alpha": 38.28095, "beta": 3.18709, "gamma": 0.6, "k1": 34.91301, "k2": 595.9156, "v_max": 15.88739, "phi": 0.01815}
- pd: kp = 1742.0, kd = 91.01
- theoretical sliding-phase settling time T_s(e0 = 0.05 rad) = 0.1000 s

