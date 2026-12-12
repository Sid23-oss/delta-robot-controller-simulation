"""Gain design + iterative tuning of the FTSMC (and the PD baseline), logged step by step.

1. alpha, beta from the desired sliding-phase settling time (closed-form T_s, see control_laws)
2. k1, k2, v_max from the disturbance measured under the worst-case plant (super-twisting rule)
3. PD gains: same natural frequency as the FTSMC's linear part, critically damped
4. iterate in the sim: step (nominal + robust) and trajectory (robust) tests; if a check fails,
   change the responsible gain by a stated rule, log what and why, rerun
5. write the final gains to config.yaml; log -> data/pick_controller/tuning_log.md

Run:  .\\project\\scripts\\run.ps1 project\\pick_controller\\tune.py
"""

from __future__ import annotations

import copy
import json
import math
import time

import numpy as np

import harness
from control_laws import design_sliding_gains, ftsm_settling_time, supertwisting_gains
from settings import DATA_DIR, load_config, update_config_section

MAX_ITERATIONS = 8


class TuningLog:
    """Appends each run to the log (earlier runs and their reasons are kept)."""

    def __init__(self, path):
        self.path = path
        self.head = path.read_text(encoding="utf-8").rstrip() + "\n\n" if path.exists() else "# FTSMC tuning log\n\n"
        self.lines = ["---", "", f"# Run {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]

    def add(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)
        self.path.write_text(self.head + "\n".join(self.lines) + "\n", encoding="utf-8")


def gains_cfg(base: dict, g: dict, pd: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["ftsmc"].update(g)
    cfg["pd"].update(pd)
    return cfg


def fmt(r: dict, keys) -> str:
    out = []
    for k in keys:
        v = r.get(k)
        out.append(f"{k}={'inf' if v == math.inf else (f'{v:.4g}' if isinstance(v, float) else v)}")
    return ", ".join(out)


def checks(cfg: dict, res: dict) -> list[str]:
    """Failed checks (empty = pass)."""
    a, fails = cfg["acceptance"], []
    for name in ("step_nominal", "step_robust"):
        r = res[name]
        if not r["settle_s"] < a["settle_window"]:
            fails.append(f"{name}: never settles in the {a['error_band_mm']} mm band")
        if r["final_err_mm"] >= a["error_band_mm"]:
            fails.append(f"{name}: final error {r['final_err_mm']:.3f} mm")
    tr = res["traj_robust"]
    if not tr["settle_after_end_s"] < a["settle_window"]:
        fails.append("traj_robust: does not settle in the band after the trajectory")
    for name, r in res.items():
        frac = r.get("hf_frac")
        if r["hf_rms_Nm"] > a["chatter_hf_rms_max"] or (frac is not None and frac > a["chatter_hf_frac_max"]):
            fails.append(f"{name}: chattering (HF rms {r['hf_rms_Nm']:.2f} N m"
                         + (f", frac {frac:.3f})" if frac is not None else ")"))
        if r.get("saturated_frac", 0.0) > 0.0:
            fails.append(f"{name}: torque saturated {100 * r['saturated_frac']:.1f} % of the time")
    return fails


def main():
    base = load_config()
    d = base["design"]
    log = TuningLog(DATA_DIR / "tuning_log.md")
    harness.start(headless=True)

    # ---- 1. sliding surface from the settling-time target ----------------------------------------------
    gamma = d["gamma"]
    alpha, beta = design_sliding_gains(d["t_settle"], d["e0"], gamma, d["e_cross"])
    ts = ftsm_settling_time(alpha, beta, gamma, d["e0"])
    log.add("## 1. Sliding surface from the settling time")
    log.add(f"- target T_s = {d['t_settle']} s from e0 = {d['e0']} rad, gamma = {gamma}, "
            f"crossover e_c = {d['e_cross']} rad (beta = alpha e_c^(1-gamma))")
    log.add(f"- T_s = ln((alpha |e0|^(1-gamma) + beta) / beta) / (alpha (1-gamma))  ->  "
            f"alpha = {alpha:.3f}, beta = {beta:.4f}, T_s = {ts:.4f} s")

    # ---- 2. disturbance bound -> super-twisting gains -------------------------------------------------
    from experiments import measure_disturbance

    cfg0 = gains_cfg(base, {"alpha": alpha, "beta": beta, "gamma": gamma, "k1": 0.0, "k2": 0.0}, {})
    dist = measure_disturbance(cfg0)
    L = float(max(dist["ddot_p995"]))
    dmax = float(max(dist["d_max"]))
    k1, k2 = supertwisting_gains(L, d["k1_factor"], d["k2_factor"])
    v_max = d["v_max_factor"] * dmax
    base["control"]["observer_sigma_ddot"] = L  # the observer's disturbance model uses the same bound
    log.add("")
    log.add("## 2. Disturbance bound (worst-case plant: +30 % payload, joint friction, sensor noise)")
    log.add(f"- measured with computed torque + sliding feedback only (k1 = k2 = 0) on the trajectory tour")
    log.add(f"- |d| max per joint = {np.round(dist['d_max'], 2).tolist()} rad/s^2, "
            f"|d_dot| p99.5 = {np.round(dist['ddot_p995'], 1).tolist()} rad/s^3 "
            f"(p99 {np.round(dist['ddot_p99'], 1).tolist()}, max {np.round(dist['ddot_max'], 1).tolist()})")
    log.add(f"- L = {L:.1f} rad/s^3 (p99.5: the max is Coulomb-friction reversals, steps the ST handles as a short "
            f"reaching phase)  ->  k1 = {d['k1_factor']} sqrt(L) = {k1:.2f}, k2 = {d['k2_factor']} L = {k2:.1f}, "
            f"v_max = {d['v_max_factor']} x {dmax:.1f} = {v_max:.1f} rad/s^2")
    from experiments import measure_noise_floor

    noise = measure_noise_floor(gains_cfg(base, {"alpha": alpha, "beta": beta, "gamma": gamma}, {}))
    h = 1.0 / base["sim"]["physics_hz"]
    phi_noise = d["phi_sigmas"] * float(max(noise["s_std"]))
    phi_disc = d["phi_discrete_c"] * (k1**2 + k2) * h**2
    phi = max(phi_noise, phi_disc)
    log.add(f"- noise floor of s while holding (robust plant, sensor noise, {base['control']['velocity_estimator']} "
            f"velocity estimate): std = {np.round(noise['s_std'], 5).tolist()} rad/s -> {d['phi_sigmas']} std = "
            f"{phi_noise:.5f} rad/s")
    log.add(f"- sampled super-twisting keeps s only within ~(k1^2 + k2) h^2 (Levant): {d['phi_discrete_c']} x "
            f"({k1:.1f}^2 + {k2:.0f}) x {h:.0e}^2 = {phi_disc:.5f} rad/s")
    log.add(f"- boundary layer phi = max of the two = {phi:.5f} rad/s (sgn(s) -> sat(s/phi))")
    log.add(f"- velocity estimate: {base['control']['velocity_estimator']} (model-based observer, disturbance "
            f"random-walk rate = L = {L:.1f} rad/s^3)")
    log.add("- reaching phase: finite-time for the super-twisting law; measured in the step tests below "
            "(reach_s = time until |s| <= phi on every joint)")

    # ---- 3. PD baseline gains -----------------------------------------------------------------------
    from cell import RobotCell  # noqa: F401  (import check)
    from dynamics import DeltaDynamics, params_from_robot_module
    from kinematics import DeltaKinematics, geometry_from_asset
    import robot as robot_mod

    kin = DeltaKinematics(geometry_from_asset())
    M_home = DeltaDynamics(kin, params_from_robot_module().with_rod_correction()).terms(
        np.array(robot_mod.HOME_ANGLES), np.zeros(3))[0]
    m_eff = float(np.mean(np.diag(M_home)))
    pd = {"kp": m_eff * alpha**2, "kd": 2.0 * m_eff * alpha, "gravity_comp": True}
    log.add("")
    log.add("## 3. PD baseline")
    log.add(f"- same natural frequency as FTSMC's linear part (omega = alpha = {alpha:.2f} rad/s), critically damped, "
            f"effective inertia diag(M(home)) mean = {m_eff:.3f} kg m^2  ->  Kp = {pd['kp']:.1f}, Kd = {pd['kd']:.2f}, "
            f"+ gravity compensation")

    # ---- 4. iterate in the sim ----------------------------------------------------------------------
    from experiments import step_test, trajectory_test

    g = {"alpha": alpha, "beta": beta, "gamma": gamma, "k1": k1, "k2": k2, "v_max": v_max, "phi": phi}
    phi_max = 10.0 * phi  # beyond this the layer starts to eat the robustness: lower the gains instead
    log.add("")
    log.add("## 4. Iterations in the simulator")
    final_res, passed = None, False
    for it in range(1, MAX_ITERATIONS + 1):
        cfg = gains_cfg(base, g, pd)
        res = {"step_nominal": step_test(cfg, "ftsmc", robust=False),
               "step_robust": step_test(cfg, "ftsmc", robust=True),
               "traj_robust": trajectory_test(cfg, "ftsmc", robust=True)}
        fails = checks(cfg, res)
        ts_it = ftsm_settling_time(g["alpha"], g["beta"], g["gamma"], d["e0"])
        log.add("")
        log.add(f"### Iteration {it}: alpha={g['alpha']:.3f} beta={g['beta']:.4f} gamma={g['gamma']} "
                f"k1={g['k1']:.2f} k2={g['k2']:.1f} v_max={g['v_max']:.1f} phi={g['phi']:.4f}  (T_s = {ts_it:.4f} s)")
        keys = ("settle_s", "reach_s", "peak_err_mm", "final_err_mm", "peak_tau_Nm", "hf_rms_Nm", "hf_frac",
                "saturated_frac")
        for name, r in res.items():
            extra = ("rms_err_moving_mm", "peak_err_moving_mm", "settle_after_end_s") if name.startswith("traj") else ()
            log.add(f"- {name}: {fmt(r, keys + extra)}")
        final_res = res
        if not fails:
            log.add("- all checks pass -> keep these gains")
            passed = True
            break
        log.add("- failed: " + "; ".join(fails))
        if it == MAX_ITERATIONS:
            break
        # ---- adjustment rules (one change per iteration, most important first) ----
        chatter = any("chattering" in f for f in fails)
        saturated = any("saturated" in f for f in fails)
        no_settle = any("settle" in f or "final error" in f for f in fails)
        if saturated:
            g["alpha"] *= 0.8
            g["beta"] *= 0.8
            log.add("- change: alpha, beta x0.8 (slower surface -> lower torque demand; saturation must not occur)")
        elif chatter and g["phi"] * 2.0 <= phi_max:
            g["phi"] *= 2.0
            log.add("- change: phi x2 (HF torque from switching / noise near s = 0; a wider layer lowers the gain "
                    "there without touching the law outside it)")
        elif chatter:
            g["k2"] *= 0.7
            g["k1"] *= math.sqrt(0.7)
            log.add("- change: k2 x0.7, k1 x sqrt(0.7) (layer at its limit; lower the switching gains, "
                    "same k1/sqrt(k2) ratio)")
        elif no_settle:
            g["k2"] *= 1.6
            g["k1"] *= math.sqrt(1.6)
            g["v_max"] *= 1.3
            log.add("- change: k2 x1.6, k1 x sqrt(1.6), v_max x1.3 (disturbance under-estimated: the error "
                    "doesn't reach the band, so the bound L must be larger)")

    # ---- 5. write config (only gains that passed) -----------------------------------------------------
    log.add("")
    if not passed:
        log.add("## 5. NOT written: no gain set passed every check - config.yaml left unchanged")
        log.add(f"- last tried: {json.dumps({k: round(float(v), 5) for k, v in g.items()})}")
        (DATA_DIR / "tuning_result.json").write_text(json.dumps(
            {"passed": False, "last_tried": g, "pd": pd, "last_iteration": final_res}, indent=1, default=float),
            encoding="utf-8")
        harness.close()
        raise SystemExit(1)
    update_config_section("ftsmc", {k: float(v) for k, v in g.items()})
    update_config_section("pd", {"kp": float(pd["kp"]), "kd": float(pd["kd"])})
    update_config_section("control", {"observer_sigma_ddot": float(L)})
    log.add("## 5. Final gains written to config.yaml")
    log.add(f"- ftsmc: {json.dumps({k: round(float(v), 5) for k, v in g.items()})}")
    log.add(f"- pd: kp = {pd['kp']:.1f}, kd = {pd['kd']:.2f}")
    log.add(f"- theoretical sliding-phase settling time T_s(e0 = {d['e0']} rad) = "
            f"{ftsm_settling_time(g['alpha'], g['beta'], g['gamma'], d['e0']):.4f} s")
    (DATA_DIR / "tuning_result.json").write_text(json.dumps(
        {"passed": True, "gains": g, "pd": pd, "noise": noise,
         "disturbance": {k: v for k, v in dist.items() if not k.startswith("_")},
         "last_iteration": final_res}, indent=1, default=float), encoding="utf-8")
    harness.close()


if __name__ == "__main__":
    main()
