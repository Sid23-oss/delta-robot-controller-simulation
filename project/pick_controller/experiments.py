"""Experiments shared by tune.py and acceptance.py: step / trajectory tests, disturbance measurement, metrics.

Scenarios
  nominal : model payload = plant payload = 0, no friction
  robust  : model knows the nominal test payload (2 kg); the plant carries +30 % (2.6 kg) and has
            extra joint friction (static / dynamic / viscous) - none of which the controller is told
"""

from __future__ import annotations

import math

import numpy as np

import harness


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def settle_time(t, err_mm, t0, band_mm) -> float:
    """Time after t0 from which the error stays inside the band until the end of the record."""
    mask = t >= t0
    tt, ee = t[mask], err_mm[mask]
    outside = np.nonzero(ee >= band_mm)[0]
    if len(outside) == 0:
        return 0.0
    if outside[-1] == len(ee) - 1:
        return math.inf
    return float(tt[outside[-1] + 1] - t0)


def hf_content(tau: np.ndarray, dt: float, f_cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Per joint: RMS of the torque above f_cut (N m) and its fraction of the mean-removed power."""
    x = tau - tau.mean(axis=0)
    spec = np.abs(np.fft.rfft(x, axis=0)) ** 2
    freqs = np.fft.rfftfreq(len(x), dt)
    hi = freqs > f_cut
    total = spec.sum(axis=0) + 1e-12
    frac = spec[hi].sum(axis=0) / total
    # Parseval: rms^2 = sum of one-sided spectrum (doubling except DC/Nyquist) / N^2
    hf_rms = np.sqrt(2.0 * spec[hi].sum(axis=0)) / len(x)
    return hf_rms, frac


def torque_variation(tau: np.ndarray, dt: float) -> np.ndarray:
    """Mean |d tau / dt| per joint (N m/s): another chattering indicator."""
    return np.abs(np.diff(tau, axis=0)).mean(axis=0) / dt


def summarize(log: dict, t0: float, t_end: float, cfg: dict, tau_raw: np.ndarray | None = None,
              chatter_window: tuple[float, float] | None = None, with_frac: bool = False) -> dict:
    """Metrics over [t0, t_end].

    Chattering is judged where the reference is smooth: chatter_window = (from, to) - the hold after
    a step has settled, or the motion of a trajectory. A step itself is broadband (its torque pulse
    legitimately has content above the cut-off), so it is excluded. hf_frac (share of the torque
    power above the cut-off) is only meaningful with motion in the window -> with_frac for trajectories.
    """
    a = cfg["acceptance"]
    dt = 1.0 / cfg["sim"]["physics_hz"]
    t, err = log["t"], log["err_mm"]
    tau = np.column_stack([log["tau1"], log["tau2"], log["tau3"]])
    win = (t >= t0) & (t <= t_end)
    out = {
        "settle_s": settle_time(t[win], err[win], t0, a["error_band_mm"]),
        "peak_err_mm": float(err[win].max()),
        "final_err_mm": float(err[win][-int(0.05 / dt):].mean()),
        "peak_tau_Nm": float(np.abs(tau[win]).max()),
    }
    if chatter_window is None:
        settled = out["settle_s"] if out["settle_s"] < math.inf else 0.3
        chatter_window = (t0 + settled + 0.05, t_end)
    cw = (t >= chatter_window[0]) & (t <= chatter_window[1])
    if cw.sum() < 50:  # too short to analyse: use the last 0.2 s
        cw = (t >= t_end - 0.2) & (t <= t_end)
    hf_rms, hf_frac = hf_content(tau[cw], dt, a["chatter_hz"])
    out["hf_rms_Nm"] = float(hf_rms.max())
    out["hf_frac"] = float(hf_frac.max()) if with_frac else None
    out["tau_var_Nm_s"] = float(torque_variation(tau[cw], dt).max())
    s = np.column_stack([log["s1"], log["s2"], log["s3"]])
    phi = cfg["ftsmc"].get("phi", 0.0)
    if np.any(s[win]):
        inside = np.all(np.abs(s[win]) <= max(phi, 1e-3), axis=1)
        out_idx = np.nonzero(~inside)[0]
        out["reach_s"] = (float(t[win][out_idx[-1] + 1] - t0) if len(out_idx) and out_idx[-1] + 1 < inside.size
                          else (0.0 if not len(out_idx) else math.inf))
    if tau_raw is not None:
        out["peak_tau_demand_Nm"] = float(np.abs(tau_raw).max())
        out["saturated_frac"] = float((np.abs(tau_raw) > cfg["limits"]["tau_max"]).any(axis=1).mean())
    return out


# ---------------------------------------------------------------------------
# Scenario setup
# ---------------------------------------------------------------------------
def scenario_kwargs(cfg: dict, robust: bool) -> dict:
    a = cfg["acceptance"]
    if not robust:
        return {"tool_extra_mass": 0.0, "model_payload": 0.0, "friction": None}
    nominal = a["payload_test_kg"]
    return {"tool_extra_mass": nominal * (1 + a["payload_extra_frac"]), "model_payload": nominal,
            "friction": a["friction"]}


class RawTorqueTap:
    """Collects the unsaturated torque demand (and u) from the controller each step."""

    def __init__(self, cell):
        self.raw, self.u, self.qd_true, self.t = [], [], [], []
        cell.on_step.append(self)

    def __call__(self, cell, dt):
        if cell.last is not None:
            self.raw.append(cell.last.tau_raw.copy())
            self.u.append(cell.last.extra.get("u", np.zeros(3)).copy())
        else:
            self.raw.append(np.zeros(3))
            self.u.append(np.zeros(3))
        self.qd_true.append(cell.plant.read()[1])
        self.t.append(cell.t)


def step_test(cfg: dict, controller: str, robust: bool, step=None, keep_log: bool = False) -> dict:
    """Hold home, then a Cartesian step of acceptance.step_size_m; metrics over settle_window."""
    a = cfg["acceptance"]
    scene, cell = harness.setup(cfg, controller=controller, **scenario_kwargs(cfg, robust))
    home = cell.tcp()
    cell.hold(home)
    harness.run(cfg, 0.5)  # settle (and let FTSMC's integrator pick up any static disturbance)
    cell.recorder.clear()
    tap = RawTorqueTap(cell)
    d = np.array(step if step is not None else [1.0, 1.0, -1.0], dtype=float)
    d = d / np.linalg.norm(d) * a["step_size_m"]
    t0 = cell.t
    cell.hold(home + d)
    harness.run(cfg, a["settle_window"])
    log = cell.recorder.array()
    res = summarize(log, t0, cell.t, cfg, np.array(tap.raw))
    p = np.column_stack([log["px"], log["py"], log["pz"]])
    along = (p - home) @ (d / np.linalg.norm(d))
    res["overshoot_pct"] = float(max(0.0, (along.max() - a["step_size_m"]) / a["step_size_m"] * 100))
    if keep_log:
        res["_log"] = log
    return res


def trajectory_points(cell, cfg) -> list:
    """Fixed tour through the pick workspace (belt level -> high, both belt edges)."""
    from robot import BELT_TOP_HEIGHT

    b = cell.base
    z_lo, z_hi = BELT_TOP_HEIGHT + 0.08, BELT_TOP_HEIGHT + 0.45
    rel = [(0.0, 0.0, z_hi), (0.45, 0.35, z_lo), (-0.45, 0.35, z_hi), (-0.45, -0.35, z_lo), (0.45, -0.35, z_hi),
           (0.0, 0.0, z_lo), (0.0, 0.0, z_hi)]
    return [cell.tcp()] + [np.array([b[0] + x, b[1] + y, z]) for x, y, z in rel]


def trajectory_test(cfg: dict, controller: str, robust: bool, keep_log: bool = False) -> dict:
    """Min-jerk tour at the Cartesian speed/accel limits; tracking error during motion + settle after."""
    from trajectory import chain_through

    a, lim = cfg["acceptance"], cfg["limits"]
    scene, cell = harness.setup(cfg, controller=controller, **scenario_kwargs(cfg, robust))
    cell.hold(cell.tcp())
    harness.run(cfg, 0.5)
    cell.recorder.clear()
    tap = RawTorqueTap(cell)
    t0 = cell.t
    path = chain_through(t0, trajectory_points(cell, cfg), lim["cart_v_max"], lim["cart_a_max"])
    cell.ref = path
    harness.run(cfg, path.t_end - t0 + a["settle_window"])
    log = cell.recorder.array()
    t, err = log["t"], log["err_mm"]
    moving = (t >= t0) & (t <= path.t_end)
    res = summarize(log, t0, cell.t, cfg, np.array(tap.raw), chatter_window=(t0, path.t_end), with_frac=True)
    res["rms_err_moving_mm"] = float(np.sqrt((err[moving] ** 2).mean()))
    res["peak_err_moving_mm"] = float(err[moving].max())
    res["settle_after_end_s"] = settle_time(t, err, path.t_end, a["error_band_mm"])
    res["duration_s"] = float(path.t_end - t0)
    if keep_log:
        res["_log"] = log
    return res


def measure_noise_floor(cfg: dict, seconds: float = 1.0) -> dict:
    """Std of the sliding variable s while holding still (sensor noise + filter), robust plant.

    Computed-torque + sliding feedback only (k1 = k2 = 0), so the result is the noise the
    super-twisting terms would see, not something they create.
    """
    scene, cell = harness.setup(cfg, controller="ftsmc", **scenario_kwargs(cfg, robust=True))
    cell.ctrl.k.k1 = 0.0
    cell.ctrl.k.k2 = 0.0
    cell.ctrl.k.phi = 0.0
    cell.hold(cell.tcp())
    harness.run(cfg, 0.5)
    cell.recorder.clear()
    harness.run(cfg, seconds)
    log = cell.recorder.array()
    s = np.column_stack([log["s1"], log["s2"], log["s3"]])
    s = s - s.mean(axis=0)  # remove the static-disturbance offset (that is what v will integrate away)
    return {"s_std": s.std(axis=0).tolist(), "s_absmax": np.abs(s).max(axis=0).tolist()}


def measure_disturbance(cfg: dict, smooth_ms: float = 5.0) -> dict:
    """Matched disturbance d = q_ddot - u under the worst case plant (robust scenario), computed-torque law.

    Uses the FTSMC with k1 = k2 = 0 (computed torque + sliding-surface feedback only) on the
    trajectory tour. Returns max |d| and a high-percentile bound L on |d_dot| per joint.
    """
    from trajectory import chain_through

    lim = cfg["limits"]
    scene, cell = harness.setup(cfg, controller="ftsmc", **scenario_kwargs(cfg, robust=True))
    cell.ctrl.k.k1 = 0.0
    cell.ctrl.k.k2 = 0.0
    cell.hold(cell.tcp())
    harness.run(cfg, 0.3)
    tap = RawTorqueTap(cell)
    t0 = cell.t
    path = chain_through(t0, trajectory_points(cell, cfg), lim["cart_v_max"], lim["cart_a_max"], dwell=0.2)
    cell.ref = path
    harness.run(cfg, path.t_end - t0 + 0.3)
    dt = 1.0 / cfg["sim"]["physics_hz"]
    qd = np.array(tap.qd_true)
    u = np.array(tap.u)
    qdd = (qd[1:] - qd[:-1]) / dt
    d = qdd - u[:-1]
    w = max(1, int(round(smooth_ms / 1000 / dt)))
    kern = np.ones(w) / w
    ds = np.column_stack([np.convolve(d[:, j], kern, mode="valid") for j in range(3)])
    dd = np.diff(ds, axis=0) / dt
    return {
        "d_max": np.abs(ds).max(axis=0).tolist(),
        "d_p99": np.percentile(np.abs(ds), 99, axis=0).tolist(),
        "ddot_max": np.abs(dd).max(axis=0).tolist(),
        "ddot_p99": np.percentile(np.abs(dd), 99, axis=0).tolist(),
        "ddot_p995": np.percentile(np.abs(dd), 99.5, axis=0).tolist(),
        "samples": int(len(ds)),
        "_d": ds,
    }
