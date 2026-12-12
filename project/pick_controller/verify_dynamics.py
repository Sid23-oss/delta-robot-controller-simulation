"""Dynamics model check: predicted torque vs the torque the simulator actually needed.

Drive the robot along an exciting trajectory (any controller - only the realised motion matters),
record the applied torque tau_k and the true joint state (q_k, qd_k) each physics step, then

    qdd_k       = (qd_{k+1} - qd_k) / dt            (what the simulator produced with tau_k)
    tau_model_k = M(q_k) qdd_k + C(q_k, qd_k) qd_k + G(q_k)

Mismatch = tau_applied - tau_model, reported as NRMSE = rms(mismatch) / rms(tau_applied) per joint,
raw and after a 10 ms moving average (removes the solver's step-to-step jitter).

Run:  .\\project\\scripts\\run.ps1 project\\pick_controller\\verify_dynamics.py
"""

from __future__ import annotations

import json
import sys

import numpy as np

import harness
from settings import DATA_DIR, load_config


def exciting_points(cell, n: int, seed: int):
    import robot as robot_mod

    rng = np.random.default_rng(seed)
    pts = [cell.tcp()]
    while len(pts) < n:
        r, a = 0.55 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        z = rng.uniform(robot_mod.BELT_TOP_HEIGHT + 0.05, robot_mod.BELT_TOP_HEIGHT + 0.65)
        p = cell.base + [r * np.cos(a), r * np.sin(a), z - cell.base[2]]
        if cell.kin.reachable(p - cell.base, np.radians(5), 0.1, 0.1)[0]:
            pts.append(p)
    return pts


def run_case(cfg, label: str, payload: float, seed: int):
    from trajectory import chain_through

    scene, cell = harness.setup(cfg, controller="pd", tool_extra_mass=payload, model_payload=payload)
    harness.run(cfg, 0.3)  # settle at home
    log = {"q": [], "qd": [], "tau": []}

    def rec(c, dt):
        q, qd = c.plant.read()
        log["q"].append(q)
        log["qd"].append(qd)
        log["tau"].append(c.plant.last_tau.copy())

    cell.on_step.append(rec)
    lim = cfg["limits"]
    path = chain_through(cell.t, exciting_points(cell, 12, seed), lim["cart_v_max"], lim["cart_a_max"])
    cell.ref = path
    harness.run(cfg, path.t_end - cell.t + 0.2)
    cell.on_step.remove(rec)

    from dynamics import DeltaDynamics

    dt = 1.0 / cfg["sim"]["physics_hz"]
    q, qd, tau = (np.array(log[k]) for k in ("q", "qd", "tau"))
    qdd = (qd[1:] - qd[:-1]) / dt
    q, qd, tau = q[:-1], qd[:-1], tau[:-1]

    def smooth(x, w=10):
        kern = np.ones(w) / w
        return np.column_stack([np.convolve(x[:, j], kern, mode="same") for j in range(x.shape[1])])

    res = {"case": label, "payload_kg": payload, "samples": len(q), "duration_s": round(len(q) * dt, 2),
           "tau_rms": np.sqrt((tau**2).mean(0)).round(2).tolist(),
           "peak_tau": np.abs(tau).max(0).round(1).tolist(),
           "peak_qdd": np.abs(qdd).max(0).round(1).tolist()}
    models = {}
    for name, dyn in (("lumped", DeltaDynamics(cell.kin, cell.params.with_rod_correction(False))),
                      ("exact_rod", DeltaDynamics(cell.kin, cell.params.with_rod_correction()))):
        model = np.array([dyn.inverse(q[k], qd[k], qdd[k]) for k in range(len(q))])
        models[name] = model
        for tag, a, b in (("raw", tau, model), ("10ms", smooth(tau), smooth(model))):
            err = a - b
            res[f"{name}_nrmse_{tag}"] = (np.sqrt((err**2).mean(0)) / np.sqrt((a**2).mean(0))).round(4).tolist()
            res[f"{name}_max_err_{tag}_Nm"] = np.abs(err).max(0).round(2).tolist()
    return res, (np.arange(len(q)) * dt, tau, models)


def main():
    cfg = load_config()
    harness.start(headless="--gui" not in sys.argv)
    results, curves = [], {}
    for label, payload, seed in (("no payload", 0.0, 1), ("2 kg payload", 2.0, 2)):
        res, curve = run_case(cfg, label, payload, seed)
        results.append(res)
        curves[label] = curve
        print(json.dumps(res))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(curves), 1, figsize=(11, 3.4 * len(curves)), sharex=False)
    for ax, (label, (t, tau, models)) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot(t, tau[:, 0], lw=1.2, color="black", label="sim (applied) joint 1")
        ax.plot(t, tau[:, 0] - models["lumped"][:, 0], lw=0.8, color="crimson", label="mismatch, lumped rods")
        ax.plot(t, tau[:, 0] - models["exact_rod"][:, 0], lw=0.8, color="tab:blue", label="mismatch, exact rods")
        ax.set_title(f"Model vs simulator torque - {label}")
        ax.set_ylabel("N m")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    np.atleast_1d(axes)[-1].set_xlabel("time (s)")
    fig.tight_layout()
    out = DATA_DIR / "dynamics_check.png"
    fig.savefig(out, dpi=110)
    (DATA_DIR / "dynamics_check.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"saved {out}")
    harness.close()


if __name__ == "__main__":
    main()
