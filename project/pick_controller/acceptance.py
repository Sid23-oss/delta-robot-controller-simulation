"""Acceptance tests 1-6 (headless), logs, plots and the results table.

  1. unit tests (IK/FK, Jacobian, dynamics, control laws, trajectories, observer)
  2. step + trajectory tracking, nominal plant: FTSMC reaches the error band faster than PD,
     no instability, torque inside the limits
  3. robustness: +30 % payload + joint friction: FTSMC still meets the band, PD degrades (table)
  4. static picks: >= 95 % over 20
  5. moving-belt picks: >= 90 % over 30 picks at each of 3 belt speeds (slowest .. fastest the workspace allows)
  6. no chattering: high-frequency torque content within limits

Outputs in project/data/pick_controller/acceptance/: results.md, results.json, CSV logs of q, q_d, e, s,
tau, platform position and state, picks_*.csv, plots (error vs time log scale, torque, s, FTSMC vs PD).

Run:  .\\project\\scripts\\run.ps1 project\\pick_controller\\acceptance.py [--only=1,2,3,6] [--quick]
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
import unittest

import numpy as np

import harness
from settings import DATA_DIR, PKG_DIR, load_config

OUT = DATA_DIR / "acceptance"
OUT.mkdir(parents=True, exist_ok=True)


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isinf(v):
            return "never"
        return f"{v:.{nd}f}"
    return str(v)


# ---------------------------------------------------------------------------
# 1. unit tests
# ---------------------------------------------------------------------------
def test_units() -> dict:
    suite = unittest.defaultTestLoader.discover(str(PKG_DIR / "tests"))
    runner = unittest.TextTestRunner(verbosity=1)
    res = runner.run(suite)
    return {"ran": res.testsRun, "failures": len(res.failures), "errors": len(res.errors),
            "pass": res.wasSuccessful()}


# ---------------------------------------------------------------------------
# 2 / 3 / 6. tracking, robustness, chattering
# ---------------------------------------------------------------------------
def tracking_runs(cfg) -> dict:
    from experiments import step_test, trajectory_test

    runs = {}
    for robust in (False, True):
        scen = "robust" if robust else "nominal"
        for ctrl in ("ftsmc", "pd"):
            s = step_test(cfg, ctrl, robust, keep_log=True)
            tr = trajectory_test(cfg, ctrl, robust, keep_log=True)
            for kind, r in (("step", s), ("traj", tr)):
                log = r.pop("_log")
                write_csv(log, OUT / f"log_{kind}_{ctrl}_{scen}.csv")
                runs[(kind, ctrl, scen)] = (r, log)
                print(f"  {kind:4s} {ctrl:5s} {scen:7s} " + ", ".join(
                    f"{k}={fmt(v)}" for k, v in r.items() if k in ("settle_s", "peak_err_mm", "final_err_mm",
                                                                    "rms_err_moving_mm", "peak_tau_Nm", "hf_rms_Nm")))
    return runs


def write_csv(log: dict, path) -> None:
    from cell import LOG_COLUMNS

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNS)
        n = len(log["t"])
        for i in range(n):
            w.writerow([log[c][i] if c == "state" else f"{float(log[c][i]):.6g}" for c in LOG_COLUMNS])


def judge_tracking(cfg, runs) -> dict:
    a, tau_max = cfg["acceptance"], cfg["limits"]["tau_max"]
    band, win = a["error_band_mm"], a["settle_window"]
    sf, sp = runs[("step", "ftsmc", "nominal")][0], runs[("step", "pd", "nominal")][0]
    tf, tp = runs[("traj", "ftsmc", "nominal")][0], runs[("traj", "pd", "nominal")][0]
    checks = {
        "ftsmc step reaches band": sf["settle_s"] < win,
        "ftsmc step faster than pd": sf["settle_s"] < sp["settle_s"],
        "ftsmc trajectory stays in band while moving": tf["peak_err_moving_mm"] < band,
        "ftsmc trajectory tracks better than pd": tf["rms_err_moving_mm"] < tp["rms_err_moving_mm"],
        "no instability (final error in band)": sf["final_err_mm"] < band and tf["final_err_mm"] < band,
        "torque inside limits (no saturation)": max(sf["peak_tau_Nm"], tf["peak_tau_Nm"]) < tau_max
        and sf.get("saturated_frac", 0) == 0 and tf.get("saturated_frac", 0) == 0,
    }
    return {"checks": checks, "pass": all(checks.values())}


def judge_robust(cfg, runs) -> dict:
    a = cfg["acceptance"]
    band, win = a["error_band_mm"], a["settle_window"]
    sf, tf = runs[("step", "ftsmc", "robust")][0], runs[("traj", "ftsmc", "robust")][0]
    spn, sprob = runs[("step", "pd", "nominal")][0], runs[("step", "pd", "robust")][0]
    tpn, tprob = runs[("traj", "pd", "nominal")][0], runs[("traj", "pd", "robust")][0]
    pd_degrades = (sprob["final_err_mm"] > max(spn["final_err_mm"], band) or sprob["settle_s"] > spn["settle_s"]
                   or tprob["rms_err_moving_mm"] > 1.2 * tpn["rms_err_moving_mm"])
    checks = {
        "ftsmc step meets band under +30% payload + friction": sf["settle_s"] < win and sf["final_err_mm"] < band,
        "ftsmc trajectory meets band under +30% payload + friction": tf["peak_err_moving_mm"] < band
        and tf["final_err_mm"] < band,
        "pd degrades": pd_degrades,
    }
    return {"checks": checks, "pass": all(checks.values())}


def judge_chatter(cfg, runs) -> dict:
    a = cfg["acceptance"]
    rows = {}
    ok = True
    for (kind, ctrl, scen), (r, _) in runs.items():
        if ctrl != "ftsmc":
            continue
        frac = r.get("hf_frac")
        good = r["hf_rms_Nm"] <= a["chatter_hf_rms_max"] and (frac is None or frac <= a["chatter_hf_frac_max"])
        rows[f"{kind}/{scen}"] = {"hf_rms_Nm": r["hf_rms_Nm"], "hf_frac": frac, "tau_var_Nm_s": r["tau_var_Nm_s"],
                                  "pass": good}
        ok &= good
    return {"rows": rows, "pass": ok}


# ---------------------------------------------------------------------------
# 4 / 5. picks
# ---------------------------------------------------------------------------
def belt_speed_limit(bench, cfg) -> tuple[float, str]:
    """Fastest belt speed at which the intercept planner accepts every lane of the belt and every object
    height of the catalog, starting from home with the object upstream."""
    from messages import TargetMsg
    from robot import BELT_TOP_HEIGHT

    x0 = cfg["sim"]["robot_x"]
    lanes = (-0.40, -0.2, 0.0, 0.2, 0.40)
    heights = (0.05, 0.3, 0.6)
    best, why = 0.0, ""
    for v in np.arange(0.1, 2.51, 0.05):
        bad = None
        for y in lanes:
            for h in heights:
                msg = TargetMsg(pose=(x0 - 2.0, y, BELT_TOP_HEIGHT + h, 0.0), timestamp=bench.cell.t,
                                belt_velocity=(float(v), 0.0, 0.0), size=(0.2, 0.2, h))
                plan, reason = bench.task.plan_intercept(msg, bench.cell.t, bench.task.home)
                if plan is None:
                    bad = f"y={y:+.2f} m, height {h:.2f} m: {reason}"
                    break
            if bad:
                break
        if bad:
            why = f"at {v:.2f} m/s: {bad}"
            break
        best = float(v)
    return best, why


def run_picks(bench, cfg, n: int, speed: float, label: str) -> dict:
    x0 = cfg["sim"]["robot_x"]
    bench.set_belt_speed(speed)
    records, excluded = [], 0
    while len(records) < n:
        y = float(bench.rng.uniform(-0.40, 0.40))
        if speed == 0.0:
            obj = bench.spawn(x0 + float(bench.rng.uniform(-0.45, 0.45)), y)
            if not bench.settle(obj):
                excluded += 1  # keeps rolling on a stopped belt: not a static target
                bench.park(obj)
                continue
        else:
            # spawn upstream far enough to ride ~1.5 s (settle on the moving belt) before it is measured
            obj = bench.spawn(x0 - 1.4 - 1.5 * speed, y)
            if not settle_on_belt(bench, obj, speed):
                excluded += 1
                bench.park(obj)
                continue
        rec = bench.pick(obj, speed)
        rec["label"] = label
        records.append(rec)
        bench.park(obj)
        print(f"  [{label}] {len(records):2d}/{n} {rec['object']:14s} {'OK  ' if rec['success'] else 'FAIL'} "
              f"{rec['reason']}")
    keys = sorted({k for r in records for k in r})
    with open(OUT / f"picks_{label}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)
    succ = sum(r["success"] for r in records)
    cycles = [r["cycle_s"] for r in records if r["success"]]
    fails = {}
    for r in records:
        if not r["success"]:
            fails[r["reason"]] = fails.get(r["reason"], 0) + 1
    return {"speed": speed, "n": n, "success": succ, "rate": succ / n, "excluded_still_rolling": excluded,
            "mean_cycle_s": float(np.mean(cycles)) if cycles else math.nan, "failures": fails}


def settle_on_belt(bench, obj, speed: float, max_s: float = 3.0) -> bool:
    """Object rides with the belt (|v - v_belt| small, not spinning) for 0.3 s."""
    from isaacsim.core.experimental.prims import RigidPrim

    rp = RigidPrim(obj.path)
    t0, since = bench.cell.t, None
    harness.run(bench.cfg, 0.3)
    while bench.cell.t - t0 < max_s:
        v, w = (a.numpy()[0] for a in rp.get_velocities())
        if np.linalg.norm(v - [speed, 0, 0]) < 0.005 and np.linalg.norm(w) < 0.05:
            since = bench.cell.t if since is None else since
            if bench.cell.t - since >= 0.3:
                return True
        else:
            since = None
        harness.run(bench.cfg, 0.05)
    return False


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plots(runs) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    colors = {"ftsmc": "tab:blue", "pd": "tab:orange"}
    for kind in ("step", "traj"):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for col, scen in enumerate(("nominal", "robust")):
            ax = axes[0, col]
            for ctrl in ("ftsmc", "pd"):
                r, log = runs[(kind, ctrl, scen)]
                t = log["t"] - log["t"][0]
                ax.semilogy(t, np.maximum(log["err_mm"], 1e-4), color=colors[ctrl], lw=1, label=ctrl.upper())
            ax.axhline(1.0, color="k", ls="--", lw=0.8, label="1 mm band")
            ax.set_title(f"{kind} - {scen}: TCP error (log)")
            ax.set_xlabel("time (s)")
            ax.set_ylabel("mm")
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=8)
            ax = axes[1, col]
            for ctrl in ("ftsmc", "pd"):
                r, log = runs[(kind, ctrl, scen)]
                t = log["t"] - log["t"][0]
                ax.plot(t, log["tau1"], color=colors[ctrl], lw=0.8, label=f"{ctrl.upper()} tau1")
            ax.set_title(f"{kind} - {scen}: joint 1 torque")
            ax.set_xlabel("time (s)")
            ax.set_ylabel("N m")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = OUT / f"plot_{kind}_ftsmc_vs_pd.png"
        fig.savefig(p, dpi=105)
        plt.close(fig)
        files.append(p.name)
    # sliding variable + all joint torques of the FTSMC
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for col, kind in enumerate(("step", "traj")):
        r, log = runs[(kind, "ftsmc", "robust")]
        t = log["t"] - log["t"][0]
        for j in (1, 2, 3):
            axes[0, col].plot(t, log[f"s{j}"], lw=0.8, label=f"s{j}")
            axes[1, col].plot(t, log[f"tau{j}"], lw=0.8, label=f"tau{j}")
        axes[0, col].set_title(f"FTSMC sliding variable s - {kind}, robust")
        axes[0, col].set_ylabel("rad/s")
        axes[1, col].set_title(f"FTSMC torque - {kind}, robust")
        axes[1, col].set_ylabel("N m")
        for ax in axes[:, col]:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_xlabel("time (s)")
    fig.tight_layout()
    p = OUT / "plot_ftsmc_s_and_torque.png"
    fig.savefig(p, dpi=105)
    plt.close(fig)
    files.append(p.name)
    return files


# ---------------------------------------------------------------------------
def main():
    args = {a.split("=")[0]: (a.split("=")[1] if "=" in a else True) for a in sys.argv[1:]}
    only = set(args.get("--only", "1,2,3,4,5,6").split(","))
    quick = "--quick" in args
    cfg = load_config()
    t_start = time.time()
    results = {"config": {k: cfg[k] for k in ("ftsmc", "pd", "control", "limits")}}

    from control_laws import ftsm_settling_time

    g = cfg["ftsmc"]
    ts = ftsm_settling_time(g["alpha"], g["beta"], g["gamma"], cfg["design"]["e0"])
    print(f"FTSMC theoretical sliding-phase settling time T_s(e0 = {cfg['design']['e0']} rad) = {ts:.4f} s")
    results["T_s"] = ts

    if "1" in only:
        print("== 1. unit tests")
        results["1_unit"] = test_units()

    harness.start(headless=True)
    runs = None
    if only & {"2", "3", "6"}:
        print("== 2/3/6. tracking runs")
        runs = tracking_runs(cfg)
        table = {f"{k[0]}/{k[1]}/{k[2]}": r for k, (r, _) in runs.items()}
        results["tracking"] = table
        if "2" in only:
            results["2_tracking"] = judge_tracking(cfg, runs)
        if "3" in only:
            results["3_robust"] = judge_robust(cfg, runs)
        if "6" in only:
            results["6_chatter"] = judge_chatter(cfg, runs)
        results["plots"] = plots(runs)

    if only & {"4", "5"}:
        from pick_scenario import PickBench

        bench = PickBench(cfg, seed=7)
        a = cfg["acceptance"]
        if "4" in only:
            print("== 4. static picks")
            r4 = run_picks(bench, cfg, 5 if quick else a["static_picks"], 0.0, "static")
            r4["pass"] = r4["rate"] >= a["static_success"]
            results["4_static"] = r4
        if "5" in only:
            print("== 5. moving belt picks")
            v_fast, why = belt_speed_limit(bench, cfg)
            v_slow = 0.1
            speeds = [v_slow, round((v_slow + v_fast) / 2, 2), v_fast]
            print(f"  fastest belt speed the workspace allows: {v_fast:.2f} m/s ({why})")
            res5 = {"fastest_allowed": v_fast, "limit_reason": why, "speeds": {}}
            for v in speeds:
                r = run_picks(bench, cfg, 6 if quick else a["belt_picks_per_speed"], v, f"belt_{v:.2f}")
                r["pass"] = r["rate"] >= a["belt_success"]
                res5["speeds"][f"{v:.2f}"] = r
            res5["pass"] = all(r["pass"] for r in res5["speeds"].values())
            results["5_belt"] = res5

    results["wall_time_s"] = round(time.time() - t_start, 1)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    write_report(cfg, results, runs)
    harness.close()


def write_report(cfg, R, runs) -> None:
    a = cfg["acceptance"]
    L = ["# Pick controller - acceptance results", ""]
    L.append(f"FTSMC gains: alpha={cfg['ftsmc']['alpha']:.3f}, beta={cfg['ftsmc']['beta']:.4f}, "
             f"gamma={cfg['ftsmc']['gamma']}, k1={cfg['ftsmc']['k1']:.2f}, k2={cfg['ftsmc']['k2']:.1f}, "
             f"phi={cfg['ftsmc']['phi']:.4f}, v_max={cfg['ftsmc']['v_max']:.1f}; "
             f"PD: Kp={cfg['pd']['kp']:.0f}, Kd={cfg['pd']['kd']:.1f}; physics/control "
             f"{cfg['sim']['physics_hz']} Hz; velocity estimate {cfg['control']['velocity_estimator']}")
    L.append(f"Theoretical FTSMC sliding-phase settling time T_s(e0 = {cfg['design']['e0']} rad) = {R['T_s']:.4f} s")
    L.append("")
    summary = []
    if "1_unit" in R:
        u = R["1_unit"]
        summary.append(("1. unit tests", u["pass"], f"{u['ran']} tests, {u['failures']} failures, {u['errors']} errors"))
    for key, name in (("2_tracking", "2. step + trajectory tracking"), ("3_robust", "3. robustness"),
                      ("6_chatter", "6. no chattering")):
        if key in R:
            detail = "; ".join(f"{k}: {'ok' if v else 'FAIL'}" for k, v in R[key].get("checks", {}).items()) \
                if "checks" in R[key] else "; ".join(f"{k}: HF {fmt(v['hf_rms_Nm'], 2)} N m"
                                                      + (f", {100 * v['hf_frac']:.2f} %" if v["hf_frac"] is not None else "")
                                                      for k, v in R[key]["rows"].items())
            summary.append((name, R[key]["pass"], detail))
    if "4_static" in R:
        r = R["4_static"]
        summary.append(("4. static picks", r["pass"], f"{r['success']}/{r['n']} = {100 * r['rate']:.0f} % "
                        f"(need {100 * a['static_success']:.0f} %), {r['excluded_still_rolling']} excluded (kept rolling)"))
    if "5_belt" in R:
        r = R["5_belt"]
        det = ", ".join(f"{v} m/s: {s['success']}/{s['n']} = {100 * s['rate']:.0f} %" for v, s in r["speeds"].items())
        summary.append(("5. moving-belt picks", r["pass"], det + f" (fastest allowed {r['fastest_allowed']:.2f} m/s)"))
    L.append("| Test | Result | Detail |")
    L.append("|---|---|---|")
    for name, ok, det in summary:
        L.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {det} |")
    L.append("")
    if runs:
        L.append("## Tracking results (5 cm Cartesian step; min-jerk tour at 2.5 m/s, 25 m/s^2)")
        L.append("")
        L.append("| Test | Controller | Plant | Settling to 1 mm (s) | Peak error (mm) | Overshoot (%) | RMS error moving (mm) "
                 "| Final error (mm) | Peak torque (N m) | HF torque > 50 Hz (N m) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for (kind, ctrl, scen), (r, _) in runs.items():
            settle = r["settle_s"] if kind == "step" else r.get("settle_after_end_s")
            peak = r["peak_err_mm"] if kind == "step" else r.get("peak_err_moving_mm")
            L.append(f"| {kind} | {ctrl.upper()} | {scen} | {fmt(settle)} | {fmt(peak, 2)} | "
                     f"{fmt(r.get('overshoot_pct'), 1)} | {fmt(r.get('rms_err_moving_mm'), 3)} | "
                     f"{fmt(r['final_err_mm'], 3)} | {fmt(r['peak_tau_Nm'], 1)} | {fmt(r['hf_rms_Nm'], 2)} |")
        L.append("")
        L.append("Plant 'robust' = +30 % payload the model doesn't know (2.6 kg vs 2.0 kg) + joint friction "
                 f"(static {a['friction']['static']} N m, dynamic {a['friction']['dynamic']} N m, viscous "
                 f"{a['friction']['viscous']} N m s/rad) + encoder quantisation and velocity noise (always on).")
        L.append("")
    for key in ("4_static", "5_belt"):
        if key not in R:
            continue
        L.append(f"## {'Static' if key == '4_static' else 'Moving-belt'} picks")
        L.append("")
        rows = [R[key]] if key == "4_static" else list(R[key]["speeds"].values())
        L.append("| Belt speed (m/s) | Success | Rate | Mean cycle (s) | Excluded (kept rolling) | Failure reasons |")
        L.append("|---|---|---|---|---|---|")
        for r in rows:
            L.append(f"| {r['speed']:.2f} | {r['success']}/{r['n']} | {100 * r['rate']:.0f} % | {fmt(r['mean_cycle_s'], 2)} | "
                     f"{r['excluded_still_rolling']} | {'; '.join(f'{k} x{v}' for k, v in r['failures'].items()) or '-'} |")
        if key == "5_belt":
            L.append("")
            L.append(f"Fastest belt speed the workspace allows: {R[key]['fastest_allowed']:.2f} m/s - next step fails "
                     f"{R[key]['limit_reason']}")
        L.append("")
    if "plots" in R:
        L.append("Plots: " + ", ".join(R["plots"]))
    L.append(f"\nWall time {R['wall_time_s']} s")
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
