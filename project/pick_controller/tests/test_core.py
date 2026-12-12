"""Unit tests: kinematics, dynamics model, control laws, trajectories (no simulator needed).

Run:  .\\project\\scripts\\run.ps1 -m unittest discover -s project\\pick_controller\\tests -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "simulation"))

import robot as robot_mod  # noqa: E402  (geometry / masses of the asset)
from control_laws import (FTSMC, FTSMCGains, design_sliding_gains, ftsm_settling_time,  # noqa: E402
                          supertwisting_gains)
from dynamics import DeltaDynamics, params_from_robot_module  # noqa: E402
from kinematics import DeltaKinematics, geometry_from_asset  # noqa: E402
from trajectory import plan_segment  # noqa: E402

GEO = geometry_from_asset()
KIN = DeltaKinematics(GEO)
DYN = DeltaDynamics(KIN, params_from_robot_module())
Z_LO = robot_mod.TCP_Z_MIN - robot_mod.BASE_Z
Z_HI = robot_mod.TCP_Z_MAX - robot_mod.BASE_Z
R = robot_mod.REACH_RADIUS


def workspace_points(n=7):
    for z in np.linspace(Z_LO, Z_HI, n):
        for x in np.linspace(-R, R, n):
            for y in np.linspace(-R, R, n):
                if x * x + y * y <= R * R:
                    yield np.array([x, y, z])


class TestKinematics(unittest.TestCase):
    def test_fk_ik_roundtrip(self):
        worst = 0.0
        for p in workspace_points():
            q = KIN.ik(p)
            self.assertIsNotNone(q, f"IK failed inside the work envelope at {p}")
            worst = max(worst, float(np.linalg.norm(KIN.fk(q) - p)))
        self.assertLess(worst, 1e-9)

    def test_ik_fk_roundtrip(self):
        rng = np.random.default_rng(0)
        home = KIN.ik(np.array([0.0, 0.0, 0.5 * (Z_LO + Z_HI)]))
        n = 0
        for _ in range(500):
            q = home + rng.uniform(-0.4, 0.4, 3)
            p = KIN.fk(q)
            if p is None:
                continue
            q2 = KIN.ik(p)
            if q2 is None:
                continue
            n += 1
            self.assertLess(float(np.abs(q2 - q).max()), 1e-9)
        self.assertGreater(n, 400)

    def test_matches_asset_kinematics(self):
        """Our IK equals the robot.py IK the simulated asset was built with."""
        for p in list(workspace_points(4)):
            np.testing.assert_allclose(KIN.ik(p), robot_mod.inverse_kinematics(p), atol=1e-12)

    def test_workspace_limits(self):
        for p in workspace_points():
            q = KIN.ik(p)
            self.assertTrue(KIN.within_joint_limits(q), f"joint limit inside the envelope at {p}")
        # far outside the arm reach -> unreachable
        self.assertIsNone(KIN.ik(np.array([3.0, 0.0, Z_LO])))
        self.assertIsNone(KIN.ik(np.array([0.0, 0.0, -5.0])))
        ok, reason = KIN.reachable(np.array([3.0, 0.0, Z_LO]))
        self.assertFalse(ok)
        self.assertIn("envelope", reason)

    def test_jacobian_finite_difference(self):
        rng = np.random.default_rng(1)
        h = 1e-6
        for p in list(workspace_points(5))[::3]:
            q = KIN.ik(p)
            J = KIN.jacobian(q)
            Jn = np.column_stack([(KIN.fk(q + h * np.eye(3)[k]) - KIN.fk(q - h * np.eye(3)[k])) / (2 * h)
                                  for k in range(3)])
            np.testing.assert_allclose(J, Jn, atol=1e-6)
            qd = rng.normal(size=3)
            # d/dt (J q_dot) at constant q_dot  ==  J_dot q_dot
            jd = (KIN.jacobian(q + h * qd) @ qd - KIN.jacobian(q - h * qd) @ qd) / (2 * h)
            np.testing.assert_allclose(KIN.jdot_qdot(q, qd), jd, atol=1e-5)

    def test_singularities(self):
        # inside the envelope: well away from both singularity types
        for p in workspace_points(5):
            m = KIN.singularity_measures(KIN.ik(p))
            self.assertGreater(m["parallel"], 0.05)
            self.assertGreater(m["serial"], 0.05)
            self.assertLess(m["cond"], 50.0)
        # stretch arm 1 towards full extension: find the reach boundary by bisection; the serial
        # measure -> 0 there (it falls like sqrt(distance to the boundary)) and J conditioning blows up
        u = GEO.radial[0]
        lo, hi = 0.0, 3.0  # IK solvable at lo, not at hi
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if KIN.ik(u * mid + [0, 0, Z_LO]) is not None else (lo, mid)
        near = KIN.singularity_measures(KIN.ik(u * (lo - 1e-7) + [0, 0, Z_LO]))
        inside = KIN.singularity_measures(KIN.ik(np.array([0.0, 0.0, Z_LO])))
        self.assertLess(near["serial"], 1e-2, "serial measure did not approach 0 at the reach boundary")
        self.assertGreater(near["cond"], 10 * inside["cond"])
        ok, reason = KIN.reachable(u * (lo - 1e-4) + [0, 0, Z_LO])
        self.assertFalse(ok)
        self.assertIn("singularity", reason)


class TestDynamics(unittest.TestCase):
    def test_inverse_forward_roundtrip(self):
        rng = np.random.default_rng(2)
        for p in list(workspace_points(4)):
            q = KIN.ik(p)
            qd, qdd = rng.normal(size=3), rng.normal(size=3) * 5
            tau = DYN.inverse(q, qd, qdd)
            np.testing.assert_allclose(DYN.forward(q, qd, tau), qdd, atol=1e-9)

    def test_mass_matrix_spd(self):
        for p in workspace_points(5):
            M, _, _ = DYN.terms(KIN.ik(p), np.zeros(3))
            self.assertTrue(np.allclose(M, M.T))
            self.assertGreater(np.linalg.eigvalsh(M).min(), 0.0)

    def test_energy_conservation(self):
        """Unforced motion (tau = 0 except gravity is part of the model) conserves energy: checks M, C, G together."""
        q = KIN.ik(np.array([0.1, -0.05, 0.5 * (Z_LO + Z_HI)]))
        qd = np.array([0.8, -0.5, 0.3])
        dt, e0 = 1e-4, DYN.energy(q, qd)

        def f(x):
            return np.concatenate([x[3:], DYN.forward(x[:3], x[3:], np.zeros(3))])

        x = np.concatenate([q, qd])
        for _ in range(2000):  # 0.2 s RK4
            k1 = f(x)
            k2 = f(x + dt / 2 * k1)
            k3 = f(x + dt / 2 * k2)
            k4 = f(x + dt * k3)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        drift = abs(DYN.energy(x[:3], x[3:]) - e0)
        self.assertLess(drift, 1e-6, f"energy drift {drift} J")

    def test_rod_correction_consistent(self):
        """Exact-rod model: M stays SPD and unforced motion still conserves energy (checks the numeric C)."""
        dyn = DeltaDynamics(KIN, params_from_robot_module().with_rod_correction())
        for p in workspace_points(4):
            M, _, _ = dyn.terms(KIN.ik(p), np.zeros(3))
            self.assertGreater(np.linalg.eigvalsh(M).min(), 0.0)
        q = KIN.ik(np.array([0.1, -0.05, 0.5 * (Z_LO + Z_HI)]))
        qd = np.array([0.8, -0.5, 0.3])
        dt, e0 = 2e-4, dyn.energy(q, qd)

        def f(x):
            return np.concatenate([x[3:], dyn.forward(x[:3], x[3:], np.zeros(3))])

        x = np.concatenate([q, qd])
        for _ in range(1000):
            k1 = f(x)
            k2 = f(x + dt / 2 * k1)
            k3 = f(x + dt / 2 * k2)
            k4 = f(x + dt * k3)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.assertLess(abs(dyn.energy(x[:3], x[3:]) - e0), 1e-5)

    def test_gravity_matches_potential(self):
        q = KIN.ik(np.array([0.2, 0.1, Z_LO + 0.2]))
        h = 1e-6
        grad = np.array([(DYN.energy(q + h * np.eye(3)[k], np.zeros(3)) - DYN.energy(q - h * np.eye(3)[k], np.zeros(3)))
                         / (2 * h) for k in range(3)])
        np.testing.assert_allclose(DYN.terms(q, np.zeros(3))[2], grad, atol=1e-5)


class TestControl(unittest.TestCase):
    def test_settling_time_formula(self):
        a, b, g, e0 = 8.0, 2.0, 0.6, 0.3
        ts = ftsm_settling_time(a, b, g, e0)
        e, t, dt = e0, 0.0, 1e-6
        while e > 1e-12 and t < 10:
            e -= (a * e + b * e**g) * dt
            t += dt
        self.assertAlmostEqual(t, ts, delta=0.002 * ts)

    def test_gain_design_hits_target(self):
        alpha, beta = design_sliding_gains(0.15, 0.2, 0.6, 0.01)
        self.assertAlmostEqual(ftsm_settling_time(alpha, beta, 0.6, 0.2), 0.15, places=4)
        self.assertAlmostEqual(alpha * 0.01, beta * 0.01**0.6, places=10)

    def test_observer_beats_lowpass(self):
        """Known motion + noisy encoder/velocity: the model-based observer has less error than the low-pass
        filter, even when the model acceleration is 20 % wrong plus an offset (the observer's d state takes it)."""
        from control_laws import KalmanVelocityObserver, VelocityFilter

        rng = np.random.default_rng(3)
        dt, res, sv = 1e-3, 2 * np.pi / 2**20, 0.01
        obs = KalmanVelocityObserver(dt, res / np.sqrt(12), sv, 600.0)
        lp = VelocityFilter(120.0)
        t = np.arange(0, 2.0, dt)
        w = 2 * np.pi * 2.0
        q = 0.4 * np.sin(w * t)[:, None] * np.ones(3)
        qd = 0.4 * w * np.cos(w * t)[:, None] * np.ones(3)
        qdd = -0.4 * w * w * np.sin(w * t)[:, None] * np.ones(3)
        e_obs, e_lp = [], []
        for k in range(len(t)):
            qm = np.round(q[k] / res) * res
            qdm = qd[k] + rng.normal(0, sv, 3)
            a_model = 0.8 * qdd[k - 1] + 2.0 if k else np.zeros(3)  # deliberately wrong model acceleration
            v_obs = obs(qm, qdm, a_model)
            v_lp = lp(qdm, dt)
            if k > 200:
                e_obs.append(v_obs - qd[k])
                e_lp.append(v_lp - qd[k])
        rms_obs, rms_lp = np.sqrt(np.mean(np.square(e_obs))), np.sqrt(np.mean(np.square(e_lp)))
        self.assertLess(rms_obs, 0.5 * rms_lp, f"observer {rms_obs:.4f} vs low-pass {rms_lp:.4f} rad/s")

    def test_ftsmc_converges_on_model_plant_with_disturbance(self):
        """Exact plant = model + bounded, smoothly varying disturbance (rad/s^2): finite-time convergence."""
        alpha, beta = design_sliding_gains(0.2, 0.1, 0.6, 0.005)
        L = 400.0  # bound on |d_dot|
        k1, k2 = supertwisting_gains(L)
        ctrl = FTSMC(DYN, 1e4, FTSMCGains(alpha, beta, 0.6, k1, k2, v_max=100.0))
        q_d = KIN.ik(np.array([0.0, 0.0, 0.5 * (Z_LO + Z_HI)]))
        q, qd, dt = q_d + 0.1, np.zeros(3), 1e-4
        errs = []
        for i in range(int(1.0 / dt)):
            t = i * dt
            out = ctrl.compute(dt, q, qd, q_d, np.zeros(3), np.zeros(3))
            d = 20.0 * np.sin(2 * np.pi * 3 * t + np.arange(3))  # |d| = 20, |d_dot| = 377 < L
            qdd = DYN.forward(q, qd, out.tau) + d
            qd = qd + qdd * dt
            q = q + qd * dt
            errs.append(float(np.abs(q - q_d).max()))
        self.assertLess(max(errs[int(0.6 / dt):]), 1e-4, "did not converge despite the disturbance")


class TestTrajectory(unittest.TestCase):
    def test_limits_and_boundaries(self):
        p0, p1 = np.array([0.0, 0.0, -1.0]), np.array([0.4, -0.3, -1.4])
        seg = plan_segment(0.0, p0, p1, v_max=2.0, a_max=20.0)
        v, a = seg.peaks(1000)
        self.assertLessEqual(v, 2.0 * 1.001)
        self.assertLessEqual(a, 20.0 * 1.001)
        np.testing.assert_allclose(seg(0.0)[0], p0, atol=1e-12)
        np.testing.assert_allclose(seg(seg.t_end)[0], p1, atol=1e-12)
        np.testing.assert_allclose(seg(seg.t_end)[1], 0.0, atol=1e-9)

    def test_moving_end_velocity(self):
        vb = np.array([0.5, 0.0, 0.0])
        seg = plan_segment(1.0, [0, 0, -1.0], [0.3, 0.1, -1.4], 2.0, 20.0, v1=vb)
        np.testing.assert_allclose(seg(seg.t_end)[1], vb, atol=1e-9)
        np.testing.assert_allclose(seg(seg.t_end + 0.5)[0], seg(seg.t_end)[0] + 0.5 * vb, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
