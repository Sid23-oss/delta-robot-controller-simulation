"""Intercept planning / reachability / rejection reasons (no simulator: a stand-in cell)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "simulation"))

import robot as robot_mod  # noqa: E402
from kinematics import DeltaKinematics, geometry_from_asset  # noqa: E402
from messages import TargetMsg  # noqa: E402
from settings import load_config  # noqa: E402
from task import PickTask  # noqa: E402

CFG = load_config()
BELT = robot_mod.BELT_TOP_HEIGHT


class FakeCell:
    def __init__(self):
        self.kin = DeltaKinematics(geometry_from_asset())
        self.base = np.array([CFG["sim"]["robot_x"], 0.0, robot_mod.BASE_Z])
        self.t = 10.0
        self.p_ref = self.base + robot_mod.HOME_TCP_LOCAL
        self.on_step = []
        self.state = "IDLE"
        self.ref = None

    def tcp(self):
        return self.p_ref.copy()


class TestIntercept(unittest.TestCase):
    def setUp(self):
        self.cell = FakeCell()
        self.task = PickTask(self.cell, gripper=None, source=None, cfg=CFG)
        self.x0 = CFG["sim"]["robot_x"]

    def msg(self, x, y, z, v=0.0, t=None):
        return TargetMsg(pose=(x, y, z, 0.0), timestamp=self.cell.t if t is None else t, belt_velocity=(v, 0, 0),
                         size=(0.2, 0.2, z - BELT))

    def test_static_reachable(self):
        plan, why = self.task.plan_intercept(self.msg(self.x0 + 0.2, 0.1, BELT + 0.1), self.cell.t, self.cell.p_ref)
        self.assertIsNotNone(plan, why)
        np.testing.assert_allclose(plan.p_grasp[:2], [self.x0 + 0.2, 0.1], atol=1e-9)
        self.assertAlmostEqual(plan.p_grasp[2], BELT + 0.1 - CFG["task"]["grasp_press"], places=9)

    def test_static_unreachable_has_reason(self):
        plan, why = self.task.plan_intercept(self.msg(self.x0 + 1.5, 0.0, BELT + 0.1), self.cell.t, self.cell.p_ref)
        self.assertIsNone(plan)
        self.assertIn("unreachable", why)

    def test_moving_intercept_inside_workspace_and_latency(self):
        v = 0.5
        t_meas = self.cell.t - 0.05  # pose measured 50 ms ago (perception latency)
        m = self.msg(self.x0 - 1.5, 0.2, BELT + 0.1, v=v, t=t_meas)
        plan, why = self.task.plan_intercept(m, self.cell.t, self.cell.p_ref)
        self.assertIsNotNone(plan, why)
        expected = np.array(m.position_at(plan.t_grasp))  # uses the measurement time, not "now"
        np.testing.assert_allclose(plan.p_grasp[:2], expected[:2], atol=1e-9)
        self.assertTrue(self.task._reachable(plan.p_grasp)[0])
        self.assertGreater(plan.t_hover, self.cell.t)  # it waits for the object to come into reach
        # TRACK ends exactly at the hover point with the belt velocity
        p, vel, _ = plan.track(plan.t_hover)
        np.testing.assert_allclose(p, plan.p_hover, atol=1e-9)
        np.testing.assert_allclose(vel, [v, 0, 0], atol=1e-9)

    def test_too_fast_is_rejected_with_numbers(self):
        # faster than the TCP can move at all
        plan, why = self.task.plan_intercept(self.msg(self.x0 - 2.0, 0.4, BELT + 0.1, v=6.0), self.cell.t,
                                             self.cell.p_ref)
        self.assertIsNone(plan)
        self.assertIn("speed limit", why)
        # within the TCP limit, but the object crosses the reach window too quickly near the belt edge
        plan, why = self.task.plan_intercept(self.msg(self.x0 - 2.0, 0.4, BELT + 0.1, v=2.2), self.cell.t,
                                             self.cell.p_ref)
        if plan is None:
            self.assertTrue("too fast" in why or "no feasible" in why, why)

    def test_off_belt_lane_never_enters(self):
        plan, why = self.task.plan_intercept(self.msg(self.x0 - 2.0, 1.4, BELT + 0.1, v=0.3), self.cell.t,
                                             self.cell.p_ref)
        self.assertIsNone(plan)
        self.assertIn("never enters", why)


if __name__ == "__main__":
    unittest.main(verbosity=2)
