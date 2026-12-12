"""Picking algorithm: which object each robot takes next, and the pick-and-place sequence.

Target choice - priority tree, rebuilt every PLAN_PERIOD from the robot's CURRENT TCP:

    robot 1
    |-- class #59 (rank 1, 25.03 USD)          <- classes in market-value order
    |     |-- track 12   0.31 m away, intercept +0.8 s     <- tracks nearest-first
    |     `-- track 15   no intercept (leaves reach before the robot gets there)
    `-- class #87 (rank 2, 22.37 USD)
          `-- track 9    0.55 m away, intercept +1.1 s

  Depth-first: the first track with a feasible intercept in the highest-value
  class wins. Distance is measured from where the robot is now, not from (0, 0).

Intercept: earliest time t at which (a) the robot can reach the point above the
object's predicted position with a time-optimal move from its current state and
(b) the object stays reachable for the whole pick (optimisation_technique).

Sequence per pick (control mode in brackets):
  APPROACH   [motion]     quintic to just above the moving object, arriving at belt speed
  DESCEND    [hybrid]     x/y track the object, z: guarded move, then regulate the contact force
  GRIP       [hybrid]     vacuum on at full pressure (centre of mass still unknown), wait for the seal
  TEST_LIFT  [motion]     lift 3 cm while stopping the belt-following motion
  MEASURE    [hold]       F/T sensor -> real mass + centre-of-mass offset of the item
     -> pressure needed for the carry, at the planned acceleration:
        OK          lower the vacuum to what is needed (saves air), carry at full speed
        too high    centre of mass far from the cup: put it back and re-grip over the
                    centre of mass (REGRIP), once; otherwise carry with a lower acceleration
        impossible  put it back, give up
  TRANSFER   [impedance]  up over the rails, across to the bin, down - compliant to bumps
  RELEASE                 vacuum off over the bin
  RETREAT    [motion]     back to the ready pose (or straight to the next target)
"""

from __future__ import annotations

import json
import math
import os

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

import config
import robot as robot_mod
from conveyor import BELT_TOP_HEIGHT, RAIL_HEIGHT
from optimisation_technique import (
    G, earliest_true, max_accel_for_pressure, minimum_vacuum_pressure,
)
from robot_controller import (
    CUP_RADIUS, VACUUM_MAX_PRESSURE, CartesianCommand, ControlMode, Path, Quintic, segment_duration,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
V_MAX = 2.5  # m/s, Cartesian speed limit
A_MAX = 12.0  # m/s^2, Cartesian acceleration limit (lowered per item by the vacuum check)
PLAN_PERIOD = 0.1  # s between priority-tree rebuilds while idle
PLAN_HORIZON = 6.0  # s ahead searched for an intercept
PICK_REACH_TIME = 0.7  # s the object must stay reachable after the intercept (descend + grip)
WORK_WINDOW_X = 0.6  # m each side of the robot along the belt; keeps the arm out of the camera views
APPROACH_CLEARANCE = 0.02  # m above the object's top for the approach end point
APPROACH_SPEED = 0.10  # m/s guarded descent until contact
FORCE_REF = 15.0  # N contact force while sealing
CONTACT_SETTLE = 0.05  # s of steady contact before the vacuum is switched on
MISS_DEPTH = 0.05  # m below the expected top without contact -> nothing there
GRIP_TIMEOUT = 0.4  # s for the seal to form
DESCEND_TIMEOUT = 1.2  # s from the end of the approach to a steady contact
TEST_LIFT_HEIGHT = 0.03  # m
TEST_LIFT_TIME = 0.3  # s
MEASURE_TIME = 0.2  # s (first MEASURE_SETTLE discarded)
MEASURE_SETTLE = 0.06
SAFETY_FACTOR = 1.5  # on the vacuum holding force / moment
MIN_CARRY_ACCEL = 1.5  # m/s^2; if the cup cannot do even this, the item is put back
REGRIP_MIN_OFFSET = 0.025  # m, centre-of-mass offset worth a re-grip
MAX_REGRIPS = 1
MIN_BOUNDARY_TOLERANCE = 0.02  # m; the 3-sigma boundary may always grow this much (force-guarded descent copes)
CARRY_CLEARANCE = 0.08  # m between the hanging item's bottom and the rails / bin rim
RELEASE_TIME = 0.15  # s
RAIL_TOP_Z = BELT_TOP_HEIGHT + RAIL_HEIGHT
DROP_SPREAD = [(0.0, 0.0), (-0.2, 0.08), (0.2, -0.08), (-0.2, -0.08), (0.2, 0.08), (0.0, 0.1), (0.0, -0.1)]

LOG_DIR = config.DATA_DIR / "controller"
N_SIGMA = config.load_tracker_module().N_SIGMA


class Phase(Enum):
    IDLE = "idle"
    APPROACH = "approach"
    DESCEND = "descend"
    GRIP = "grip"
    TEST_LIFT = "test_lift"
    MEASURE = "measure"
    PUT_BACK = "put_back"
    TRANSFER = "transfer"
    RELEASE = "release"
    RETREAT = "retreat"
    ABORT = "abort"


# ---------------------------------------------------------------------------
# Intercept planning + priority tree
# ---------------------------------------------------------------------------
@dataclass
class Intercept:
    t: float  # when the robot is above the object
    point: np.ndarray  # world, approach end point (above the object)
    velocity: np.ndarray  # world, object velocity there
    duration: float  # approach move time


def boundary_tolerance(track) -> float:
    """How far the object may be from its predicted spot and the cup still lands on it (m)."""
    return max(MIN_BOUNDARY_TOLERANCE, 0.5 * min(track.size) - CUP_RADIUS)


def plan_intercept(track, base, now: float, p0, belt_speed: float, z_top: float | None = None,
                   offset=(0.0, 0.0)) -> Intercept | None:
    base = np.asarray(base, dtype=float)
    z_top = track.top_z if z_top is None else z_top

    def pick_point(t):
        xy = track.predict(t, belt_speed)[0] + offset
        return np.array([xy[0], xy[1], z_top])

    def reachable(p):
        """Inside the work window (out of every camera view) and kinematically reachable."""
        d = p - base
        if abs(d[0]) > WORK_WINDOW_X or math.hypot(d[0], d[1]) > robot_mod.REACH_RADIUS:
            return False
        return robot_mod.inverse_kinematics(d) is not None

    def ok(t):
        p = pick_point(t)
        a = p + [0.0, 0.0, APPROACH_CLEARANCE]
        if not (reachable(a) and reachable(p) and reachable(pick_point(t + PICK_REACH_TIME))):
            return False
        return t - now >= segment_duration(p0, a, V_MAX, A_MAX) + 0.03

    t = earliest_true(ok, now, now + PLAN_HORIZON, step=0.05)
    if t is None:
        return None
    p = pick_point(t) + [0.0, 0.0, APPROACH_CLEARANCE]
    v = np.append(track.velocity(belt_speed), 0.0)
    return Intercept(t, p, v, t - now)


@dataclass
class Leaf:
    track: object
    plan: Intercept | None
    distance: float  # m, from the robot's current TCP to the intercept point (top-down)
    note: str = ""


@dataclass
class ClassNode:
    object_id: int
    rank: int
    value: float
    leaves: list[Leaf] = field(default_factory=list)


class PriorityTree:
    """robot -> classes (market value order) -> tracks (nearest first, from the current TCP)."""

    def __init__(self, robot_index: int, nodes: list[ClassNode]):
        self.robot = robot_index
        self.nodes = nodes

    @classmethod
    def build(cls, robot_index, classes, hierarchy, tracker, base, now, tcp, belt_speed) -> PriorityTree:
        nodes = []
        for oid in sorted(classes, key=lambda c: -hierarchy.classes[c].market_value):
            node = ClassNode(oid, hierarchy.rank(oid), hierarchy.classes[oid].market_value)
            for tr in tracker.candidates({oid}, now):
                if tracker.is_covered(tr):
                    node.leaves.append(Leaf(tr, None, math.inf, "covered"))
                    continue
                plan = plan_intercept(tr, base, now, tcp, belt_speed)
                if plan is None:
                    xy = tr.predict(now, belt_speed)[0]
                    node.leaves.append(Leaf(tr, None, float(np.linalg.norm(xy - tcp[:2])), "no intercept"))
                    continue
                dist = float(np.linalg.norm(plan.point[:2] - tcp[:2]))
                spread = N_SIGMA * tr.position_sigma(plan.t, belt_speed)
                if spread > boundary_tolerance(tr):
                    node.leaves.append(Leaf(tr, None, dist, f"boundary too wide ({1000 * spread:.0f} mm)"))
                else:
                    node.leaves.append(Leaf(tr, plan, dist))
            node.leaves.sort(key=lambda lf: (lf.plan is None, lf.distance))
            nodes.append(node)
        return cls(robot_index, nodes)

    def select(self) -> Leaf | None:
        for node in self.nodes:
            for leaf in node.leaves:
                if leaf.plan is not None:
                    return leaf
        return None

    def render(self, now: float) -> str:
        lines = [f"robot {self.robot + 1}"]
        for n in self.nodes:
            lines.append(f"  class #{n.object_id} (rank {n.rank}, {n.value:.2f})")
            for lf in n.leaves or []:
                if lf.plan:
                    lines.append(f"    track {lf.track.track_id:<4} {lf.distance:.2f} m  intercept +{lf.plan.t - now:.2f} s")
                else:
                    lines.append(f"    track {lf.track.track_id:<4} {lf.note}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pick log
# ---------------------------------------------------------------------------
class PickLog:
    def __init__(self, log_dir=LOG_DIR):
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "picks.jsonl"
        if path.exists():
            prev = log_dir / "picks.previous.jsonl"
            try:
                prev.unlink(missing_ok=True)
                path.rename(prev)
            except PermissionError:  # another simulation still has it open: use this run's own file
                path = log_dir / f"picks.pid{os.getpid()}.jsonl"
                print(f"[PickLog] WARNING: picks.jsonl is open in another process "
                      f"(is another simulation still running?). Logging to {path.name} instead.")
        self._f = open(path, "w", encoding="utf-8")
        self.path = path

    def write(self, record: dict) -> None:
        self._f.write(json.dumps(record) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


@dataclass
class PickStats:
    attempts: int = 0
    delivered: int = 0
    value: float = 0.0
    regrips: int = 0
    failures: Counter = field(default_factory=Counter)
    cycle_times: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-robot task sequencer
# ---------------------------------------------------------------------------
class RobotPicker:
    def __init__(self, index, robot, fleet, tracker, hierarchy, assignment, bins, raycast, log: PickLog,
                 verbose: bool = True, truth=None):
        self.i = index
        self.robot = robot
        self.base = np.asarray(robot.base_position, dtype=float)
        self.fleet = fleet
        self.ctrl = fleet.controllers[index]
        self.grip = fleet.grippers[index]
        self.tracker = tracker
        self.h = hierarchy
        self.classes = list(assignment.classes)
        self.bin_side = dict(assignment.bins)
        self.bins = {b.side: b for b in bins}
        self.raycast = raycast  # (origin, direction, distance) -> rigid body path or None
        self.log = log
        self.verbose = verbose
        self.truth = truth  # instance name -> true object position (evaluation / logging only)
        self.ready = self.base + robot_mod.HOME_TCP_LOCAL
        self.stats = PickStats()
        self.phase = Phase.IDLE
        self.phase_t = 0.0
        self.track = None
        self.tree: PriorityTree | None = None
        self._next_plan = 0.0
        self._drop_k = 0
        self.belt_speed = 0.0
        self._reset_pick()

    # ---------------------------------------------------------------- helpers
    @property
    def cmd(self) -> CartesianCommand:
        return self.fleet.commands[self.i]

    def _set(self, phase: Phase, t: float, **cmd) -> None:
        self.phase, self.phase_t = phase, t
        angle = self.cmd.tool_angle
        self.fleet.commands[self.i] = CartesianCommand(tool_angle=cmd.pop("tool_angle", angle), **cmd)

    def _reset_pick(self) -> None:
        self.p_start_t = 0.0
        self.regrips = 0
        self.mass = None
        self.com = np.zeros(2)
        self.carry_accel = A_MAX
        self.pressure_plan = VACUUM_MAX_PRESSURE
        self.offset = np.zeros(2)  # pick point shift (re-grip over the centre of mass)
        self.z_top = None
        self.samples = []
        self.contact_since = None
        self.put_back_reason = ""
        self.f_peak = 0.0
        self.record = {}

    def _say(self, msg: str, t: float) -> None:
        if self.verbose:
            print(f"[robot {self.i + 1}] t={t:7.2f}s  {msg}")

    def _move(self, t, p1, v1=(0, 0, 0), a_max=A_MAX, mode=ControlMode.MOTION, phase=Phase.RETREAT, **kw):
        q = Quintic(t, segment_duration(self.ctrl.p_cmd, p1, V_MAX, a_max), self.ctrl.p_cmd.copy(), np.asarray(p1),
                    self.ctrl.v_cmd.copy(), np.asarray(v1, dtype=float))
        self._set(phase, t, mode=mode, reference=q, **kw)
        return q

    def _target_ref(self, belt_speed):
        """Moving reference on the object's (predicted) pick point."""
        tr, off = self.track, self.offset

        def ref(t):
            xy = tr.predict(t, belt_speed)[0] + off
            v = tr.velocity(belt_speed)
            return np.array([xy[0], xy[1], self.ctrl.p_cmd[2]]), np.array([v[0], v[1], 0.0]), np.zeros(3)

        return ref

    def _in_window(self, t: float, belt_speed: float) -> bool:
        xy = self.track.predict(t, belt_speed)[0] + self.offset
        d = xy - self.base[:2]
        return abs(d[0]) <= WORK_WINDOW_X + 0.05 and math.hypot(d[0], d[1]) <= robot_mod.REACH_RADIUS + 0.05

    def _finish(self, t: float, result: str, status: str) -> None:
        tr = self.track
        if tr is not None:
            tr.status = status
            tr.claimed_by = None
        c = self.h.classes[tr.object_id] if tr else None
        self.record.update(result=result, t_end=round(t, 3), duration=round(t - self.p_start_t, 3), regrips=self.regrips)
        if result != "delivered" and tr is not None:  # where things were when it went wrong
            self.record.update(
                cup_cmd=[round(float(v), 4) for v in self.ctrl.p_cmd],
                cup_measured=[round(float(v), 4) for v in self.fleet.tcp[self.i]],
                predicted=[round(float(v), 4) for v in tr.predict(t, self.belt_speed)[0] + self.offset],
                top_z=round(tr.top_z, 4), peak_contact_n=round(self.f_peak, 1))
            if self.truth is not None:
                self.record["probe"] = self.truth(tr.truth, self.fleet.tcp[self.i][:2], tr.predict(t, self.belt_speed)[0])
        self.log.write(self.record)
        if result == "delivered":
            self.stats.delivered += 1
            self.stats.value += c.market_value
            self.stats.cycle_times.append(t - self.p_start_t)
        else:
            self.stats.failures[result] += 1
        self._say(f"{result}: track {tr.track_id if tr else '-'} #{tr.object_id if tr else '-'}"
                  + (f" (+{c.market_value:.2f} {self.h.currency})" if result == "delivered" else ""), t)
        self.track = None
        self._reset_pick()

    def _abort(self, t: float, reason: str, belt_speed: float) -> None:
        if self.grip.on:
            self.grip.open()
        self._finish(t, reason, "failed")
        up = self.ctrl.p_cmd + [0.0, 0.0, 0.08]
        self._move(t, up, phase=Phase.ABORT)

    # ---------------------------------------------------------------- main step
    def step(self, t: float, dt: float, belt_speed: float) -> None:
        ph = self.phase
        tcp = self.ctrl.p_cmd
        wrench = self.fleet.sensor.wrench(self.i)
        since = t - self.phase_t
        self.belt_speed = belt_speed

        if self.grip.dropped and ph in (Phase.TEST_LIFT, Phase.MEASURE, Phase.TRANSFER, Phase.PUT_BACK):
            self.grip.dropped = None
            self._finish(t, "dropped (seal lost)", "failed")
            self._move(t, self.ready, phase=Phase.RETREAT)
            return

        if ph in (Phase.IDLE, Phase.RETREAT):
            if t >= self._next_plan:
                self._next_plan = t + PLAN_PERIOD
                self.tree = PriorityTree.build(self.i, self.classes, self.h, self.tracker, self.base, t, tcp.copy(),
                                               belt_speed)
                leaf = self.tree.select()
                if leaf is not None:
                    self._start_pick(t, leaf, belt_speed)
                    return
            if ph == Phase.RETREAT and t >= self.cmd.reference.t_end:
                self._set(Phase.IDLE, t, mode=ControlMode.HOLD)
            if ph == Phase.IDLE and np.linalg.norm(tcp - self.ready) > 0.01:
                self._move(t, self.ready)

        elif ph == Phase.APPROACH:
            if self.track.status != "claimed":  # tracker lost it
                self._abort(t, "track lost", belt_speed)
            elif t >= self.cmd.reference.t_end:
                self.fleet.sensor.tare(self.i)
                self._set(Phase.DESCEND, t, mode=ControlMode.HYBRID, reference=self._target_ref(belt_speed),
                          force_ref=FORCE_REF, approach_speed=APPROACH_SPEED)

        elif ph == Phase.DESCEND:
            self.f_peak = max(self.f_peak, wrench.contact)
            if since > DESCEND_TIMEOUT or self.ctrl.saturated or not self._in_window(t, belt_speed):
                self._abort(t, "descend timeout" if since > DESCEND_TIMEOUT else "target left the work window", belt_speed)
                return
            if self.ctrl.in_contact:
                self.contact_since = self.contact_since or t
                if t - self.contact_since >= CONTACT_SETTLE:
                    hit = self.raycast(self.fleet.tcp[self.i] + [0.0, 0.0, 0.03], (0.0, 0.0, -1.0), 0.08)
                    if hit is None or not hit.startswith("/World/Objects"):
                        self._abort(t, "no object under the cup", belt_speed)
                        return
                    self.grip.close(VACUUM_MAX_PRESSURE)  # centre of mass unknown yet: full vacuum
                    self.record["grip_z"] = round(float(tcp[2]), 4)
                    self.phase, self.phase_t = Phase.GRIP, t
            else:
                self.contact_since = None
                z_expected = self.z_top if self.z_top is not None else self.track.top_z
                if tcp[2] < z_expected - MISS_DEPTH:
                    self._abort(t, "missed (no contact)", belt_speed)

        elif ph == Phase.GRIP:
            held = self.grip.held
            if held and self.grip.pressure >= 0.85 * self.grip.pressure_cmd:
                if not held.startswith("/World/Objects"):
                    self._abort(t, f"gripped a non-object ({held})", belt_speed)
                    return
                self.record["held"] = held
                v = self.ctrl.v_cmd.copy()
                p1 = tcp + 0.5 * v * TEST_LIFT_TIME + [0.0, 0.0, TEST_LIFT_HEIGHT]
                q = Quintic(t, TEST_LIFT_TIME, tcp.copy(), p1, v, np.zeros(3))
                self._set(Phase.TEST_LIFT, t, mode=ControlMode.MOTION, reference=q)
            elif since > GRIP_TIMEOUT:
                self._abort(t, "no seal", belt_speed)

        elif ph == Phase.TEST_LIFT:
            if t >= self.cmd.reference.t_end:
                self.samples = []
                self._set(Phase.MEASURE, t, mode=ControlMode.HOLD)

        elif ph == Phase.MEASURE:
            if since >= MEASURE_SETTLE:
                self.samples.append((wrench.payload_weight, wrench.com_offset()))
            if since >= MEASURE_TIME and self.samples:
                self._decide(t, belt_speed)

        elif ph == Phase.PUT_BACK:
            # lowering the held item onto the belt (force guarded), then let go
            if self.ctrl.in_contact and wrench.contact > 0.6 * FORCE_REF:
                self.grip.open()
                if self.put_back_reason == "regrip":
                    self.regrips += 1
                    self.stats.regrips += 1
                    # the surface over the centre of mass can be lower than the top: allow down to the belt
                    self.z_top = BELT_TOP_HEIGHT + MISS_DEPTH
                    self._reapproach(t, belt_speed)
                else:
                    self._finish(t, self.put_back_reason, "failed")
                    self._move(t, tcp + [0.0, 0.0, 0.08], phase=Phase.ABORT)
            elif since > 2.0:
                self.grip.open()
                self._finish(t, "put-back timeout", "failed")
                self._move(t, self.ready)

        elif ph == Phase.TRANSFER:
            if t >= self.cmd.reference.t_end:
                self.grip.open()
                self._set(Phase.RELEASE, t, mode=ControlMode.HOLD)

        elif ph == Phase.RELEASE:
            if since >= RELEASE_TIME:
                self._finish(t, "delivered", "picked")
                self._move(t, self.ready)

        elif ph == Phase.ABORT:
            if t >= self.cmd.reference.t_end:
                self._move(t, self.ready)

    # ---------------------------------------------------------------- phases
    def _start_pick(self, t: float, leaf: Leaf, belt_speed: float) -> None:
        tr, plan = leaf.track, leaf.plan
        tr.status, tr.claimed_by = "claimed", self.i
        self.track = tr
        self._reset_pick()
        self.p_start_t = t
        self.stats.attempts += 1
        c = self.h.classes[tr.object_id]
        self.record = {"robot": self.i + 1, "track": tr.track_id, "object_id": tr.object_id, "name": c.name,
                       "market_value": round(c.market_value, 2), "t_start": round(t, 3),
                       "intercept_in": round(plan.t - t, 3), "truth": tr.truth}
        self._say(f"target track {tr.track_id} #{tr.object_id} {c.name} ({c.market_value:.2f}), "
                  f"{leaf.distance:.2f} m away, intercept in {plan.t - t:.2f} s", t)
        q = Quintic(t, plan.duration, self.ctrl.p_cmd.copy(), plan.point, self.ctrl.v_cmd.copy(), plan.velocity)
        self._set(Phase.APPROACH, t, mode=ControlMode.MOTION, reference=q, tool_angle=0.0)

    def _reapproach(self, t: float, belt_speed: float) -> None:
        """After putting the item back: new pick point over the measured centre of mass."""
        tcp = self.ctrl.p_cmd.copy()
        # The released item is at the cup now and moves on with the belt from here.
        self.track.x[0], self.track.x[1] = tcp[0] - self.offset[0], tcp[1] - self.offset[1]
        self.track.t = t
        self.offset = self.offset + self.com
        plan = plan_intercept(self.track, self.base, t, tcp + [0, 0, 0.03], belt_speed,
                              z_top=self.track.top_z, offset=self.offset)
        if plan is None:
            self._finish(t, "re-grip out of reach", "failed")
            self._move(t, self.ready)
            return
        self._say(f"re-grip over the centre of mass ({1000 * np.linalg.norm(self.com):.0f} mm off)", t)
        q1 = Quintic(t, 0.15, tcp, tcp + [0, 0, 0.03])
        q2 = Quintic(t + 0.15, max(plan.duration - 0.15, 0.2), tcp + [0, 0, 0.03], plan.point, np.zeros(3), plan.velocity)
        self._set(Phase.APPROACH, t, mode=ControlMode.MOTION, reference=Path([q1, q2]))

    def _decide(self, t: float, belt_speed: float) -> None:
        w = float(np.median([s[0] for s in self.samples]))
        com = np.median(np.array([s[1] for s in self.samples]), axis=0)
        self.mass, self.com = w / G, com
        d = float(np.linalg.norm(com))
        need = minimum_vacuum_pressure(self.mass, d, A_MAX, CUP_RADIUS, SAFETY_FACTOR)
        self.record.update(mass_kg=round(self.mass, 3), com_offset_mm=round(1000 * d, 1),
                           pressure_needed_kpa=round(need / 1000, 1))
        if need <= VACUUM_MAX_PRESSURE:
            self.grip.set_pressure(need)
            self.carry_accel = A_MAX
            self._say(f"held {self.mass:.2f} kg, COM {1000 * d:.0f} mm off -> vacuum {self.grip.pressure_cmd / 1000:.0f} kPa", t)
            self._transfer(t)
            return
        if d >= REGRIP_MIN_OFFSET and self.regrips < MAX_REGRIPS:
            self._put_back(t, "regrip", belt_speed)
            return
        a = max_accel_for_pressure(VACUUM_MAX_PRESSURE, self.mass, d, CUP_RADIUS, SAFETY_FACTOR)
        if a >= MIN_CARRY_ACCEL:
            self.carry_accel = min(a, A_MAX)
            self.grip.set_pressure(VACUUM_MAX_PRESSURE)
            self._say(f"held {self.mass:.2f} kg, COM {1000 * d:.0f} mm off -> full vacuum, "
                      f"carry at {self.carry_accel:.1f} m/s^2", t)
            self._transfer(t)
        else:
            self._put_back(t, "too heavy for the cup", belt_speed)

    def _put_back(self, t: float, reason: str, belt_speed: float) -> None:
        """Lower the item back onto the belt (force guarded), moving with the belt so nothing drags."""
        self.put_back_reason = reason
        self._say(f"putting it back ({reason})", t)
        p0 = self.ctrl.p_cmd.copy()
        v = np.array([belt_speed, 0.0, 0.0])
        accel = Quintic(t, 0.3, p0, p0 + v * 0.15, np.zeros(3), v)  # match the belt speed first

        def ref(tt):
            if tt <= accel.t_end:
                return accel(tt)
            return p0 + v * 0.15 + v * (tt - accel.t_end), v, np.zeros(3)

        self._set(Phase.PUT_BACK, t, mode=ControlMode.HYBRID, reference=ref, force_ref=FORCE_REF,
                  approach_speed=0.06, payload_mass=self.mass or 0.0)

    def _transfer(self, t: float) -> None:
        tr = self.track
        b = self.bins[self.bin_side[tr.object_id]]
        hang = max(tr.height, 0.05)
        dx, dy = DROP_SPREAD[self._drop_k % len(DROP_SPREAD)]
        self._drop_k += 1
        drop = np.array(b.drop_point(hang=hang)) + [dx * (b.inner_size[0] / 2 - 0.15), dy, 0.0]
        carry_z = max(self.ctrl.p_cmd[2], max(RAIL_TOP_Z, b.rim_z) + CARRY_CLEARANCE + hang, drop[2])
        carry_z = min(carry_z, robot_mod.TCP_Z_MAX + 0.05)
        p0 = self.ctrl.p_cmd.copy()
        up = np.array([p0[0], p0[1], carry_z])
        over = np.array([drop[0], drop[1], carry_z])
        if robot_mod.inverse_kinematics(over - self.base) is None:
            over[2] = drop[2]  # bin side is lower: cross at the drop height
        a = self.carry_accel
        s1 = Quintic(t, segment_duration(p0, up, V_MAX, a), p0, up)
        s2 = Quintic(s1.t_end, segment_duration(up, over, V_MAX, a), up, over)
        s3 = Quintic(s2.t_end, segment_duration(over, drop, V_MAX, a), over, drop)
        # Turn the item so its long axis lies along the bin (bins are long in x).
        yaw = ((tr.yaw_deg + 90.0) % 180.0) - 90.0
        self.record.update(bin=b.index, carry_accel=round(a, 2), pressure_kpa=round(self.grip.pressure_cmd / 1000, 1))
        self._set(Phase.TRANSFER, t, mode=ControlMode.IMPEDANCE, reference=Path([s1, s2, s3]),
                  payload_mass=self.mass or 0.0, tool_angle=math.radians(yaw))


def summary(pickers, hierarchy, tracker, elapsed: float) -> str:
    lines = [f"Controller summary ({elapsed:.0f} s simulated)"]
    total_v = 0.0
    for p in pickers:
        s = p.stats
        total_v += s.value
        ct = f"{np.mean(s.cycle_times):.2f} s" if s.cycle_times else "-"
        fails = ", ".join(f"{k} x{v}" for k, v in s.failures.most_common()) or "none"
        names = ", ".join(f"#{c} {hierarchy.classes[c].name}" for c in p.classes)
        lines.append(f"  robot {p.i + 1} [{names}]: {s.delivered}/{s.attempts} delivered, "
                     f"{s.value:.2f} {hierarchy.currency}, re-grips {s.regrips}, cycle {ct}; failures: {fails}")
    missed = Counter(t.object_id for t in tracker.finished if t.status == "missed")
    assigned = {c for p in pickers for c in p.classes}
    m = sum(v for k, v in missed.items() if k in assigned)
    lines.append(f"  value recovered: {total_v:.2f} {hierarchy.currency}; assigned items that passed un-picked: {m}")
    acc = 1 - tracker.association_errors / max(1, tracker.associations)
    lines.append(f"  tracker: {tracker.associations} associations, {100 * acc:.2f} % correct")
    return "\n".join(lines)



