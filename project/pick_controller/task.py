"""Pick task: state machine + belt compensation, on top of the RobotCell (torque control underneath).

    IDLE -> TRACK -> DESCEND -> GRASP -> LIFT -> PLACE -> HOME -> IDLE
    every state has a done-condition and a timeout (timeout -> abort with a reason, go HOME)

Belt compensation (intercept planning)
  * the target's pick point at time t is  p(t) = pose + v_belt (t - timestamp)  - the timestamp is when
    the pose was measured, so perception latency is accounted for exactly
  * grasp time t_g is solved by fixed-point iteration: TRACK must end at the hover point above p(t_h)
    with the belt velocity (t_h = t_g - T_descend), DESCEND moves with the belt to p(t_g) - press
  * reachability: every point from hover to the end of the lift's belt-following part must be inside the
    workspace (joint limits, singularity margins) and the joint speeds must stay under the motor limit,
    otherwise the target is rejected with the reason
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from messages import TargetMsg, TargetSource
from trajectory import Quintic, plan_segment


@dataclass
class PickResult:
    target: str
    cls: str
    success: bool
    reason: str
    t_start: float
    t_end: float
    grasp_error_mm: float = math.nan
    states: list = field(default_factory=list)  # (state, t_enter)

    @property
    def cycle_time(self) -> float:
        return self.t_end - self.t_start


class _Delayed:
    """Hold p_start until the segment starts (the robot waits for the object to come into reach)."""

    def __init__(self, seg: Quintic, t_now: float, p_start):
        self.seg = seg
        self.t0 = t_now
        self.p_start = np.asarray(p_start, dtype=float)
        self.t_end = seg.t_end
        self.T = seg.t_end - t_now

    def __call__(self, t):
        if t < self.seg.t0:
            return self.p_start.copy(), np.zeros(3), np.zeros(3)
        return self.seg(t)


@dataclass
class Intercept:
    t_hover: float
    t_grasp: float
    p_hover: np.ndarray
    p_grasp: np.ndarray
    track: Quintic
    descend: Quintic


class PickTask:
    STATES = ("IDLE", "TRACK", "DESCEND", "GRASP", "LIFT", "PLACE", "HOME")

    def __init__(self, cell, gripper, source: TargetSource, cfg: dict):
        self.cell = cell
        self.gripper = gripper
        self.source = source
        self.cfg = cfg
        t = cfg["task"]
        self.tc = t
        self.v_max = cfg["limits"]["cart_v_max"]
        self.a_max = cfg["limits"]["cart_a_max"]
        self.qd_max = cfg["limits"]["qd_max"]
        x0 = cfg["sim"]["robot_x"]
        self.place = np.array([x0 + t["place"][0], t["place"][1], t["place"][2]])
        from conveyor import BELT_TOP_HEIGHT, RAIL_HEIGHT

        self.rail_top = BELT_TOP_HEIGHT + RAIL_HEIGHT
        self.home = cell.tcp().copy()
        self.state = "IDLE"
        self.t_state = 0.0
        self.target: TargetMsg | None = None
        self.plan: Intercept | None = None
        self.result: PickResult | None = None
        self.results: list[PickResult] = []
        self.rejections: list[tuple[str, str]] = []  # (target id, reason)
        self.seg_end = 0.0
        self.in_tol_since = None
        self.held = None
        self.enabled = True
        self.on_result = []  # callbacks f(result)
        cell.on_step.append(self._step)

    # ------------------------------------------------------------------ helpers
    @property
    def busy(self) -> bool:
        return self.state != "IDLE"

    def _enter(self, state: str) -> None:
        self.state = state
        self.cell.state = state
        self.t_state = self.cell.t
        self.in_tol_since = None
        if self.result is not None:
            self.result.states.append((state, round(self.cell.t, 4)))

    def _finish(self, success: bool, reason: str) -> None:
        if self.result is not None:
            self.result.success = success
            self.result.reason = reason
            self.result.t_end = self.cell.t
            self.results.append(self.result)
            for fn in self.on_result:
                fn(self.result)
        self.result = None

    def _abort(self, reason: str) -> None:
        if self.gripper.holding() or self.held:
            self.gripper.open()
        self.held = None
        self.cell.set_model_payload(self.cfg["model"]["nominal_payload"])
        self._finish(False, reason)
        self._go_home()

    def _go_home(self) -> None:
        self._set_segment(self.cell.p_ref, self.home)
        self._enter("HOME")

    def _set_segment(self, p0, p1, v0=(0, 0, 0), v1=(0, 0, 0), T: float | None = None) -> Quintic:
        now = self.cell.t
        if T is None:
            seg = plan_segment(now, p0, p1, self.v_max, self.a_max, v0, v1)
        else:
            seg = Quintic(now, T, p0, p1, v0, v1)
        seg = self._respect_joint_speed(seg)
        self.cell.ref = seg
        self.seg_end = seg.t_end
        return seg

    def _respect_joint_speed(self, seg: Quintic, n: int = 40) -> Quintic:
        """Stretch a segment until every joint speed along it is under qd_max (Cartesian limits alone
        don't bound joint speed near the workspace edge)."""
        for _ in range(8):
            worst = 0.0
            for t in np.linspace(seg.t0, seg.t_end, n):
                p, v, _ = seg(t)
                q = self.cell.kin.ik(p - self.cell.base)
                if q is None:
                    return seg  # reachability is checked elsewhere
                worst = max(worst, float(np.abs(self.cell.kin.joint_rates(q, v, p - self.cell.base)).max()))
            if worst <= self.qd_max:
                return seg
            seg = Quintic(seg.t0, seg.T * min(2.0, 1.05 * worst / self.qd_max), seg.p0, seg.p1, seg.v0, seg.v1)
        return seg

    def _obj_height(self) -> float:
        return float(self.target.size[2]) if self.target is not None else 0.1

    def _set_place_path(self) -> None:
        """Straight to the release point over the bin, high enough that the hanging object clears the
        belt rail it crosses (the bin floor is below the rail, so it then drops in)."""
        h = self._obj_height()
        p0 = self.cell.p_ref.copy()
        carry_z = max(p0[2], self.place[2], self.rail_top + h + self.tc["carry_clearance"])
        release = np.array([self.place[0], self.place[1], carry_z])
        self._set_segment(p0, release)

    def _reachable(self, p_world) -> tuple[bool, str]:
        return self.cell.kin.reachable(np.asarray(p_world) - self.cell.base, math.radians(self.tc["joint_margin_deg"]),
                                       self.tc["min_singularity"], self.tc["min_singularity"])

    # ------------------------------------------------------------------ intercept planning
    FOLLOW_AFTER_GRASP = 0.25  # s of the lift during which the cup still moves with the belt

    def plan_intercept(self, msg: TargetMsg, now: float, p_start, horizon: float = 12.0
                       ) -> tuple[Intercept | None, str]:
        """Grasp time + segments for a (possibly moving) target, or (None, reason).

        1. reach windows: times when the object's hover AND grasp points are inside the workspace
        2. in the first window that is long enough: hover time = max(window start, earliest the robot
           can get there); the robot waits at its start point if the object isn't in reach yet
        3. the window must still contain grasp + settle + attach + the belt-following part of the lift
        """
        vb = np.array(msg.belt_velocity, dtype=float)
        if np.linalg.norm(vb) >= 0.9 * self.v_max:
            return None, (f"belt speed {np.linalg.norm(vb):.2f} m/s is too close to the TCP speed limit "
                          f"{self.v_max:.2f} m/s to match it and still descend")
        try:
            return self._plan_intercept(msg, now, np.asarray(p_start, dtype=float), horizon, vb)
        except ValueError as exc:  # a segment could not meet the limits
            return None, f"no feasible trajectory: {exc}"

    def _plan_intercept(self, msg: TargetMsg, now: float, p_start, horizon: float, vb):
        hover_dz = np.array([0.0, 0.0, self.tc["hover_height"]])
        press = np.array([0.0, 0.0, -self.tc["grasp_press"]])

        def obj(t):
            return np.array(msg.position_at(t), dtype=float)

        def in_reach(t):
            return self._reachable(obj(t) + hover_dz)[0] and self._reachable(obj(t) + press)[0]

        # 1. reach windows along the object's path
        moving = np.linalg.norm(vb) > 1e-9
        step = 0.01 if moving else horizon
        ts = now + np.arange(0.0, horizon + 1e-9, step)
        ok = np.array([in_reach(t) for t in ts])
        if not ok.any():
            ok_now, why = self._reachable(obj(now) + press)
            where = f"object at x={obj(now)[0] - self.cell.base[0]:+.2f} m, y={obj(now)[1]:+.2f} m from the robot"
            if moving:
                return None, f"path never enters the workspace within {horizon:.0f} s ({where}, belt {vb[0]:+.2f} m/s)"
            return None, f"unreachable ({where}): {why}"
        windows, start = [], None
        for k, flag in enumerate(ok):
            if flag and start is None:
                start = ts[k]
            if start is not None and (not flag or k == len(ok) - 1):
                windows.append((start, ts[k] if not flag else math.inf if not moving else ts[k]))
                start = None

        need = self.tc["grasp_settle"] + self.tc["grasp_wait"] + self.FOLLOW_AFTER_GRASP
        best_short = None
        for t_in, t_out in windows:
            # 2. earliest hover time in this window the robot can make
            t_h = max(t_in, now + 0.05)
            for _ in range(15):
                seg = self._respect_joint_speed(
                    plan_segment(now, p_start, obj(t_h) + hover_dz, self.v_max, self.a_max, (0, 0, 0), vb))
                t_h_new = max(t_in, seg.t_end)
                if abs(t_h_new - t_h) < 1e-4:
                    break
                t_h = t_h_new
            p_h = obj(t_h) + hover_dz
            t_move = seg.T  # duration of the actual move; the robot waits before it if t_h is later
            track = _Delayed(Quintic(t_h - t_move, t_move, p_start, p_h, (0, 0, 0), vb), now, p_start)
            # descend ends on the moving object: t_grasp = t_hover + T_descend(p_hover -> p(t_grasp))
            t_g = t_h + 0.2
            for _ in range(12):
                descend = self._respect_joint_speed(
                    plan_segment(t_h, p_h, obj(t_g) + press, self.v_max, self.a_max, vb, vb))
                if abs(descend.t_end - t_g) < 1e-4:
                    break
                t_g = descend.t_end
            t_g = descend.t_end
            # 3. the cup has to stay with the object until the lift has left the belt
            if t_g + need <= t_out:
                if t_g - now > self.tc["timeouts"]["track"] + self.tc["timeouts"]["descend"] + (t_h - t_move - now):
                    continue
                return Intercept(t_h, t_g, p_h, obj(t_g) + press, track, descend), "ok"
            best_short = (t_out - t_in, t_g + need - t_in)
        if best_short is not None:
            have, needed = best_short
            return None, (f"too fast for the workspace: the object is in reach for {have:.2f} s, the pick needs "
                          f"{needed:.2f} s at {vb[0]:+.2f} m/s")
        return None, "no feasible intercept"

    # ------------------------------------------------------------------ public commands
    def request(self, msg: TargetMsg) -> tuple[bool, str]:
        """Start a pick now (bypassing the source queue). Returns (accepted, reason)."""
        if self.busy:
            return False, f"busy ({self.state})"
        return self._start(msg)

    def _start(self, msg: TargetMsg) -> tuple[bool, str]:
        now = self.cell.t
        plan, reason = self.plan_intercept(msg, now, self.cell.p_ref)
        if plan is None:
            self.rejections.append((msg.object_id, reason))
            return False, reason
        self.target, self.plan = msg, plan
        self.result = PickResult(msg.object_id, msg.cls, False, "", now, now)
        self.cell.ref = self.plan.track
        self.seg_end = self.plan.track.t_end
        self._enter("TRACK")
        return True, "ok"

    def go_home(self) -> None:
        if self.state in ("IDLE", "HOME"):
            self._go_home()

    # ------------------------------------------------------------------ per physics step
    def _err(self) -> float:
        return float(np.linalg.norm(self.cell.tcp() - self.cell.p_ref))

    def _timed_out(self, name: str) -> bool:
        return self.cell.t - self.t_state > self.tc["timeouts"][name] + max(0.0, self.seg_end - self.t_state)

    def _step(self, cell, dt) -> None:
        if cell.estop or not cell.enabled or not self.enabled:
            return
        now = cell.t
        st = self.state
        if st == "IDLE":
            msg = self.source.poll(now)
            if msg is not None:
                ok, why = self._start(msg)
                if not ok:
                    print(f"[task] rejected {msg.object_id or msg.cls}: {why}")
                    if hasattr(self.source, "release"):  # pipeline: offer it again later
                        self.source.release(msg, now)
            return

        if st == "TRACK":
            if now >= self.seg_end and self._err() < 0.005:
                p = self.plan
                self.cell.ref = p.descend
                self.seg_end = p.descend.t_end
                self._enter("DESCEND")
            elif self._timed_out("track"):
                self._abort("timeout in TRACK")

        elif st == "DESCEND":
            if now >= self.seg_end:
                if self._err() < self.tc["grasp_tolerance"]:
                    self.in_tol_since = self.in_tol_since if self.in_tol_since is not None else now
                    if now - self.in_tol_since >= self.tc["grasp_settle"]:
                        if self.result is not None:
                            self.result.grasp_error_mm = 1000 * self._err()
                        self.gripper.close()
                        self._enter("GRASP")
                else:
                    self.in_tol_since = None
            if st == "DESCEND" and self.state == "DESCEND" and self._timed_out("descend"):
                self._abort(f"timeout in DESCEND (error {1000 * self._err():.1f} mm)")

        elif st == "GRASP":
            held = self.gripper.holding()
            if held:
                self.held = held
                mass = self.target.meta.get("mass") if self.target else None
                if mass is not None:  # tell the model about the payload it now carries
                    self.cell.set_model_payload(self.cfg["model"]["nominal_payload"] + float(mass))
                vb = np.array(self.target.belt_velocity)
                p0 = self.cell.p_ref.copy()
                # lift until the hanging object's bottom clears the belt rail (it crosses it on the way to the tray)
                dz = max(self.tc["lift_height"], self.rail_top + self._obj_height() + self.tc["carry_clearance"] - p0[2])
                T = max(0.25, plan_segment(now, p0, p0 + [0, 0, dz], self.v_max, self.a_max).T)
                p1 = p0 + vb * T * 0.5 + [0, 0, dz]  # decelerate from belt speed while lifting
                self._set_segment(p0, p1, v0=vb, T=T)
                self._enter("LIFT")
            elif now - self.t_state > self.tc["grasp_wait"] + self.tc["timeouts"]["grasp"]:
                self._abort("gripper did not attach (no object under the cup)")

        elif st == "LIFT":
            if not self.gripper.holding():
                self._abort("object dropped during LIFT")
            elif now >= self.seg_end and self._err() < 0.01:
                self._set_place_path()
                self._enter("PLACE")
            elif self._timed_out("lift"):
                self._abort("timeout in LIFT")

        elif st == "PLACE":
            if not self.gripper.holding() and now < self.seg_end:
                self._abort("object dropped on the way to the tray")
            elif now >= self.seg_end and self._err() < 0.01:
                self.gripper.open()
                self.held = None
                self.cell.set_model_payload(self.cfg["model"]["nominal_payload"])
                self._finish(True, "placed")
                self._go_home()
            elif self._timed_out("place"):
                self._abort("timeout in PLACE")

        elif st == "HOME":
            if now >= self.seg_end and self._err() < 0.005:
                self.cell.hold(self.home)
                self._enter("IDLE")
            elif self._timed_out("home"):
                self.cell.hold(self.cell.p_ref)
                self._enter("IDLE")
