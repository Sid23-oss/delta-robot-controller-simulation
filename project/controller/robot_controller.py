"""Robot control system: from a task command (input) to motor targets (output).

                 +------------------------------ CartesianCommand (input side) ----+
                 | mode       HOLD | MOTION | FORCE | HYBRID | IMPEDANCE           |
                 | reference  trajectory p_ref(t), v_ref(t)        (motion part)    |
                 | force_ref  N pressing force along the tool axis (force part)     |
                 | selection  per axis: 1 = motion controlled, 0 = force controlled |
                 | M, D, K    virtual mass / damping / stiffness  (impedance part)  |
                 +--------------------------------------+---------------------------+
                                                        v
   ForceTorqueSensor --F_ext, payload, COM--> CartesianController --TCP setpoint-->
        ^ (tool joint wrench)                                       inverse kinematics
        |                                                                  v
   Delta robot (PhysX joint position + velocity drives)  <-- motor targets (output side)

Control laws (all in world coordinates, z up, run every physics step):
  * MOTION     p_cmd = p_ref(t)                       follow a trajectory (quintic segments)
  * FORCE      z_cmd' = -k_f (F_ref - F_z)            regulate the pressing force (guarded move:
                                                       descend at approach_speed until contact)
  * HYBRID     p_cmd = S p_ref + (I - S) p_force      e.g. follow the moving object in x/y while
                                                       regulating the contact force in z
  * IMPEDANCE  M e'' + D e' + K e = F_ext, p_cmd = p_ref + e
                                                       compliant motion: gives way to contacts
                                                       (bin walls, other items), springs back
The robot's joints are position-driven, so force and impedance are realised as
admittance laws on the commanded TCP (standard for industrial robots).

Also here:
  * ForceTorqueSensor - wrench at the tool joint -> external force at the cup, payload
    mass and centre-of-mass offset of a held item.
  * VacuumGripper     - pneumatic suction cup on Isaac's surface gripper: commanded vacuum
    pressure with valve lag, holding force / peel moment capacity, seal loss -> drop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

import config  # noqa: F401  (puts project/simulation on sys.path)
import robot as robot_mod
from optimisation_technique import G, cup_capacity

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
TOOL_MASS = robot_mod.TOOL_MASS
CUP_RADIUS = robot_mod.SUCTION_CUP_RADIUS

FORCE_GAIN = 2.0e-3  # m/s per N of force error (admittance gain of the force loop)
FORCE_MAX_SPEED = 0.12  # m/s, cap on the force loop's z speed
CONTACT_FORCE = 6.0  # N, contact detected above this
SENSOR_FILTER_TIME = 0.015  # s, low-pass on the wrench

IMPEDANCE_MASS = (4.0, 4.0, 4.0)  # kg (virtual)
IMPEDANCE_STIFFNESS = (1500.0, 1500.0, 2500.0)  # N/m
IMPEDANCE_DAMPING_RATIO = 1.0
IMPEDANCE_MAX_DEFLECTION = 0.10  # m

VACUUM_MAX_PRESSURE = 90e3  # Pa (-0.9 bar)
VACUUM_MIN_PRESSURE = 15e3  # Pa, the valve's lowest regulated vacuum
VACUUM_TIME_CONSTANT = 0.05  # s, pressure build-up / decay
VACUUM_SEAL_DISTANCE = 0.008  # m, cup to surface for the seal to form
VACUUM_FRICTION = 0.6  # shear capacity = friction x holding force


class ControlMode(Enum):
    HOLD = "hold"
    MOTION = "motion"
    FORCE = "force"
    HYBRID = "hybrid"
    IMPEDANCE = "impedance"


# ---------------------------------------------------------------------------
# Trajectories (motion references)
# ---------------------------------------------------------------------------
@dataclass
class Quintic:
    """Point-to-point segment with given start / end velocity and zero end accelerations."""

    t0: float
    T: float
    p0: np.ndarray
    p1: np.ndarray
    v0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v1: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        T = max(self.T, 1e-3)
        p0, p1, v0, v1 = (np.asarray(a, dtype=float) for a in (self.p0, self.p1, self.v0, self.v1))
        # p(s) = c0 + c1 s + c3 s^3 + c4 s^4 + c5 s^5 (zero start/end acceleration)
        d = p1 - p0 - v0 * T
        dv = (v1 - v0) * T
        self._c = (p0, v0 * T, 10 * d - 4 * dv, -15 * d + 7 * dv, 6 * d - 3 * dv)
        self.T = T

    @property
    def t_end(self) -> float:
        return self.t0 + self.T

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = min(max((t - self.t0) / self.T, 0.0), 1.0)
        c0, c1, c3, c4, c5 = self._c
        p = c0 + c1 * s + c3 * s**3 + c4 * s**4 + c5 * s**5
        v = (c1 + 3 * c3 * s**2 + 4 * c4 * s**3 + 5 * c5 * s**4) / self.T
        a = (6 * c3 * s + 12 * c4 * s**2 + 20 * c5 * s**3) / self.T**2
        if t > self.t_end:  # coast at the end velocity
            p = p + v * (t - self.t_end)
            a = np.zeros(3)
        return p, v, a


class Path:
    """Chain of quintic segments."""

    def __init__(self, segments: list[Quintic]):
        self.segments = segments

    @property
    def t_end(self) -> float:
        return self.segments[-1].t_end

    def __call__(self, t: float):
        for seg in self.segments:
            if t <= seg.t_end:
                return seg(t)
        return self.segments[-1](t)


def segment_duration(p0, p1, v_max: float, a_max: float, t_min: float = 0.12) -> float:
    """Time-optimal quintic (minimum-jerk) duration for the distance within speed / acceleration limits."""
    from optimisation_technique import min_jerk_duration

    return min_jerk_duration(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))), v_max, a_max, t_min)


# ---------------------------------------------------------------------------
# Command (input side)
# ---------------------------------------------------------------------------
@dataclass
class CartesianCommand:
    mode: ControlMode = ControlMode.HOLD
    reference: object = None  # callable t -> (p, v, a) in world coordinates (Quintic / Path / lambda)
    force_ref: float = 0.0  # N pressing force along -z (FORCE / HYBRID)
    approach_speed: float = 0.05  # m/s down the force axis until contact (guarded move)
    selection: tuple[int, int, int] = (1, 1, 0)  # HYBRID: 1 = motion axis, 0 = force axis
    stiffness: tuple[float, float, float] = IMPEDANCE_STIFFNESS
    mass: tuple[float, float, float] = IMPEDANCE_MASS
    payload_mass: float = 0.0  # kg held by the cup: its weight / inertia is not an external contact
    tool_angle: float = 0.0  # rad, suction tool rotation


# ---------------------------------------------------------------------------
# Sensors
# ---------------------------------------------------------------------------
_TOOL_JOINT_FRAME = robot_mod._frame_with_axis(np.array([0.0, 0.0, -1.0]), "x")  # tool_rotate joint at angle 0


@dataclass
class Wrench:
    force: np.ndarray  # N, external force on the cup (world); +z = pushing the cup up (contact)
    moment: np.ndarray  # N*m, external moment about the tool joint (world)

    @property
    def contact(self) -> float:
        """Pressing force along the tool axis (N, >0 when the cup is pushed up)."""
        return float(self.force[2])

    @property
    def payload_weight(self) -> float:
        """Weight hanging from the cup (N, >0 when holding something)."""
        return float(-self.force[2])

    @property
    def moment_at_cup(self) -> np.ndarray:
        """External moment about the cup face (what peels the cup off), N*m.

        The sensor sits TOOL_LENGTH above the cup: M_joint = M_cup + (0, 0, -L) x F.
        """
        L = robot_mod.TOOL_LENGTH
        f = self.force
        return self.moment - np.array([L * f[1], -L * f[0], 0.0])

    def com_offset(self) -> np.ndarray:
        """Horizontal offset (x, y) of the held item's centre of mass from the tool axis (m)."""
        w = self.payload_weight
        if w < 1.0:
            return np.zeros(2)
        # gravity moment of the payload about the cup: M = r x (0, 0, -w) = (-w r_y, w r_x, 0)
        m = self.moment_at_cup
        return np.array([m[1] / w, -m[0] / w])


class ForceTorqueSensor:
    """External wrench at the cup from the tool joint's measured wrench (all robots at once)."""

    def __init__(self, articulation, tool_link_index: int, count: int):
        self.art = articulation
        self.link = tool_link_index
        self.count = count
        self.force = np.zeros((count, 3))
        self.moment = np.zeros((count, 3))
        self.bias = np.zeros((count, 3))

    def update(self, dt: float, tool_angles: np.ndarray, tcp_accel: np.ndarray) -> None:
        f, m = self.art.get_link_incoming_joint_force(link_indices=[self.link])
        f, m = f.numpy()[:, 0, :], m.numpy()[:, 0, :]
        alpha = min(1.0, dt / SENSOR_FILTER_TIME)
        for i in range(self.count):
            frame = _TOOL_JOINT_FRAME @ robot_mod._rot_x(float(tool_angles[i]))
            support_f, support_m = frame @ f[i], frame @ m[i]  # what the platform does to the tool
            # tool: m a = support + contact + m g  ->  contact = m (a + g z) - support
            ext_f = TOOL_MASS * (tcp_accel[i] + [0.0, 0.0, G]) - support_f - self.bias[i]
            self.force[i] += alpha * (ext_f - self.force[i])
            self.moment[i] += alpha * (-support_m - self.moment[i])

    def tare(self, i: int) -> None:
        """Zero the external force of robot i (call while nothing touches the cup)."""
        self.bias[i] += self.force[i]
        self.force[i] = 0.0

    def wrench(self, i: int) -> Wrench:
        return Wrench(self.force[i].copy(), self.moment[i].copy())


# ---------------------------------------------------------------------------
# Pneumatic suction cup
# ---------------------------------------------------------------------------
def build_vacuum_grippers(robots, max_grip_distance: float = VACUUM_SEAL_DISTANCE) -> list[str]:
    """Author one surface gripper (single attachment point at the cup centre) per robot. Before play()."""
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.robot.surface_gripper", True
    )
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.robot.surface_gripper import create_surface_gripper
    from pxr import Gf, Sdf, UsdPhysics
    from usd.schema.isaac import robot_schema

    stage = stage_utils.get_current_stage(backend="usd")
    paths = []
    down = Gf.Quatf(0.0, 1.0, 0.0, 0.0)  # joint +z points down (out of the cup)
    for r in robots:
        g = create_surface_gripper(stage, r.tool_link_path)
        # Force limits are handled by VacuumGripper (pressure model); 0 disables the built-in check.
        g.GetAttribute(robot_schema.Attributes.COAXIAL_FORCE_LIMIT.name).Set(0.0)
        g.GetAttribute(robot_schema.Attributes.SHEAR_FORCE_LIMIT.name).Set(0.0)
        g.GetAttribute(robot_schema.Attributes.MAX_GRIP_DISTANCE.name).Set(float(max_grip_distance))
        jp = f"{r.tool_link_path}/VacuumSeal"
        j = UsdPhysics.Joint.Define(stage, jp)
        robot_schema.ApplyAttachmentPointAPI(j.GetPrim())
        j.GetPrim().GetAttribute(robot_schema.Attributes.FORWARD_AXIS.name).Set(UsdPhysics.Tokens.z)
        for axis in ("rotX", "rotY", "rotZ", "transX", "transY", "transZ"):
            lim = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
            lim.CreateLowAttr().Set(1.0)
            lim.CreateHighAttr().Set(-1.0)  # low > high = locked
        j.CreateBody0Rel().SetTargets([r.tool_link_path])
        j.CreateExcludeFromArticulationAttr(True)  # must be set before play, else it becomes part of the tree
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, -robot_mod.TOOL_LENGTH))
        j.CreateLocalRot0Attr().Set(down)
        # Unattached, the joint's other end is the world: anchor it where the cup is at build time.
        cup = np.asarray(r.base_position) + robot_mod.HOME_TCP_LOCAL
        j.CreateLocalPos1Attr().Set(Gf.Vec3f(*map(float, cup)))
        j.CreateLocalRot1Attr().Set(down)
        g.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name).SetTargets([Sdf.Path(jp)])
        paths.append(str(g.GetPrim().GetPath()))
    return paths


class VacuumGripper:
    """Suction cup with a pressure-controlled vacuum. Seal is lost if the load exceeds the capacity."""

    OPEN, CLOSING, CLOSED = 0, 1, 2

    def __init__(self, view, index: int, count: int, on_release=None):
        self.view = view  # GripperView over all robots' grippers
        self.index = index
        self.count = count
        self.on_release = on_release  # callback(object_path) - wake the dropped body
        self.pressure = 0.0  # Pa, actual
        self.pressure_cmd = 0.0  # Pa, commanded
        self.on = False
        self.held: str | None = None  # prim path of the held body
        self.dropped: str | None = None  # set when the seal was lost (cleared by the task)
        self.load = (0.0, 0.0, 0.0)  # last (axial N, shear N, peel moment N*m)

    def set_pressure(self, pa: float) -> None:
        self.pressure_cmd = float(min(max(pa, VACUUM_MIN_PRESSURE), VACUUM_MAX_PRESSURE))

    def capacity(self) -> tuple[float, float, float]:
        f, m = cup_capacity(self.pressure, CUP_RADIUS)
        return f, VACUUM_FRICTION * f, m

    def close(self, pressure: float = VACUUM_MAX_PRESSURE) -> None:
        self.set_pressure(pressure)
        self.on = True
        self._action(1.0)

    def open(self) -> None:
        held = self.held or self._gripped()
        self.on = False
        self.pressure_cmd = 0.0
        self._action(-1.0)
        if held and self.on_release:
            self.on_release(held)
        self.held = None

    def status(self) -> int:
        return int(self.view.get_surface_gripper_status(indices=[self.index])[0])

    def _gripped(self) -> str | None:
        objs = self.view.get_gripped_objects(indices=[self.index])[0]
        return objs[0] if objs else None

    def _action(self, value: float) -> None:
        values = [0.0] * self.count
        values[self.index] = value
        self.view.apply_gripper_action(values, indices=[self.index])

    def update(self, dt: float, wrench: Wrench) -> None:
        target = self.pressure_cmd if self.on else 0.0
        self.pressure += (target - self.pressure) * min(1.0, dt / VACUUM_TIME_CONSTANT)
        if not self.on:
            return
        if self.held is None and self.status() == self.CLOSED:
            self.held = self._gripped()
        if self.held is None:
            return
        axial = max(wrench.payload_weight, 0.0)
        shear = float(np.linalg.norm(wrench.force[:2]))
        peel = float(np.linalg.norm(wrench.moment_at_cup[:2]))
        self.load = (axial, shear, peel)
        f_cap, s_cap, m_cap = self.capacity()
        if axial > f_cap or shear > s_cap or peel > m_cap:
            self.dropped = self.held
            self.open()


# ---------------------------------------------------------------------------
# Cartesian controller (one per robot)
# ---------------------------------------------------------------------------
class CartesianController:
    def __init__(self, base_position, start_tcp):
        self.base = np.asarray(base_position, dtype=float)
        self.p_cmd = np.asarray(start_tcp, dtype=float).copy()  # commanded TCP (world)
        self.v_cmd = np.zeros(3)
        self.a_cmd = np.zeros(3)
        self.e = np.zeros(3)  # impedance deflection
        self.e_dot = np.zeros(3)
        self.in_contact = False
        self.saturated = False  # last setpoint was out of reach and got held
        self.mode = ControlMode.HOLD

    def reset_to(self, p) -> None:
        self.p_cmd = np.asarray(p, dtype=float).copy()
        self.v_cmd[:] = 0
        self.a_cmd[:] = 0
        self.e[:] = 0
        self.e_dot[:] = 0

    def update(self, t: float, dt: float, cmd: CartesianCommand, wrench: Wrench) -> np.ndarray:
        if cmd.mode != self.mode:
            if cmd.mode != ControlMode.IMPEDANCE:
                self.e[:] = 0
                self.e_dot[:] = 0
            self.mode = cmd.mode
        p_prev = self.p_cmd.copy()
        ref_p, ref_v, ref_a = (cmd.reference(t) if cmd.reference is not None
                               else (self.p_cmd, np.zeros(3), np.zeros(3)))
        ref_p, ref_v, ref_a = np.asarray(ref_p, float), np.asarray(ref_v, float), np.asarray(ref_a, float)
        f_contact = wrench.contact
        self.in_contact = f_contact > CONTACT_FORCE

        if cmd.mode == ControlMode.HOLD:
            p = self.p_cmd.copy()
        elif cmd.mode == ControlMode.MOTION:
            p = ref_p
        elif cmd.mode in (ControlMode.FORCE, ControlMode.HYBRID):
            sel = np.array(cmd.selection if cmd.mode == ControlMode.HYBRID else (0, 0, 0), dtype=float)
            p = sel * ref_p + (1 - sel) * self.p_cmd  # motion axes follow the reference
            # force axis (z): guarded approach until contact, then admittance on the force error
            if self.in_contact or f_contact > 0.5 * cmd.force_ref:
                vz = -FORCE_GAIN * (cmd.force_ref - f_contact)
                vz = min(max(vz, -FORCE_MAX_SPEED), FORCE_MAX_SPEED)
            else:
                vz = -cmd.approach_speed
            if sel[2] == 0:
                p[2] = self.p_cmd[2] + vz * dt
        elif cmd.mode == ControlMode.IMPEDANCE:
            m = np.asarray(cmd.mass, float)
            k = np.asarray(cmd.stiffness, float)
            d = 2 * IMPEDANCE_DAMPING_RATIO * np.sqrt(k * m)
            # contact force = measured - what the held item itself pulls: -m (a + g z)
            f_ext = wrench.force + cmd.payload_mass * (ref_a + [0.0, 0.0, G])
            f_ext[np.abs(f_ext) < 2.0] = 0.0  # dead band against sensor noise / inertia residue
            e_ddot = (f_ext - d * self.e_dot - k * self.e) / m
            self.e_dot += e_ddot * dt
            self.e += self.e_dot * dt
            n = np.linalg.norm(self.e)
            if n > IMPEDANCE_MAX_DEFLECTION:
                self.e *= IMPEDANCE_MAX_DEFLECTION / n
            p = ref_p + self.e
        else:
            raise ValueError(cmd.mode)

        if robot_mod.inverse_kinematics(p - self.base) is None:  # out of reach: hold the last setpoint
            self.saturated = True
            p = self.p_cmd.copy()
        else:
            self.saturated = False
        v = (p - p_prev) / dt if dt > 0 else np.zeros(3)
        if cmd.mode == ControlMode.MOTION:
            v = ref_v  # exact feed-forward from the trajectory
        self.a_cmd = ref_a if cmd.mode in (ControlMode.MOTION, ControlMode.IMPEDANCE) else (v - self.v_cmd) / max(dt, 1e-6)
        self.p_cmd, self.v_cmd = p, v
        return p


# ---------------------------------------------------------------------------
# Fleet hardware interface (one Articulation view over every robot)
# ---------------------------------------------------------------------------
class DeltaFleet:
    """Reads joint states / wrenches and writes motor targets for all robots in one call each step."""

    def __init__(self, robots, gripper_paths: list[str], on_release=None):
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.robot.surface_gripper import GripperView

        self.robots = robots
        self.art = Articulation([r.articulation_path for r in robots])
        names = self.art.dof_names
        self.motor_idx = [names.index(n) for n in robots[0].motor_dof_names]
        self.tool_idx = names.index(robots[0].tool_dof_name)
        self.sensor = ForceTorqueSensor(self.art, self.art.link_names.index("Tool"), len(robots))
        view = GripperView(paths=gripper_paths)
        self.grippers = [VacuumGripper(view, i, len(robots), on_release) for i in range(len(robots))]
        start = [np.asarray(r.base_position) + robot_mod.HOME_TCP_LOCAL for r in robots]
        self.controllers = [CartesianController(r.base_position, s) for r, s in zip(robots, start)]
        self.commands = [CartesianCommand() for _ in robots]
        self.q = np.zeros((len(robots), len(names)))
        self.tcp = np.array(start)  # measured TCP (forward kinematics of the measured motor angles)

    def read(self, dt: float) -> None:
        self.q = self.art.get_dof_positions().numpy()
        for i, r in enumerate(self.robots):
            fk = robot_mod.forward_kinematics(self.q[i, self.motor_idx])
            if fk is not None:
                self.tcp[i] = r.local_to_world(fk)
        accel = np.array([c.a_cmd for c in self.controllers])
        self.sensor.update(dt, self.q[:, self.tool_idx], accel)
        for i, g in enumerate(self.grippers):
            g.update(dt, self.sensor.wrench(i))

    def write(self, t: float, dt: float) -> None:
        pos = self.art.get_dof_position_targets().numpy()
        vel = np.zeros_like(pos)
        for i, (ctrl, cmd) in enumerate(zip(self.controllers, self.commands)):
            p = ctrl.update(t, dt, cmd, self.sensor.wrench(i))
            q = robot_mod.inverse_kinematics(p - ctrl.base)
            q_ahead = robot_mod.inverse_kinematics(p + ctrl.v_cmd * 0.01 - ctrl.base)
            pos[i, self.motor_idx] = q
            if q_ahead is not None:
                vel[i, self.motor_idx] = (np.array(q_ahead) - np.array(q)) / 0.01
            pos[i, self.tool_idx] = cmd.tool_angle
        self.art.set_dof_position_targets(pos)
        self.art.set_dof_velocity_targets(vel)
