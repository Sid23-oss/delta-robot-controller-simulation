"""Delta picking robots (3 arms + rotating suction tool), one after every camera.

Layout along the belt (belt moves +x), positions come from camera.py:

    ... [ CAM 1 view ] ROBOT 1 [ CAM 2 view ] ROBOT 2 [ CAM 3 view ] ROBOT 3 ...

  * Each robot hangs from a steel portal frame over the belt. The frame's posts
    stand outside every camera's view; the robot's whole workspace sits in the
    free belt between two camera views.
  * Mechanism (physics, closed loop): base -> 3 motors (revolute) -> upper arm
    -> universal joint -> forearm -> universal joint -> travelling platform ->
    tool rotation (revolute) -> suction cup. The universal joints have parallel
    inner axes and outer axes parallel to the motor, so the platform only
    translates, like a parallelogram delta. Arm 1 closes the chain inside the
    articulation; arms 2 and 3 close the loop with joints excluded from it.
  * MODEL ONLY: the robots just hold their home pose. Nothing in here moves
    them - that is the controller's job (project/controller).

Actuated joints (position drives, angles in the Articulation API are radians):
    motor_1, motor_2, motor_3   upper-arm angle below horizontal (+ = arm down)
    tool_rotate                 suction tool rotation about the vertical
Every other DOF in the articulation is a passive universal-joint axis.

Run from the project folder (conveyor + spawner + cameras + robots):
    .\\project\\scripts\\run.ps1 project\\simulation\\robot.py

Use from another script (after build_conveyor / build_camera_stations):
    from robot import build_robots, inverse_kinematics, forward_kinematics
    robots = build_robots()
    robots[0].articulation_path       # -> isaacsim.core.experimental.prims.Articulation(...)
    robots[0].world_to_local(p)       # world point -> robot base frame
    inverse_kinematics(tcp_local)     # (th1, th2, th3) rad, or None if unreachable
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from camera import MAX_OBJECT_HEIGHT, POST_Y, ROBOT_XS
from conveyor import BELT_TOP_HEIGHT, BELT_WIDTH
from spawner import matrix_to_quat_wxyz

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# Kinematics (sized for the whole 1 m belt and the tallest object, see layout_report()).
MOTOR_RADIUS = 0.20  # m, base centre -> motor axis
PLATFORM_RADIUS = 0.08  # m, platform centre -> platform universal joint
UPPER_ARM_LENGTH = 0.60  # m, motor axis -> elbow
FOREARM_LENGTH = 1.30  # m, elbow -> platform joint
TOOL_LENGTH = 0.25  # m, platform joint plane -> suction cup face (TCP)
ARM_ANGLES_DEG = (90.0, 210.0, 330.0)  # direction of each arm around the base (0 = +x, belt flow)

# Work envelope the geometry is checked against (TCP, relative to the robot centre over the belt).
REACH_RADIUS = 0.65  # m, covers the full belt width with +-0.4 m of tracking along the belt
TCP_Z_MIN = BELT_TOP_HEIGHT  # suction cup on the belt
TCP_Z_MAX = BELT_TOP_HEIGHT + 0.80  # above the tallest object
BASE_HEIGHT_ABOVE_BELT = 1.93  # m, motor-axis plane above the belt surface
BASE_Z = BELT_TOP_HEIGHT + BASE_HEIGHT_ABOVE_BELT

HOME_TCP_Z = BELT_TOP_HEIGHT + MAX_OBJECT_HEIGHT + 0.06  # parked over the belt, clear of every object

# Motors
MOTOR_LIMITS_DEG = (-60.0, 110.0)
MOTOR_STIFFNESS = 2.0e3  # N*m/deg
MOTOR_DAMPING = 1.0e2  # N*m*s/deg
MOTOR_MAX_TORQUE = 300.0  # N*m (after gearbox)
MOTOR_MAX_SPEED_DEG = 720.0  # deg/s
TOOL_STIFFNESS = 5.0e2
TOOL_DAMPING = 2.0e1
TOOL_MAX_TORQUE = 50.0
TOOL_MAX_SPEED_DEG = 1080.0

# Link masses (kg)
BASE_MASS = 40.0
UPPER_ARM_MASS = 2.0
FOREARM_MASS = 0.8  # carbon rod pair
JOINT_CROSS_MASS = 0.2  # universal-joint spider
PLATFORM_MASS = 1.0
TOOL_MASS = 0.5

SOLVER_POSITION_ITERATIONS = 32  # stiff loop closure
SOLVER_VELOCITY_ITERATIONS = 4

# Looks
FOREARM_ROD_SPACING = 0.09  # m between the two carbon rods
FOREARM_ROD_RADIUS = 0.012
UPPER_ARM_RADIUS = 0.035
SUCTION_CUP_RADIUS = 0.04
HOUSING_COLOR = (0.92, 0.92, 0.90)
MOTOR_COLOR = (0.15, 0.15, 0.17)
ARM_COLOR = (0.95, 0.55, 0.10)
CARBON_COLOR = (0.06, 0.06, 0.06)
METAL_COLOR = (0.72, 0.74, 0.76)
CUP_COLOR = (0.10, 0.20, 0.45)
FRAME_COLOR = (0.44, 0.50, 0.56)  # same slate gray as the camera stands

# Portal frame
FRAME_POST_SIZE = 0.10  # m, square steel tube
FRAME_POST_Y = POST_Y  # in line with the camera gantry posts -> outside every camera view
FRAME_POST_X_OFFSET = 0.55  # m, posts at robot_x +- this
FRAME_BEAM_Z = BASE_Z + 0.60  # beam centre, above the highest elbow
MOUNT_COLUMN_SIZE = 0.12

# ---------------------------------------------------------------------------
# Kinematics (pure math, robot base frame: origin on the motor-axis plane at the
# robot centre, axes parallel to the world, z up)
# ---------------------------------------------------------------------------
_PHI = np.radians(ARM_ANGLES_DEG)
_RADIAL = np.stack([np.cos(_PHI), np.sin(_PHI), np.zeros(3)], axis=1)  # arm direction
_TANGENT = np.stack([-np.sin(_PHI), np.cos(_PHI), np.zeros(3)], axis=1)  # motor axis (+ angle = arm down)
_Z = np.array([0.0, 0.0, 1.0])


def motor_points() -> np.ndarray:
    return MOTOR_RADIUS * _RADIAL


def elbow_points(angles) -> np.ndarray:
    a = np.asarray(angles, dtype=float)[:, None]
    return motor_points() + UPPER_ARM_LENGTH * (np.cos(a) * _RADIAL - np.sin(a) * _Z)


def inverse_kinematics(tcp) -> tuple[float, float, float] | None:
    """TCP position (robot base frame, m) -> motor angles (rad, + = down), or None if out of reach."""
    platform = np.asarray(tcp, dtype=float) + [0.0, 0.0, TOOL_LENGTH]
    angles = []
    for phi in _PHI:
        c, s = math.cos(phi), math.sin(phi)
        # platform joint in the arm's own frame (x out, y along the motor axis, z up), relative to the motor
        x0 = c * platform[0] + s * platform[1] + PLATFORM_RADIUS - MOTOR_RADIUS
        y0 = -s * platform[0] + c * platform[1]
        z0 = platform[2]
        a, b = -2 * UPPER_ARM_LENGTH * x0, 2 * UPPER_ARM_LENGTH * z0
        rhs = FOREARM_LENGTH**2 - UPPER_ARM_LENGTH**2 - x0 * x0 - y0 * y0 - z0 * z0
        n = math.hypot(a, b)
        if n == 0 or abs(rhs) > n:
            return None
        base, spread = math.atan2(b, a), math.acos(rhs / n)
        chosen = None
        for t in (base + spread, base - spread):
            ex, ez = UPPER_ARM_LENGTH * math.cos(t), -UPPER_ARM_LENGTH * math.sin(t)
            if x0 * ez - z0 * ex > 0:  # elbow on the outside ("knee out")
                chosen = math.atan2(math.sin(t), math.cos(t))
        if chosen is None:
            return None
        angles.append(chosen)
    return tuple(angles)


def forward_kinematics(angles) -> np.ndarray | None:
    """Motor angles (rad) -> TCP position (robot base frame, m), or None if the arms can't close."""
    # Platform centre is where three spheres (elbow shifted in by the platform radius) meet.
    c = elbow_points(angles) - PLATFORM_RADIUS * _RADIAL
    ex = c[1] - c[0]
    d = np.linalg.norm(ex)
    ex /= d
    i = ex @ (c[2] - c[0])
    ey = c[2] - c[0] - i * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    j = ey @ (c[2] - c[0])
    x = d / 2  # equal sphere radii
    y = (i * i + j * j - 2 * i * x) / (2 * j)
    zz = FOREARM_LENGTH**2 - x * x - y * y
    if zz < 0:
        return None
    p = c[0] + x * ex + y * ey + math.sqrt(zz) * ez
    if p[2] > c[0][2]:  # take the solution below the elbows
        p = c[0] + x * ex + y * ey - math.sqrt(zz) * ez
    return p - [0.0, 0.0, TOOL_LENGTH]


HOME_TCP_LOCAL = np.array([0.0, 0.0, HOME_TCP_Z - BASE_Z])
HOME_ANGLES = inverse_kinematics(HOME_TCP_LOCAL)


def check_workspace(samples: int = 9) -> tuple[bool, float, float, float]:
    """Is the whole cylinder (REACH_RADIUS, TCP_Z_MIN..TCP_Z_MAX) reachable?

    Returns (ok, min motor angle, max motor angle, worst forearm out-of-plane angle), degrees.
    """
    lo, hi, worst = math.inf, -math.inf, 0.0
    for z in np.linspace(TCP_Z_MIN, TCP_Z_MAX, samples):
        for x in np.linspace(-REACH_RADIUS, REACH_RADIUS, 2 * samples - 1):
            for y in np.linspace(-REACH_RADIUS, REACH_RADIUS, 2 * samples - 1):
                if x * x + y * y > REACH_RADIUS**2 + 1e-9:
                    continue
                tcp = np.array([x, y, z - BASE_Z])
                angles = inverse_kinematics(tcp)
                if angles is None:
                    return False, lo, hi, worst
                lo, hi = min(lo, *angles), max(hi, *angles)
                platform = tcp + [0, 0, TOOL_LENGTH] + PLATFORM_RADIUS * _RADIAL
                rods = platform - elbow_points(angles)
                worst = max(worst, float(np.abs(np.einsum("ij,ij->i", rods, _TANGENT)).max() / FOREARM_LENGTH))
    ok = math.radians(MOTOR_LIMITS_DEG[0]) <= lo and hi <= math.radians(MOTOR_LIMITS_DEG[1])
    return ok, math.degrees(lo), math.degrees(hi), math.degrees(math.asin(worst))


def layout_report() -> str:
    ok, lo, hi, oop = check_workspace()
    home = ", ".join(f"{math.degrees(a):.1f}" for a in HOME_ANGLES)
    lines = [
        "Delta robot layout",
        f"  arms            : motor radius {MOTOR_RADIUS} m, upper arm {UPPER_ARM_LENGTH} m, forearm "
        f"{FOREARM_LENGTH} m, platform radius {PLATFORM_RADIUS} m, tool {TOOL_LENGTH} m",
        f"  base            : motor axes at z = {BASE_Z:.3f} m ({BASE_HEIGHT_ABOVE_BELT:.2f} m above the belt)",
        f"  work envelope   : radius {REACH_RADIUS} m, TCP z {TCP_Z_MIN:.2f}..{TCP_Z_MAX:.2f} m "
        f"(belt {BELT_WIDTH} m wide) -> {'OK' if ok else 'NOT REACHABLE'}, "
        f"motors {lo:.0f}..{hi:.0f} deg (limits {MOTOR_LIMITS_DEG[0]:.0f}..{MOTOR_LIMITS_DEG[1]:.0f}), "
        f"forearm swing <= {oop:.0f} deg",
        f"  home            : TCP z = {HOME_TCP_Z:.3f} m, motors ({home}) deg",
    ]
    for i, x in enumerate(ROBOT_XS, start=1):
        lines.append(f"  robot {i}: x = {x:6.2f} m")
    lines.append(f"  frame posts at x = robot +-{FRAME_POST_X_OFFSET} m, y = +-{FRAME_POST_Y:.3f} m, "
                 f"top beams at z = {FRAME_BEAM_Z:.3f} m")
    return "\n".join(lines)


def print_layout() -> None:
    print(layout_report())


@dataclass
class DeltaRobot:
    index: int
    root_path: str  # cell Xform (robot + frame)
    articulation_path: str  # prim with ArticulationRootAPI -> Articulation(articulation_path)
    base_position: tuple[float, float, float]  # robot base frame origin, world (axes parallel to world)
    tcp_path: str  # Xform at the suction cup face (child of the tool link)
    tool_link_path: str  # rigid body carrying the suction cup (e.g. for a surface gripper / attach joint)
    motor_dof_names: tuple[str, str, str] = ("motor_1", "motor_2", "motor_3")
    tool_dof_name: str = "tool_rotate"
    home_angles: tuple[float, float, float] = HOME_ANGLES  # rad

    def world_to_local(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float) - self.base_position

    def local_to_world(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float) + self.base_position


# ---------------------------------------------------------------------------
# USD helpers (all bodies are authored unrotated, so local frames = world axes)
# ---------------------------------------------------------------------------
def _frame_with_axis(axis, along: str) -> np.ndarray:
    """Rotation matrix whose local `along` axis ("x" or "z") points along `axis`."""
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(a, helper)
    b /= np.linalg.norm(b)
    c = np.cross(a, b)
    return np.column_stack([a, b, c]) if along == "x" else np.column_stack([b, c, a])


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _quatf(m: np.ndarray):
    from pxr import Gf

    w, x, y, z = matrix_to_quat_wxyz(m)
    return Gf.Quatf(float(w), float(x), float(y), float(z))


def _place(prim, pos, rot=None, scale=None) -> None:
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp().Set(_quatf(np.eye(3) if rot is None else rot))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def _color(gprim, color) -> None:
    from pxr import Gf

    gprim.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def _rod(stage, path, p0, p1, radius, color, collide=False):
    from pxr import UsdGeom, UsdPhysics

    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateAxisAttr("Z")
    cyl.CreateRadiusAttr(radius)
    cyl.CreateHeightAttr(float(np.linalg.norm(p1 - p0)))
    _place(cyl.GetPrim(), (p0 + p1) / 2, _frame_with_axis(p1 - p0, "z"))
    _color(cyl, color)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    return cyl


def _block(stage, path, center, size, color, collide=False):
    from pxr import UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    _place(cube.GetPrim(), center, scale=size)
    _color(cube, color)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def _ball(stage, path, center, radius, color):
    from pxr import UsdGeom

    sph = UsdGeom.Sphere.Define(stage, path)
    sph.CreateRadiusAttr(radius)
    _place(sph.GetPrim(), center)
    _color(sph, color)
    return sph


def _link(stage, path, pos, mass, com=(0.0, 0.0, 0.0), inertia=None):
    """Rigid body Xform at `pos` (robot-local), unrotated, with explicit mass properties."""
    from pxr import Gf, UsdGeom, UsdPhysics

    xf = UsdGeom.Xform.Define(stage, path)
    _place(xf.GetPrim(), pos)
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    m = UsdPhysics.MassAPI.Apply(xf.GetPrim())
    m.CreateMassAttr(float(mass))
    m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    i = float(inertia if inertia is not None else mass * 0.01)
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(i, i, i))
    return xf.GetPrim()


def _revolute(stage, path, body0, body1, pos0, pos1, at, axis, zero_offset=0.0, exclude=False):
    """Revolute joint about `axis` through point `at`; bodies sit at pos0 / pos1 (all robot-local).

    zero_offset: joint reading (rad) in the authored pose.
    """
    from pxr import Gf, Sdf, UsdPhysics

    j = UsdPhysics.RevoluteJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    frame = _frame_with_axis(axis, "x")
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, np.asarray(at) - pos0)))
    j.CreateLocalPos1Attr(Gf.Vec3f(*map(float, np.asarray(at) - pos1)))
    j.CreateLocalRot0Attr(_quatf(frame))
    j.CreateLocalRot1Attr(_quatf(frame @ _rot_x(zero_offset)))
    j.CreateAxisAttr("X")
    if exclude:
        j.CreateExcludeFromArticulationAttr(True)
    return j


def _drive(joint, stiffness, damping, max_force, max_speed_deg, target_deg, limits_deg=None) -> None:
    from pxr import PhysxSchema, UsdPhysics

    prim = joint.GetPrim()
    if limits_deg is not None:
        joint.CreateLowerLimitAttr(float(limits_deg[0]))
        joint.CreateUpperLimitAttr(float(limits_deg[1]))
    d = UsdPhysics.DriveAPI.Apply(prim, "angular")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(float(stiffness))
    d.CreateDampingAttr(float(damping))
    d.CreateMaxForceAttr(float(max_force))
    d.CreateTargetPositionAttr(float(target_deg))
    PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr(float(max_speed_deg))
    PhysxSchema.JointStateAPI.Apply(prim, "angular").CreatePositionAttr(float(target_deg))


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------
def _build_frame(stage, base: str) -> None:
    """Static portal: 4 posts outside the camera views, beams on top, a column holding the robot."""
    from pxr import Sdf, UsdGeom

    UsdGeom.Xform.Define(stage, base)
    s = FRAME_POST_SIZE
    ground, top = -BASE_Z, FRAME_BEAM_Z - BASE_Z + s / 2  # cell coordinates
    for ix, dx in enumerate((-FRAME_POST_X_OFFSET, FRAME_POST_X_OFFSET)):
        for iy, dy in enumerate((-FRAME_POST_Y, FRAME_POST_Y)):
            _block(stage, f"{base}/Post_{ix}{iy}", (dx, dy, (ground + top) / 2), (s, s, top - ground),
                   FRAME_COLOR, collide=True)
        _block(stage, f"{base}/CrossBeam_{ix}", (dx, 0.0, FRAME_BEAM_Z - BASE_Z),
               (s, 2 * FRAME_POST_Y + s, s), FRAME_COLOR, collide=True)
    for iy, dy in enumerate((-FRAME_POST_Y, FRAME_POST_Y)):
        _block(stage, f"{base}/SideBeam_{iy}", (0.0, dy, FRAME_BEAM_Z - BASE_Z),
               (2 * FRAME_POST_X_OFFSET + s, s, s), FRAME_COLOR, collide=True)
    # Centre beam along x carries the robot; it runs between the arms, so they swing clear of it.
    _block(stage, f"{base}/MountBeam", (0.0, 0.0, FRAME_BEAM_Z - BASE_Z),
           (2 * FRAME_POST_X_OFFSET + s, s, s), FRAME_COLOR, collide=True)
    col_bottom = 0.22  # top of the robot housing
    col_top = FRAME_BEAM_Z - BASE_Z - s / 2
    _block(stage, f"{base}/MountColumn", (0.0, 0.0, (col_bottom + col_top) / 2),
           (MOUNT_COLUMN_SIZE, MOUNT_COLUMN_SIZE, col_top - col_bottom), FRAME_COLOR)
    # Like the camera stands: no frame shadows across the belt.
    for prim in stage.GetPrimAtPath(base).GetChildren():
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)


def _build_delta(stage, path: str) -> tuple[str, str]:
    """Articulated delta robot under `path` (robot base frame = parent cell frame). Returns (tcp, tool link)."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    art = PhysxSchema.PhysxArticulationAPI.Apply(root)
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(SOLVER_POSITION_ITERATIONS)
    art.CreateSolverVelocityIterationCountAttr(SOLVER_VELOCITY_ITERATIONS)

    home = np.array(HOME_ANGLES)
    motors = motor_points()
    elbows = elbow_points(home)
    platform_c = HOME_TCP_LOCAL + [0.0, 0.0, TOOL_LENGTH]
    platform_j = platform_c + PLATFORM_RADIUS * _RADIAL
    origin = np.zeros(3)

    # --- base (fixed to the world) --------------------------------------------------------
    base = f"{path}/Base"
    _link(stage, base, origin, BASE_MASS, inertia=2.0)
    fix = UsdPhysics.FixedJoint.Define(stage, f"{path}/Joints/world_fixed")
    fix.CreateBody1Rel().SetTargets([base])
    world_pos = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).ExtractTranslation()
    fix.CreateLocalPos0Attr(Gf.Vec3f(world_pos))
    fix.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))

    housing_r = MOTOR_RADIUS - 0.06
    _rod(stage, f"{base}/Housing", (0, 0, -0.06), (0, 0, 0.22), housing_r, HOUSING_COLOR)
    _rod(stage, f"{base}/Cap", (0, 0, 0.22), (0, 0, 0.24), housing_r - 0.02, METAL_COLOR)
    _rod(stage, f"{base}/BottomCover", (0, 0, -0.09), (0, 0, -0.06), housing_r - 0.03, METAL_COLOR)
    for i in range(3):
        m, t, r = motors[i], _TANGENT[i], _RADIAL[i]
        # gearbox at the arm, motor body behind it along the axis
        _rod(stage, f"{base}/Gearbox_{i + 1}", m - 0.07 * t, m + 0.07 * t, 0.075, HOUSING_COLOR)
        _rod(stage, f"{base}/Motor_{i + 1}", m + 0.07 * t, m + 0.24 * t, 0.06, MOTOR_COLOR)
        _rod(stage, f"{base}/MotorCap_{i + 1}", m + 0.24 * t, m + 0.26 * t, 0.045, METAL_COLOR)
        _block(stage, f"{base}/Bracket_{i + 1}", m - 0.05 * r + [0, 0, 0.09], (0.10, 0.10, 0.10), HOUSING_COLOR)

    # --- arms -------------------------------------------------------------------------------
    platform = f"{path}/Platform"
    for i in range(3):
        n = i + 1
        t, r = _TANGENT[i], _RADIAL[i]
        m, e, pj = motors[i], elbows[i], platform_j[i]
        rod_dir = (pj - e) / FOREARM_LENGTH
        v = np.cross(t, rod_dir)
        v /= np.linalg.norm(v)

        upper = f"{path}/UpperArm_{n}"
        _link(stage, upper, m, UPPER_ARM_MASS, com=(e - m) / 2, inertia=UPPER_ARM_MASS * UPPER_ARM_LENGTH**2 / 12)
        _rod(stage, f"{upper}/Hub", -0.08 * t, 0.08 * t, 0.06, ARM_COLOR)
        _rod(stage, f"{upper}/Tube", np.zeros(3), e - m, UPPER_ARM_RADIUS, ARM_COLOR)
        _rod(stage, f"{upper}/ElbowBar", e - m - 0.06 * t, e - m + 0.06 * t, 0.028, METAL_COLOR)
        j = _revolute(stage, f"{path}/Joints/motor_{n}", base, upper, origin, m, m, t, zero_offset=HOME_ANGLES[i])
        _drive(j, MOTOR_STIFFNESS, MOTOR_DAMPING, MOTOR_MAX_TORQUE, MOTOR_MAX_SPEED_DEG,
               math.degrees(HOME_ANGLES[i]), MOTOR_LIMITS_DEG)

        # elbow universal joint: about the motor axis, then about v (perpendicular to the forearm)
        cross_e = f"{path}/ElbowCross_{n}"
        _link(stage, cross_e, e, JOINT_CROSS_MASS, inertia=1e-3)
        _ball(stage, f"{cross_e}/Spider", np.zeros(3), 0.03, METAL_COLOR)
        _revolute(stage, f"{path}/Joints/elbow_{n}_a", upper, cross_e, m, e, e, t)

        fore = f"{path}/Forearm_{n}"
        mid = (e + pj) / 2
        _link(stage, fore, mid, FOREARM_MASS, inertia=FOREARM_MASS * FOREARM_LENGTH**2 / 12)
        half = (pj - e) / 2
        w = FOREARM_ROD_SPACING / 2 * t  # visual rod pair spread (parallelogram look)
        for side, sgn in (("A", 1), ("B", -1)):
            _rod(stage, f"{fore}/Rod{side}", -half + sgn * w, half + sgn * w, FOREARM_ROD_RADIUS, CARBON_COLOR)
            _ball(stage, f"{fore}/BallTop{side}", -half + sgn * w, 0.02, METAL_COLOR)
            _ball(stage, f"{fore}/BallBottom{side}", half + sgn * w, 0.02, METAL_COLOR)
        _rod(stage, f"{fore}/SpringTop", -half * 0.9 - w, -half * 0.9 + w, 0.006, METAL_COLOR)
        _rod(stage, f"{fore}/SpringBottom", half * 0.9 - w, half * 0.9 + w, 0.006, METAL_COLOR)
        _revolute(stage, f"{path}/Joints/elbow_{n}_b", cross_e, fore, e, mid, e, v)

        # platform universal joint: about v (parallel to the elbow one), then about the motor axis
        cross_p = f"{path}/PlatformCross_{n}"
        _link(stage, cross_p, pj, JOINT_CROSS_MASS, inertia=1e-3)
        _ball(stage, f"{cross_p}/Spider", np.zeros(3), 0.025, METAL_COLOR)
        _revolute(stage, f"{path}/Joints/wrist_{n}_b", fore, cross_p, mid, pj, pj, v)
        if i == 0:
            _link(stage, platform, platform_c, PLATFORM_MASS, inertia=0.005)
        # arm 1 is the articulation's tree path to the platform; arms 2 and 3 close the loop
        _revolute(stage, f"{path}/Joints/wrist_{n}_a", cross_p, platform, pj, platform_c, pj, t, exclude=i > 0)

    # --- platform + rotating suction tool ------------------------------------------------------
    _rod(stage, f"{platform}/Plate", (0, 0, -0.015), (0, 0, 0.015), PLATFORM_RADIUS + 0.02, METAL_COLOR, collide=True)
    for i in range(3):
        pj = PLATFORM_RADIUS * _RADIAL[i]
        _rod(stage, f"{platform}/WristBar_{i + 1}", pj - 0.06 * _TANGENT[i], pj + 0.06 * _TANGENT[i], 0.018, METAL_COLOR)
    _rod(stage, f"{platform}/Bearing", (0, 0, -0.05), (0, 0, -0.015), 0.035, MOTOR_COLOR)

    tool = f"{path}/Tool"
    _link(stage, tool, platform_c, TOOL_MASS, com=(0, 0, -TOOL_LENGTH / 2), inertia=1e-3)
    cup_top = -TOOL_LENGTH + 0.05
    _rod(stage, f"{tool}/Shaft", (0, 0, -0.05), (0, 0, cup_top), 0.018, METAL_COLOR)
    _rod(stage, f"{tool}/VacuumBlock", (0, 0, cup_top + 0.05), (0, 0, cup_top + 0.01), 0.03, CUP_COLOR)
    _rod(stage, f"{tool}/Bellows", (0, 0, cup_top), (0, 0, -TOOL_LENGTH + 0.012), SUCTION_CUP_RADIUS * 0.7, CUP_COLOR)
    _rod(stage, f"{tool}/Cup", (0, 0, -TOOL_LENGTH + 0.012), (0, 0, -TOOL_LENGTH), SUCTION_CUP_RADIUS, CUP_COLOR,
         collide=True)
    tcp = UsdGeom.Xform.Define(stage, f"{tool}/TCP")
    _place(tcp.GetPrim(), (0, 0, -TOOL_LENGTH))
    jt = _revolute(stage, f"{path}/Joints/tool_rotate", platform, tool, platform_c, platform_c, platform_c, -_Z)
    _drive(jt, TOOL_STIFFNESS, TOOL_DAMPING, TOOL_MAX_TORQUE, TOOL_MAX_SPEED_DEG, 0.0)
    return f"{tool}/TCP", tool


def build_robots(root_path: str = "/World/Robots", robot_xs=ROBOT_XS) -> list[DeltaRobot]:
    """Create one delta robot + portal frame per entry in robot_xs. SimulationApp must already exist."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, UsdGeom

    if HOME_ANGLES is None:
        raise RuntimeError("home TCP is out of reach - check the robot geometry settings")
    stage = stage_utils.get_current_stage(backend="usd")
    robots = []
    for i, x in enumerate(robot_xs):
        cell = f"{root_path}/Cell_{i + 1}"
        cell_xf = UsdGeom.Xform.Define(stage, cell)
        cell_xf.AddTranslateOp().Set(Gf.Vec3d(float(x), 0.0, BASE_Z))
        _build_frame(stage, f"{cell}/Frame")
        art = f"{cell}/Delta"
        tcp, tool = _build_delta(stage, art)
        robots.append(DeltaRobot(i, cell, art, (float(x), 0.0, BASE_Z), tcp, tool))
    return robots


# ---------------------------------------------------------------------------
# Standalone: conveyor + spawner + cameras + robots (robots only hold home)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    headless = "--headless" in sys.argv
    if headless:
        sys.argv.remove("--headless")
    run_seconds = None
    for a in list(sys.argv):
        if a.startswith("--seconds="):
            run_seconds = float(a.split("=", 1)[1])
            sys.argv.remove(a)

    import camera as camera_mod

    camera_mod.print_layout()
    print_layout()

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": headless})

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
    from isaacsim.core.simulation_manager import SimulationManager

    import spawner as spawner_mod
    from conveyor import build_conveyor, create_speed_window

    stage_utils.create_new_stage()
    conveyor = build_conveyor()
    stations = camera_mod.build_camera_stations(
        show_viewports=camera_mod.SHOW_CAMERA_VIEWPORTS and not headless
    )
    robots = build_robots()

    control_window = None
    if not headless:
        control_window = create_speed_window(conveyor)
        x0 = ROBOT_XS[0]
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[x0 - 4.5, -5.0, 3.6], target=[x0 + 1.0, 0.0, 1.4])

    SimulationManager.set_physics_dt(spawner_mod.PHYSICS_DT)
    app_utils.play()
    simulation_app.update()

    spawner = spawner_mod.Spawner(conveyor)
    last_t = SimulationManager.get_simulation_time()
    try:
        while simulation_app.is_running():
            SimulationManager.step()
            RenderingManager.render()
            simulation_app.update()
            t = SimulationManager.get_simulation_time()
            spawner.update(t, t - last_t)
            last_t = t
            if run_seconds is not None and t >= run_seconds:
                break
    finally:
        spawner.close()
    simulation_app.close()
