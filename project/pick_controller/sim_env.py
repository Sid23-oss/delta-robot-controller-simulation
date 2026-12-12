"""Simulation side: one delta robot cell (robot + belt + drop tray), torque-mode plant, sensor model.

TorquePlant
  * the motor joints' PhysX drives get stiffness = damping = 0, so the only motor input is
    the effort we apply every physics step (set_dof_efforts, clipped at tau_max)
  * plant-side disturbances for robustness tests: joint friction (PhysX static / dynamic /
    viscous joint friction) and extra mass on the tool (payload) - the controller is not told
Sensor
  * encoder quantisation on q, white noise on q_dot, then the controller's low-pass filter
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import settings  # noqa: F401  (sys.path)


@dataclass
class Scene:
    stage: object
    conveyor: object
    robot: object  # robot.DeltaRobot
    gripper_path: str
    bin_center: tuple[float, float, float]  # x, y of the bin floor centre, floor height


def build_scene(cfg: dict, belt: bool = True) -> Scene:
    """New stage with the conveyor, one delta robot at sim.robot_x, a drop tray and the suction gripper.

    The asset stays nominal (the dynamics model reads its parameters from it); plant-side payload
    is added after play with TorquePlant.set_tool_extra_mass, which the model does not see.
    """
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.experimental.objects import Cube, DistantLight, GroundPlane
    from isaacsim.core.experimental.prims import GeomPrim
    from pxr import UsdPhysics

    import robot as robot_mod
    from conveyor import build_conveyor
    from gripper import author_surface_gripper

    stage_utils.create_new_stage()
    stage = stage_utils.get_current_stage(backend="usd")
    x0 = float(cfg["sim"]["robot_x"])
    if belt:
        conveyor = build_conveyor(speed=float(cfg["sim"]["belt_speed"]))
    else:
        conveyor = None
        GroundPlane("/World/GroundPlane", positions=[0, 0, 0], sizes=50)
        DistantLight("/World/Light").set_intensities(300)
    robot = robot_mod.build_robots(robot_xs=[x0])[0]

    # Open-front chute bin beside the belt (static colliders): the catalog has objects up to ~1 m across,
    # so the bin spans from just outside the rail to y_far; the near side is only a low lip.
    b = cfg["task"]["bin"]
    xh, yn, yf, fz, wh, lip, th = (float(b[k]) for k in ("x_half", "y_near", "y_far", "floor", "wall", "lip", "thick"))
    yc, yl = (yn + yf) / 2, abs(yn - yf)
    parts = {
        "Floor": ([x0, yc, fz - th / 2], [2 * xh, yl, th]),
        "WallFar": ([x0, yf - th / 2, fz + wh / 2], [2 * xh, th, wh]),
        "WallUp": ([x0 - xh - th / 2, yc, fz + wh / 2], [th, yl, wh]),
        "WallDown": ([x0 + xh + th / 2, yc, fz + wh / 2], [th, yl, wh]),
        "Lip": ([x0, yn + th / 2, fz + lip / 2], [2 * xh, th, lip]),
        "Stand": ([x0, yc, (fz - th) / 2], [0.1, 0.1, fz - th]),
    }
    paths = [f"/World/Bin/{k}" for k in parts]
    Cube(paths=paths, sizes=1.0, scales=[v[1] for v in parts.values()], positions=[v[0] for v in parts.values()],
         colors="seagreen")
    GeomPrim(paths=paths, apply_collision_apis=True)

    cup = np.asarray(robot.base_position) + robot_mod.HOME_TCP_LOCAL
    gripper_path = author_surface_gripper(stage, robot.tool_link_path, robot_mod.TOOL_LENGTH, cup,
                                          max_grip_distance=0.012)
    return Scene(stage, conveyor, robot, gripper_path, (x0, yc, fz))


def set_belt_speed(scene: Scene, speed: float) -> None:
    """Belt speed, applied immediately. The conveyor's OmniGraph node only ticks on app updates; tests
    that step physics directly would never see a new speed, so the belt body's surface velocity is
    also written here (the node writes the same value whenever it does tick)."""
    from pxr import Gf, PhysxSchema

    scene.conveyor.set_speed(float(speed))
    api = PhysxSchema.PhysxSurfaceVelocityAPI(scene.stage.GetPrimAtPath(scene.conveyor.body_path))
    api.GetSurfaceVelocityEnabledAttr().Set(True)
    api.GetSurfaceVelocityAttr().Set(Gf.Vec3f(float(speed), 0.0, 0.0))


class TorquePlant:
    """Motor-torque interface to the simulated delta robot (create after play())."""

    def __init__(self, robot, tau_max: float):
        from isaacsim.core.experimental.prims import Articulation

        self.robot = robot
        self.tau_max = float(tau_max)
        self.art = Articulation(robot.articulation_path)
        names = self.art.dof_names
        self.motor_idx = [names.index(n) for n in robot.motor_dof_names]
        self.tool_idx = names.index(robot.tool_dof_name)
        self.n_dof = len(names)
        # Drives off on the actuated joints: no stiffness, no damping -> pure torque control.
        self.art.set_dof_gains(stiffnesses=np.zeros((1, 3)), dampings=np.zeros((1, 3)), dof_indices=self.motor_idx)
        self.art.set_dof_max_efforts(np.full((1, 3), 1e6), dof_indices=self.motor_idx)  # we clip ourselves
        self.set_friction(0.0, 0.0, 0.0)
        self.link_names = self.art.link_names
        self._tool_link = self.link_names.index("Tool")
        self.tool_mass0 = float(self.art.get_link_masses().numpy()[0, self._tool_link])
        self.last_tau = np.zeros(3)
        self.braked = False

    def gains(self):
        k, d = self.art.get_dof_gains()
        return k.numpy()[0, self.motor_idx], d.numpy()[0, self.motor_idx]

    def set_friction(self, static: float, dynamic: float, viscous: float) -> None:
        self.art.set_dof_friction_properties(
            static_frictions=np.full((1, 3), float(static)),
            dynamic_frictions=np.full((1, 3), float(dynamic)),
            viscous_frictions=np.full((1, 3), float(viscous)),
            dof_indices=self.motor_idx,
        )

    def set_tool_extra_mass(self, kg: float) -> None:
        self.art.set_link_masses(np.array([[self.tool_mass0 + float(kg)]]), link_indices=[self._tool_link])

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.art.get_dof_positions().numpy()[0, self.motor_idx]
        qd = self.art.get_dof_velocities().numpy()[0, self.motor_idx]
        return q.astype(float), qd.astype(float)

    def apply(self, tau) -> np.ndarray:
        tau = np.clip(np.asarray(tau, dtype=float), -self.tau_max, self.tau_max)
        self.art.set_dof_efforts(tau[None, :], dof_indices=self.motor_idx)
        self.last_tau = tau
        return tau

    BRAKE_STIFFNESS = 1.0e5  # N m/rad, holding brake (engaged on E-stop / disable)
    BRAKE_DAMPING = 2.0e3  # N m s/rad

    def brake(self, on: bool) -> None:
        """Holding brakes: the motor torque is zero and the joint drive acts as a stiff lock at the
        current angle (a real robot's spring-applied brakes); off -> drives back to zero gains."""
        if on:
            q, _ = self.read()
            targets = self.art.get_dof_position_targets().numpy()
            targets[0, self.motor_idx] = q
            self.art.set_dof_position_targets(targets)
            self.art.set_dof_gains(stiffnesses=np.full((1, 3), self.BRAKE_STIFFNESS),
                                   dampings=np.full((1, 3), self.BRAKE_DAMPING), dof_indices=self.motor_idx)
        else:
            self.art.set_dof_gains(stiffnesses=np.zeros((1, 3)), dampings=np.zeros((1, 3)), dof_indices=self.motor_idx)
        self.braked = on

    def hold_state(self, q, qd=None) -> None:
        """Teleport the motors (and let the loop solver fix the passive joints) - test setup only."""
        pos = self.art.get_dof_positions().numpy()
        pos[0, self.motor_idx] = q
        self.art.set_dof_positions(pos)
        vel = np.zeros_like(pos)
        if qd is not None:
            vel[0, self.motor_idx] = qd
        self.art.set_dof_velocities(vel)


class Sensor:
    """Encoder quantisation + velocity noise (what a real drive would report)."""

    def __init__(self, encoder_bits: int, qd_noise_std: float, seed: int = 0):
        self.res = 2.0 * math.pi / (2**int(encoder_bits))
        self.qd_std = float(qd_noise_std)
        self.rng = np.random.default_rng(seed)

    def measure(self, q, qd):
        qm = np.round(np.asarray(q) / self.res) * self.res
        qdm = np.asarray(qd) + self.rng.normal(0.0, self.qd_std, 3) if self.qd_std > 0 else np.asarray(qd)
        return qm, qdm


def physics_setup(hz: float) -> None:
    """Physics rate (control runs once per physics step) on the CPU pipeline. Call before play().

    One robot + a few objects: CPU PhysX is ~3x faster per step than the GPU pipeline
    (1.7 ms vs 5.7 ms at 1 kHz on this machine), whose per-step sync cost dominates.
    """
    from isaacsim.core.simulation_manager import SimulationManager

    SimulationManager.set_physics_dt(1.0 / float(hz))
    SimulationManager.set_device("cpu")
    SimulationManager.enable_gpu_dynamics(False)
