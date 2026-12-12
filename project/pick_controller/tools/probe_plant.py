"""Probe: joint conventions, torque mode, open-loop gravity hold, step timing."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import settings  # noqa: E402,F401

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

import robot as robot_mod  # noqa: E402
from dynamics import DeltaDynamics, params_from_stage  # noqa: E402
from kinematics import DeltaKinematics, geometry_from_asset  # noqa: E402
from settings import load_config  # noqa: E402
from sim_env import TorquePlant, build_scene, physics_setup  # noqa: E402

cfg = load_config()
scene = build_scene(cfg)
kin = DeltaKinematics(geometry_from_asset())
params = params_from_stage(scene.stage, scene.robot.articulation_path, robot_mod.UPPER_ARM_LENGTH)
print("params from asset:", params.describe())
dyn = DeltaDynamics(kin, params)
physics_setup(cfg["sim"]["physics_hz"])
app_utils.play()
app.update()
plant = TorquePlant(scene.robot, cfg["limits"]["tau_max"])
print("dofs:", plant.art.dof_names)
print("motor idx", plant.motor_idx, "gains after zeroing:", plant.gains())
q, qd = plant.read()
print("q (deg)", np.degrees(q).round(3), "home", np.degrees(robot_mod.HOME_ANGLES).round(3))
tcp = RigidPrim(scene.robot.tool_link_path)
base = np.array(scene.robot.base_position)
pose = tcp.get_world_poses()[0].numpy()[0] - [0, 0, robot_mod.TOOL_LENGTH]
print("FK(q)+base", (kin.fk(q) + base).round(5), " tool-link world - tool length", pose.round(5))
print("link masses:", dict(zip(plant.link_names, plant.art.get_link_masses().numpy()[0].round(3))))

# Open-loop gravity hold: tau = G_model(q) only (no feedback). Drift = model gravity mismatch.
q0 = q.copy()
for k in range(500):
    q, qd = plant.read()
    plant.apply(dyn.terms(q, qd)[2])
    SimulationManager.step()
q, qd = plant.read()
print(f"gravity-only hold 0.5 s: drift (deg) {np.degrees(q - q0).round(4)}, qd {qd.round(4)}, G {dyn.terms(q, qd)[2].round(2)}")

# Zero torque: free fall of the arms (sanity check that the drives are really off)
q0 = q.copy()
for k in range(100):
    plant.apply(np.zeros(3))
    SimulationManager.step()
q, qd = plant.read()
print(f"zero torque 0.1 s: change (deg) {np.degrees(q - q0).round(3)}")

# Timing: read + model + apply + step at 1 kHz
plant.hold_state(np.array(robot_mod.HOME_ANGLES))
t0 = time.perf_counter()
for k in range(1000):
    q, qd = plant.read()
    plant.apply(dyn.inverse(q, qd, np.zeros(3)))
    SimulationManager.step()
el = time.perf_counter() - t0
print(f"1000 controlled physics steps: {el:.2f} s wall ({el:.2f}x slower than real time at 1 kHz)")
app.close()
