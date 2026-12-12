"""Where does the time per controlled physics step go?"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import settings  # noqa: E402,F401

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager  # noqa: E402

import robot as robot_mod  # noqa: E402
from dynamics import DeltaDynamics, params_from_stage  # noqa: E402
from kinematics import DeltaKinematics, geometry_from_asset  # noqa: E402
from settings import load_config  # noqa: E402
from sim_env import TorquePlant, build_scene, physics_setup  # noqa: E402

cfg = load_config()
belt = "--nobelt" not in sys.argv
scene = build_scene(cfg, belt=belt)
kin = DeltaKinematics(geometry_from_asset())
dyn = DeltaDynamics(kin, params_from_stage(scene.stage, scene.robot.articulation_path, robot_mod.UPPER_ARM_LENGTH))
physics_setup(1000)
print('device before:', SimulationManager.get_device(), 'gpu dynamics:', SimulationManager.is_gpu_dynamics_enabled(), 'fabric:', SimulationManager.is_fabric_enabled())
if '--cpu' in sys.argv:
    SimulationManager.set_device('cpu')
    SimulationManager.enable_gpu_dynamics(False)
    print('device after:', SimulationManager.get_device(), 'gpu dynamics:', SimulationManager.is_gpu_dynamics_enabled())
app_utils.play()
app.update()
plant = TorquePlant(scene.robot, 300.0)
N = 1000


def timed(label, fn):
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    print(f"{label:38s} {1000 * (time.perf_counter() - t0) / N:7.3f} ms/step")


timed("SimulationManager.step() only", SimulationManager.step)
timed("plant.read()", plant.read)
q, qd = plant.read()
timed("plant.apply()", lambda: plant.apply(np.zeros(3)))
timed("dyn.terms()", lambda: dyn.terms(q, qd))

# callback-driven: one Python call steps many physics steps, control inside the pre-step callback
count = [0]


def cb(dt, ctx):
    qq, qqd = plant.read()
    plant.apply(dyn.terms(qq, qqd)[2])
    count[0] += 1


uid = SimulationManager.register_callback(cb, event=SimulationEvent.PHYSICS_PRE_STEP)
t0 = time.perf_counter()
SimulationManager.step(steps=N)
print(f"{'step(steps=N) + control in callback':38s} {1000 * (time.perf_counter() - t0) / N:7.3f} ms/step  (callbacks: {count[0]})")
SimulationManager.deregister_callback(uid)
app.close()

