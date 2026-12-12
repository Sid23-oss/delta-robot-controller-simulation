"""Starter script: drops a cube onto a ground plane and prints its height.

Run from this folder with the venv active:
    python hello_isaac.py
"""

from isaacsim import SimulationApp

# Must be created before any other isaacsim import.
simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Cube, DistantLight, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager

stage_utils.create_new_stage()

GroundPlane("/World/GroundPlane", positions=[0, 0, 0])
DistantLight("/World/Light").set_intensities(300)

Cube(paths="/World/Cube", positions=[0, 0, 2.0], sizes=0.3)
cube = RigidPrim(paths="/World/Cube")
GeomPrim(paths="/World/Cube", apply_collision_apis=True)

SimulationManager.set_physics_dt(1.0 / 60.0)
app_utils.play()
simulation_app.update()

# Runs until you close the Isaac Sim window (or press Ctrl+C in the terminal).
step = 0
while simulation_app.is_running():
    SimulationManager.step()
    RenderingManager.render()
    simulation_app.update()
    if step % 30 == 0:
        positions, _ = cube.get_world_poses()
        print(f"step {step:4d}  cube z = {float(positions.numpy()[0][2]):.3f} m")
    step += 1

simulation_app.close()
