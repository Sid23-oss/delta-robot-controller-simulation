"""Shared simulation harness for scripts: start the app, build a cell, run physics."""

from __future__ import annotations

import settings  # noqa: F401

_app = None
_cells = []  # cells whose physics callbacks are registered


def start(headless: bool = True):
    global _app
    if _app is None:
        from isaacsim import SimulationApp

        _app = SimulationApp({"headless": headless})
    return _app


def setup(cfg: dict, controller: str | None = None, tool_extra_mass: float = 0.0, model_payload: float | None = None,
          belt: bool = True, friction=None):
    """Fresh stage + robot cell, physics at cfg rate on CPU, playing. Returns (scene, cell)."""
    import isaacsim.core.experimental.utils.app as app_utils

    from cell import RobotCell
    from sim_env import build_scene, physics_setup

    for old in _cells:
        old.detach()
    _cells.clear()
    if app_utils.is_playing() or app_utils.is_paused():
        app_utils.stop()
        _app.update()
    scene = build_scene(cfg, belt=belt)
    physics_setup(cfg["sim"]["physics_hz"])
    app_utils.play()
    _app.update()
    cell = RobotCell(cfg, scene, controller=controller, model_payload=model_payload)
    if tool_extra_mass:  # plant-side payload: the model only knows model_payload
        cell.plant.set_tool_extra_mass(tool_extra_mass)
    if friction:
        cell.plant.set_friction(friction["static"], friction["dynamic"], friction["viscous"])
    cell.attach()
    _cells.append(cell)
    return scene, cell


def run(cfg: dict, seconds: float) -> None:
    """Advance physics (and therefore the control loop) by `seconds`."""
    from isaacsim.core.simulation_manager import SimulationManager

    SimulationManager.step(steps=max(1, int(round(seconds * cfg["sim"]["physics_hz"]))))


def close() -> None:
    if _app is not None:
        _app.close()
