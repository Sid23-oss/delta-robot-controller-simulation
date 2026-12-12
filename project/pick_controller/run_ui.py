"""Interactive pick cell: one delta robot on the belt, torque-controlled (FTSMC or PD), with the control panel.

Run from the project folder:
    .\\project\\scripts\\run.ps1 project\\pick_controller\\run_ui.py                    (manual input panel)
    .\\project\\scripts\\run.ps1 project\\pick_controller\\run_ui.py --source=pipeline  (pipeline adapter path)

--source=pipeline: targets come through PipelineAdapter, fed by a ground-truth stand-in for the
VisionSense DetectionStore (spawned objects -> targets()). To plug in the real pipeline, give
PipelineAdapter the real cmaera_model.DetectionStore instead; nothing downstream changes.
"""

from __future__ import annotations

import sys

import harness
from settings import load_config


class GroundTruthStore:
    """Stand-in for cmaera_model.DetectionStore: targets() from the spawned objects' true poses."""

    def __init__(self, bench):
        self.bench = bench

    def targets(self, camera, now, belt_speed):
        out = []
        for obj in self.bench.objects:
            try:
                p, size = self.bench.geometry(obj)
            except Exception:
                continue
            x0 = self.bench.cfg["sim"]["robot_x"]
            if not (x0 - 10.0 < p[0] < x0 + 0.5) or p[2] < 0.8:  # parked far away / already past / fallen off
                continue
            out.append({"instance": obj.path, "object_id": obj.object_id, "name": obj.name, "kind": "",
                        "world_xyz": tuple(p), "yaw_deg": 0.0, "size_m": (float(size[0]), float(size[1])),
                        "seen_at": now})
        return out


def main():
    source_kind = "pipeline" if "--source=pipeline" in sys.argv else "manual"
    cfg = load_config()
    app = harness.start(headless=False)
    from isaacsim.core.rendering_manager import ViewportManager

    from control_laws import ftsm_settling_time
    from messages import ManualSource, PipelineAdapter
    from pick_scenario import PickBench
    from ui_panel import PickPanel

    bench = PickBench(cfg, controller=cfg["control"]["controller"], seed=0)
    if source_kind == "pipeline":
        adapter = PipelineAdapter(GroundTruthStore(bench), camera=1, belt_speed=lambda: bench.scene.conveyor.get_speed())
        bench.task.source = adapter
        panel = PickPanel(bench, source=None)
    else:
        panel = PickPanel(bench, source=bench.source)
    g = cfg["ftsmc"]
    print(f"[pick] controller {bench.cell.kind.upper()}, source {source_kind}; FTSMC T_s(e0 = {cfg['design']['e0']} rad) = "
          f"{ftsm_settling_time(g['alpha'], g['beta'], g['gamma'], cfg['design']['e0']):.4f} s")
    x0 = cfg["sim"]["robot_x"]
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[x0 - 2.6, -2.8, 2.4], target=[x0, -0.2, 1.1])
    close_after = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--seconds=")), None)
    demo = "--demo" in sys.argv  # spawn an object and pick it automatically (smoke test / quick look)
    if demo:
        panel.x.model.set_value(x0 + 0.25)
        panel.y.model.set_value(0.15)
        panel.spawn(object_id=1)  # a box: comes to rest (round objects can keep rolling)
        settled = bench.settle(panel.last_obj)
        panel.use_last()
        print(f"[pick] demo: {panel.last_obj.name} settled={settled}, pick point "
              f"({panel.x.model.get_value_as_float():.3f}, {panel.y.model.get_value_as_float():.3f}, "
              f"{panel.z.model.get_value_as_float():.3f})")
        panel.pick()
    frame = 0
    while app.is_running():
        app.update()  # advances physics; the controller runs in the physics pre-step callback
        frame += 1
        if frame % 5 == 0:
            panel.refresh()
        if close_after is not None and bench.cell.t >= close_after:
            print("[pick] status at close:\n" + panel.status.text)
            break
    harness.close()


if __name__ == "__main__":
    main()
