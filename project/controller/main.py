"""Sorting cell: conveyor + camera 1 perception + tracker + 3 delta robots picking by market value.

    spawner -> belt -> camera 1 (detections) -> tracker (Kalman, boundaries) -> priority tree per robot
            -> pick sequence (motion / hybrid force / impedance control, pneumatic vacuum) -> bins

Run from the project folder:
    .\\project\\scripts\\run.ps1 project\\controller\\main.py                 (GUI)
    .\\project\\scripts\\run.ps1 project\\controller\\main.py --headless --seconds=120
Options:
    --seconds=N    stop after N s of simulated time (default: GUI until closed, headless 120 s)
    --quiet        no per-pick console lines
    --tree         print robot 1's priority tree every 5 s
    --strategy=S   market_value (default) or expected_value: re-assign the classes and save the file

Outputs: console summary, project/data/controller/picks.jsonl (one line per pick attempt),
the bins' arrival log, and (GUI) a "Sorting cell" status window, camera 1's detection
window and the tracker's boundaries drawn on the belt behind camera 1.
"""

from __future__ import annotations

import sys

import config  # noqa: F401  (paths)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DEFAULT_HEADLESS_SECONDS = 120.0
GUI_REFRESH = 0.2  # s between status window / boundary drawing updates
BOUNDARY_COLORS = [(0.18, 0.44, 0.86), (0.18, 0.66, 0.31), (0.88, 0.63, 0.11)]  # per robot
UNASSIGNED_COLOR = (0.55, 0.55, 0.55)


def parse_args(argv):
    opts = {"headless": False, "seconds": None, "quiet": False, "tree": False, "strategy": None}
    for a in list(argv[1:]):
        if a == "--headless":
            opts["headless"] = True
        elif a.startswith("--seconds="):
            opts["seconds"] = float(a.split("=", 1)[1])
        elif a == "--quiet":
            opts["quiet"] = True
        elif a.startswith("--strategy="):
            opts["strategy"] = a.split("=", 1)[1]
        elif a == "--tree":
            opts["tree"] = True
        else:
            continue
        sys.argv.remove(a)
    if opts["headless"] and opts["seconds"] is None:
        opts["seconds"] = DEFAULT_HEADLESS_SECONDS
    return opts


class BoundaryDrawer:
    """Tracker boundaries as line loops on the belt (only behind camera 1, so it never sees them)."""

    LINE_WIDTH = 0.006  # m

    def __init__(self, stage, path="/World/Debug/TrackBoundaries", min_x=0.0):
        from pxr import Gf, Sdf, UsdGeom, Vt

        self.curves = UsdGeom.BasisCurves.Define(stage, path)
        self.curves.CreateTypeAttr("linear")
        self.curves.CreateWrapAttr("periodic")
        # Author every attribute now, before the renderer first sees the prim. Widths authored only
        # later (in draw) are never picked up, and the renderer then draws 1 m thick tubes.
        hidden = [Gf.Vec3f(0, 0, -10)] * 4
        self.curves.CreatePointsAttr(Vt.Vec3fArray(hidden))
        self.curves.CreateCurveVertexCountsAttr(Vt.IntArray([4]))
        self.curves.CreateWidthsAttr(Vt.FloatArray([self.LINE_WIDTH]))
        self.curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        pv = self.curves.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
        pv.Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)]))
        UsdGeom.PrimvarsAPI(self.curves).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        self.min_x = min_x

    def draw(self, tracker, now, belt_speed, color_of) -> None:
        from pxr import Gf, Vt

        pts, counts, colors = [], [], []
        for tr in tracker.tracks.values():
            if tr.x[0] < self.min_x or tr.status not in ("tracking", "claimed"):
                continue
            z = tr.top_z + 0.01
            for x, y in tr.boundary(now, belt_speed):
                pts.append(Gf.Vec3f(float(x), float(y), float(z)))
            counts.append(4)
            colors.append(Gf.Vec3f(*color_of(tr)))
        if not counts:  # keep one degenerate curve so the prim stays valid
            pts, counts, colors = [Gf.Vec3f(0, 0, -10)] * 4, [4], [Gf.Vec3f(0, 0, 0)]
        self.curves.GetPointsAttr().Set(Vt.Vec3fArray(pts))
        self.curves.GetCurveVertexCountsAttr().Set(Vt.IntArray(counts))
        self.curves.GetDisplayColorPrimvar().Set(Vt.Vec3fArray(colors))


def make_status_window(pickers, hierarchy):
    import omni.ui as ui

    window = ui.Window("Sorting cell", width=560, height=60 + 70 * len(pickers))
    labels = []
    with window.frame:
        with ui.VStack(spacing=4):
            for p in pickers:
                names = ", ".join(f"#{c} {hierarchy.classes[c].name}" for c in p.classes)
                ui.Label(f"Robot {p.i + 1}: {names}", height=18)
                labels.append(ui.Label("", height=36, word_wrap=True))
            total = ui.Label("", height=18)
    return window, labels, total


if __name__ == "__main__":
    opts = parse_args(sys.argv)
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": opts["headless"]})

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    import numpy as np

    from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
    from isaacsim.core.simulation_manager import SimulationManager
    from omni.physx import get_physx_scene_query_interface

    import camera as camera_mod
    import robot as robot_mod
    import spawner as spawner_mod
    from bins import build_bins
    from cmaera_model import PerceptionSystem
    from config import Assignment, ClassHierarchy, load_tracker_module
    from conveyor import build_conveyor, create_speed_window
    from optimisation_technique import assign_classes, class_arrival_rates, compare_strategies
    from picking_alogorithm import PickLog, RobotPicker, summary
    from robot_controller import DeltaFleet, build_vacuum_grippers

    tracker_mod = load_tracker_module()

    # --- class priorities ----------------------------------------------------------------------
    hierarchy = ClassHierarchy.load()
    assignment = Assignment.load()
    if assignment is None or assignment.auto_update or opts["strategy"]:
        strategy = opts["strategy"] or (assignment.strategy if assignment else "market_value")
        rates = class_arrival_rates()
        assignment = assign_classes(hierarchy, strategy, rates)
        assignment.save(hierarchy, notes=["expected performance (belt at its default speed):"]
                        + ["  " + n for n in compare_strategies(hierarchy, rates)])
    assigned = {c for r in assignment.robots for c in r.classes}
    print(f"Class assignment ({assignment.strategy}):")
    for r in assignment.robots:
        print(f"  robot {r.robot + 1}: " + ", ".join(
            f"#{c} {hierarchy.classes[c].name} {hierarchy.classes[c].market_value:.2f} {hierarchy.currency} "
            f"-> {r.bins[c]} bin" for c in r.classes))
    print(hierarchy.tree_text(highlight=assigned, top=2))

    # --- scene -----------------------------------------------------------------------------------
    stage_utils.create_new_stage()
    conveyor = build_conveyor()
    stations = camera_mod.build_camera_stations(show_viewports=False)
    robots = robot_mod.build_robots()
    gripper_paths = build_vacuum_grippers(robots)
    spawner = spawner_mod.Spawner(conveyor)
    bins = build_bins(spawner)
    stage = stage_utils.get_current_stage(backend="usd")

    headless = opts["headless"]
    control_window = None
    if not headless:
        control_window = create_speed_window(conveyor)
        x0 = robot_mod.ROBOT_XS[0]
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[x0 - 4.0, -4.2, 3.2], target=[x0, 0.0, 1.0])

    SimulationManager.set_physics_dt(spawner_mod.PHYSICS_DT)
    app_utils.play()
    simulation_app.update()

    # --- controller ------------------------------------------------------------------------------
    cam1 = stations[0]
    view = (cam1.position[0] - camera_mod.COVER_ALONG / 2, cam1.position[0] + camera_mod.COVER_ALONG / 2)
    perception = PerceptionSystem(stations[:1], conveyor, show_windows=not headless)  # camera 1 only
    tracker = tracker_mod.ObjectTracker(cam1, view, forget_x=robot_mod.ROBOT_XS[-1] + tracker_mod.DROP_PAST_X)

    def wake(path: str) -> None:
        """A released body can be asleep in mid-air: give it a nudge so gravity takes over."""
        spawner.pool.refresh_view()
        for inst in spawner.pool.instances:
            if inst.path == path:
                spawner.pool.view.set_velocities([[0.0, 0.0, -0.05]], [[0.0, 0.0, 0.0]], indices=[inst.index])
                return

    def raycast(origin, direction, distance):
        """First rigid body along the ray that is not part of a robot (the ray may start inside the cup)."""
        query = get_physx_scene_query_interface()
        o, d = np.asarray(origin, dtype=float), np.asarray(direction, dtype=float)
        left = float(distance)
        for _ in range(6):
            hit = query.raycast_closest(tuple(map(float, o)), tuple(map(float, d)), left)
            if not hit or not hit.get("hit"):
                return None
            body = hit["rigidBody"]
            if not body.startswith("/World/Robots"):
                return body
            step = float(hit["distance"]) + 0.001  # skip our own cup and look again behind it
            o, left = o + d * step, left - step
            if left <= 0:
                return None
        return None

    def probe(xy):
        """What is really below a point (skipping robots): (body name, surface z)."""
        query = get_physx_scene_query_interface()
        o, left = np.array([xy[0], xy[1], 2.6]), 2.6
        for _ in range(12):
            hit = query.raycast_closest(tuple(map(float, o)), (0.0, 0.0, -1.0), left)
            if not hit or not hit.get("hit"):
                return None
            if not hit["rigidBody"].startswith("/World/Robots"):
                return [hit["rigidBody"].split("/")[-1], round(float(hit["position"][2]), 4)]
            step = max(float(hit["distance"]), 0.0) + 0.02  # step past the robot part and look again
            o, left = o - [0.0, 0.0, step], left - step
        return None

    def truth(instance: str, cup_xy, predicted_xy):
        """Evaluation only (the controller never uses it): the target, and what lies under cup / prediction."""
        return {"target": instance, "under_cup": probe(cup_xy), "under_prediction": probe(predicted_xy)}

    fleet = DeltaFleet(robots, gripper_paths, on_release=wake)
    log = PickLog()
    pickers = [RobotPicker(i, robots[i], fleet, tracker, hierarchy, assignment.robots[i], bins.for_robot(i),
                           raycast, log, verbose=not opts["quiet"], truth=truth) for i in range(len(robots))]
    owner = {c: r.robot for r in assignment.robots for c in r.classes}

    drawer = status = None
    if not headless:
        drawer = BoundaryDrawer(stage, min_x=view[1])
        status = make_status_window(pickers, hierarchy)

    last_t = SimulationManager.get_simulation_time()
    next_gui, next_tree = 0.0, 5.0
    try:
        paused_note = False
        sim_seconds = 0.0  # longest simulated time reached (for the summary)
        while simulation_app.is_running():
            if not app_utils.is_playing():
                # Pause/Stop pressed in the GUI: physics views are invalid while stopped, so don't touch
                # the robots/objects; keep the window responsive and wait for Play.
                if not paused_note:
                    print("[main] timeline paused/stopped - controller waiting. Press Play to continue "
                          "(after Stop the scene is reset; restart the script for a clean run).")
                    paused_note = True
                simulation_app.update()
                continue
            SimulationManager.step()
            RenderingManager.render()
            simulation_app.update()
            t = SimulationManager.get_simulation_time()
            if paused_note:  # just resumed: restart the step clock (Stop resets sim time to 0)
                paused_note = False
                last_t = t
                continue
            dt = t - last_t
            last_t = t
            sim_seconds = max(sim_seconds, t)
            if dt <= 0:
                continue
            spawner.update(t, dt)
            perception.update(t)
            v = conveyor.get_speed()

            fleet.read(dt)
            tracker.update(t, v, perception.store.latest(1))
            for p in pickers:
                p.step(t, dt, v)
            fleet.write(t, dt)

            if opts["tree"] and t >= next_tree and pickers[0].tree is not None:
                next_tree = t + 5.0
                print(pickers[0].tree.render(t))
            if not headless and t >= next_gui:
                next_gui = t + GUI_REFRESH
                drawer.draw(tracker, t, v, lambda tr: BOUNDARY_COLORS[owner[tr.object_id]]
                            if tr.object_id in owner else UNASSIGNED_COLOR)
                _, labels, total = status
                for p, lab in zip(pickers, labels):
                    g, w = p.grip, fleet.sensor.wrench(p.i)
                    target = f"track {p.track.track_id} #{p.track.object_id}" if p.track else "-"
                    lab.text = (f"{p.phase.value:9s} {fleet.controllers[p.i].mode.value:9s} target {target:16s} "
                                f"F {w.contact:6.1f} N  vacuum {g.pressure / 1000:4.0f} kPa\n"
                                f"delivered {p.stats.delivered}/{p.stats.attempts}  "
                                f"{p.stats.value:.2f} {hierarchy.currency}  re-grips {p.stats.regrips}")
                total.text = (f"tracks {len(tracker.tracks)}   value recovered "
                              f"{sum(p.stats.value for p in pickers):.2f} {hierarchy.currency}")
            if opts["seconds"] is not None and t >= opts["seconds"]:
                break
    finally:
        spawner.close()
        perception.close()
        log.close()
    print(summary(pickers, hierarchy, tracker, sim_seconds))
    print(bins.summary())
    print(f"pick log: {log.path}")
    simulation_app.close()
