"""Drop-off bins: where the delta robots put the objects they pick from the belt.

Layout (top view, belt moves +x), one robot cell from robot.py:

          y
          ^   post                           post
          |    #  [========= BIN (left) ========]  #
          |       ------------ rail -------------
    belt  |  -->        robot works over here         -->
          |       ------------ rail -------------
          |    #  [========= BIN (right) =======]  #
          |   post                           post
          +--------------------------------------------> x

  * Every robot gets BINS_SIDES bins (default: left and right), centred on the
    robot along the belt, between the guide rail and its portal frame posts.
    3 robots -> bins 1..6: bin 1 = robot 1 left, bin 2 = robot 1 right, ...
  * Totes are open boxes (static colliders) on a stand. The rim sits below the
    belt surface, so a carried object only has to clear the guide rails.
  * The drop point (bin centre) is inside the robot's reach for any release
    height from DROP_TCP_Z_MIN up to robot.TCP_Z_MAX (checked in layout_report).
  * Bins stay out of every camera view, so objects in a bin are never detected.
  * Bookkeeping: the bins register a recycle rule with the spawner, so objects
    being carried to a bin, or lying in one, are not recycled as "off the belt".
    Each object stays in its bin for BIN_DWELL_TIME s (or until the bin holds
    BIN_CAPACITY objects, oldest first) and is then recycled as "bin emptied",
    so the object pool never runs dry. Every arrival is logged per bin.

Nothing here moves objects - the robot controller does the picking and dropping.

Run from the project folder (conveyor + spawner + cameras + robots + bins):
    .\\project\\scripts\\run.ps1 project\\simulation\\bins.py

Use from another script (after build_robots):
    from bins import build_bins
    bins = build_bins(spawner)            # spawner optional: enables the bookkeeping
    b = bins.for_robot(0)[0]              # robot 1's first bin
    b.drop_point(hang=0.3)                # world TCP point to release an object hanging 0.3 m below the cup
    bins.bin_at((x, y, z))                # which bin a point is in (or None)
    bins.contents(b.index)                # objects in it right now
    bins.counts()                         # objects delivered per bin so far
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import robot as robot_mod
from conveyor import BELT_TOP_HEIGHT, BELT_WIDTH, RAIL_THICKNESS
from robot import BASE_Z, FRAME_POST_SIZE, FRAME_POST_X_OFFSET, FRAME_POST_Y, ROBOT_XS, TCP_Z_MAX

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
BINS_SIDES = ("left", "right")  # left = +y (left of the belt flow), right = -y

# Tote size (inside). Objects are big (median footprint ~0.46 m, largest ~0.73 m),
# so a bin takes the whole free space between the guide rail and the frame posts.
BIN_INNER_LENGTH = 0.80  # m along the belt (frame posts are at robot_x +- 0.55)
BIN_INNER_WIDTH = 0.55  # m across
BIN_DEPTH = 0.35  # m, rim to floor (inside)
BIN_RIM_Z = BELT_TOP_HEIGHT - 0.05  # m, a little below the belt surface
BIN_WALL = 0.02  # m wall / floor thickness
BIN_GAP_TO_RAIL = 0.07  # m between the outer face of the guide rail and the bin wall

DROP_CLEARANCE = 0.05  # m between the rim and the bottom of a released object
DROP_TCP_Z_MIN = BELT_TOP_HEIGHT + 0.25  # lowest release height the reach check guarantees

# Bookkeeping
BIN_DWELL_TIME = 30.0  # s an object stays in a bin before the bin is "emptied" (recycled)
BIN_CAPACITY = 8  # objects; past this the oldest ones are emptied right away
CARRY_ZONE_X_MARGIN = 0.25  # m beyond the bin ends along x where a carried object is still protected
LOG_ARRIVALS = True

# Looks: one colour per bin (bin 1, 2, ...) so sorted classes are easy to tell apart.
BIN_COLORS = ["#2f6fdb", "#2fa84f", "#e0a11b", "#c0392b", "#8e44ad", "#16a3a3"]
BIN_FLOOR_COLOR = "#3a3a3a"
STAND_COLOR = "slategray"
BIN_STATIC_FRICTION = 0.8
BIN_DYNAMIC_FRICTION = 0.6
BIN_RESTITUTION = 0.05

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
RAIL_OUTER_Y = BELT_WIDTH / 2 + RAIL_THICKNESS
BIN_INNER_Y_MIN = RAIL_OUTER_Y + BIN_GAP_TO_RAIL + BIN_WALL  # |y| of the inner face of the belt-side wall
BIN_CENTER_Y = BIN_INNER_Y_MIN + BIN_INNER_WIDTH / 2
BIN_OUTER_Y = BIN_INNER_Y_MIN + BIN_INNER_WIDTH + BIN_WALL
BIN_FLOOR_Z = BIN_RIM_Z - BIN_DEPTH  # top of the floor (inside)
POST_INNER_Y = FRAME_POST_Y - FRAME_POST_SIZE / 2
POST_INNER_X = FRAME_POST_X_OFFSET - FRAME_POST_SIZE / 2


@dataclass
class Bin:
    index: int  # 1-based, global
    robot: int  # 0-based robot index (robot.build_robots order)
    side: str  # "left" (+y) / "right" (-y)
    path: str
    center: tuple[float, float]  # world x, y of the inside
    color: str
    inner_size: tuple[float, float] = (BIN_INNER_LENGTH, BIN_INNER_WIDTH)  # along x, along y
    floor_z: float = BIN_FLOOR_Z
    rim_z: float = BIN_RIM_Z

    def contains(self, p, margin: float = 0.0) -> bool:
        """Is world point p inside the tote (between the walls, from the floor up to just above the rim)?"""
        x, y, z = p
        return (
            abs(x - self.center[0]) <= self.inner_size[0] / 2 + margin
            and abs(y - self.center[1]) <= self.inner_size[1] / 2 + margin
            and self.floor_z - 0.05 <= z <= self.rim_z + 0.10
        )

    def drop_point(self, hang: float = 0.0) -> tuple[float, float, float]:
        """World TCP position to release an object whose lowest point hangs `hang` m below the cup."""
        z = max(self.rim_z + DROP_CLEARANCE + hang, DROP_TCP_Z_MIN)
        return (self.center[0], self.center[1], z)


@dataclass
class BinEntry:
    name: str  # spawner instance, e.g. "Obj_0012"
    object_id: int
    arrived: float  # sim time


@dataclass
class BinSet:
    bins: list[Bin]
    contents_by_bin: dict[int, list[BinEntry]] = field(default_factory=dict)
    delivered: dict[int, int] = field(default_factory=dict)  # bin index -> objects delivered in total
    delivered_ids: dict[int, dict[int, int]] = field(default_factory=dict)  # bin -> object_id -> count
    _where: dict[str, int] = field(default_factory=dict)  # instance name -> bin index

    def __post_init__(self):
        for b in self.bins:
            self.contents_by_bin.setdefault(b.index, [])
            self.delivered.setdefault(b.index, 0)
            self.delivered_ids.setdefault(b.index, {})

    # ------------------------------------------------------------- queries
    def for_robot(self, robot_index: int) -> list[Bin]:
        return [b for b in self.bins if b.robot == robot_index]

    def bin_at(self, p) -> Bin | None:
        for b in self.bins:
            if b.contains(p):
                return b
        return None

    def contents(self, bin_index: int) -> list[BinEntry]:
        return list(self.contents_by_bin[bin_index])

    def counts(self) -> dict[int, int]:
        return dict(self.delivered)

    def in_carry_zone(self, p) -> bool:
        """Between the belt and a bin of some robot, at or above bin-floor height (object being carried)."""
        x, y, z = p
        if abs(y) > BIN_OUTER_Y or z < BIN_FLOOR_Z - 0.05:
            return False
        half = BIN_INNER_LENGTH / 2 + CARRY_ZONE_X_MARGIN
        return any(abs(x - b.center[0]) <= half for b in self.bins)

    # ------------------------------------------------------------- spawner hook
    def recycle_rule(self, inst, p, reason, sim_time):
        """Spawner.recycle_rule: keep objects in bins / being carried, empty bins after the dwell time."""
        b = self.bin_at(p)
        prev = self._where.get(inst.name)
        if prev is not None and (b is None or b.index != prev):
            self._leave(inst.name, prev)  # taken out again (or moved to another bin)
        if b is not None:
            if inst.name not in self._where:
                self._arrive(b, inst, sim_time)
            entries = self.contents_by_bin[b.index]
            entry = next(e for e in entries if e.name == inst.name)
            overfull = len(entries) > BIN_CAPACITY and entries[0] is entry
            if sim_time - entry.arrived >= BIN_DWELL_TIME or overfull:
                self._leave(inst.name, b.index)
                return "bin emptied"
            return None
        if reason in ("off the belt side", "fell off the belt") and self.in_carry_zone(p):
            return None
        return reason

    def _arrive(self, b: Bin, inst, sim_time: float) -> None:
        self._where[inst.name] = b.index
        self.contents_by_bin[b.index].append(BinEntry(inst.name, inst.object_id, sim_time))
        self.delivered[b.index] += 1
        ids = self.delivered_ids[b.index]
        ids[inst.object_id] = ids.get(inst.object_id, 0) + 1
        if LOG_ARRIVALS:
            from object import get_object_type

            obj = get_object_type(inst.object_id)
            print(f"[bins] t={sim_time:7.2f}s  bin {b.index} (robot {b.robot + 1} {b.side}) <- "
                  f"{inst.name} #{inst.object_id} {obj.name}  [{len(self.contents_by_bin[b.index])} inside]")

    def _leave(self, name: str, bin_index: int) -> None:
        self._where.pop(name, None)
        self.contents_by_bin[bin_index] = [e for e in self.contents_by_bin[bin_index] if e.name != name]

    def summary(self) -> str:
        lines = ["Bins: delivered so far (inside now)"]
        for b in self.bins:
            top = sorted(self.delivered_ids[b.index].items(), key=lambda kv: -kv[1])[:5]
            ids = ", ".join(f"#{k}x{v}" for k, v in top) or "-"
            lines.append(f"  bin {b.index} (robot {b.robot + 1} {b.side:5s}): {self.delivered[b.index]:3d} "
                         f"({len(self.contents_by_bin[b.index])})  {ids}")
        return "\n".join(lines)


def bin_layout(robot_xs=ROBOT_XS, root_path: str = "/World/Bins") -> list[Bin]:
    """Where the bins go (no USD - usable without Isaac Sim)."""
    bins = []
    for r, x in enumerate(robot_xs):
        for side in BINS_SIDES:
            idx = len(bins) + 1
            sign = 1.0 if side == "left" else -1.0
            bins.append(Bin(idx, r, side, f"{root_path}/Bin_{idx}", (float(x), sign * BIN_CENTER_Y),
                            BIN_COLORS[(idx - 1) % len(BIN_COLORS)]))
    return bins


def check_drop_reach(samples: int = 9) -> tuple[bool, float]:
    """Can every robot reach its bins' drop points (+-15 % of the inside) at every release height?

    Returns (ok, lowest TCP z that reaches the bin centre).
    """
    ok = True
    for z in np.linspace(DROP_TCP_Z_MIN, TCP_Z_MAX, samples):
        for dx in (-0.15 * BIN_INNER_LENGTH, 0.0, 0.15 * BIN_INNER_LENGTH):
            for dy in (-0.15 * BIN_INNER_WIDTH, 0.0, 0.15 * BIN_INNER_WIDTH):
                for sign in (1.0, -1.0):
                    p = np.array([dx, sign * (BIN_CENTER_Y + dy), z - BASE_Z])
                    ok &= robot_mod.inverse_kinematics(p) is not None
    lowest = TCP_Z_MAX
    for z in np.arange(TCP_Z_MAX, BIN_RIM_Z, -0.01):
        if robot_mod.inverse_kinematics(np.array([0.0, BIN_CENTER_Y, z - BASE_Z])) is None:
            break
        lowest = z
    return ok, lowest


def layout_report() -> str:
    ok, lowest = check_drop_reach()
    fits = BIN_OUTER_Y <= POST_INNER_Y and BIN_INNER_LENGTH / 2 + BIN_WALL <= POST_INNER_X
    lines = [
        "Bin layout",
        f"  tote (inside)   : {BIN_INNER_LENGTH:.2f} m along x {BIN_INNER_WIDTH:.2f} m across x {BIN_DEPTH:.2f} m deep, "
        f"rim z = {BIN_RIM_Z:.2f} m (belt top {BELT_TOP_HEIGHT:.2f} m)",
        f"  across the belt : |y| {BIN_INNER_Y_MIN:.3f}..{BIN_INNER_Y_MIN + BIN_INNER_WIDTH:.3f} m inside, "
        f"centre {BIN_CENTER_Y:.3f} m, outer wall {BIN_OUTER_Y:.3f} m "
        f"(rail {RAIL_OUTER_Y:.2f} m, frame posts {POST_INNER_Y:.3f} m) -> {'fits' if fits else 'HITS THE FRAME'}",
        f"  drop reach      : TCP z {DROP_TCP_Z_MIN:.2f}..{TCP_Z_MAX:.2f} m over the middle of each bin -> "
        f"{'OK' if ok else 'NOT REACHABLE'}; bin centre reachable down to TCP z = {lowest:.2f} m",
        f"  bookkeeping     : objects stay {BIN_DWELL_TIME:.0f} s (max {BIN_CAPACITY} per bin), then 'bin emptied'",
    ]
    for b in bin_layout():
        lines.append(f"  bin {b.index}: robot {b.robot + 1} {b.side:5s} centre ({b.center[0]:6.2f}, {b.center[1]:+.3f}) "
                     f"colour {b.color}")
    return "\n".join(lines)


def print_layout() -> None:
    print(layout_report())


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------
def build_bins(spawner=None, robot_xs=ROBOT_XS, root_path: str = "/World/Bins") -> BinSet:
    """Create the totes on their stands. SimulationApp must already exist.

    Pass the Spawner to enable the bookkeeping (objects in bins are kept and counted).
    """
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.experimental.materials import RigidBodyMaterial
    from isaacsim.core.experimental.objects import Cube
    from isaacsim.core.experimental.prims import GeomPrim
    from pxr import UsdGeom

    stage = stage_utils.get_current_stage(backend="usd")
    bins = bin_layout(robot_xs, root_path)
    material = RigidBodyMaterial(
        f"{root_path}/BinMaterial",
        static_frictions=BIN_STATIC_FRICTION,
        dynamic_frictions=BIN_DYNAMIC_FRICTION,
        restitutions=BIN_RESTITUTION,
    )
    lx, ly, w = BIN_INNER_LENGTH, BIN_INNER_WIDTH, BIN_WALL
    wall_z = (BIN_FLOOR_Z + BIN_RIM_Z) / 2
    stand_top = BIN_FLOOR_Z - w  # underside of the floor
    leg = 0.05

    for b in bins:
        UsdGeom.Xform.Define(stage, b.path)
        cx, cy = b.center
        # Tote: floor + 4 walls (static colliders).
        tote = [f"{b.path}/Floor", f"{b.path}/WallBelt", f"{b.path}/WallOuter", f"{b.path}/WallUp", f"{b.path}/WallDown"]
        towards_belt = -math.copysign(1.0, cy)
        Cube(
            paths=tote,
            sizes=1.0,
            scales=[
                [lx + 2 * w, ly + 2 * w, w],
                [lx + 2 * w, w, BIN_DEPTH],
                [lx + 2 * w, w, BIN_DEPTH],
                [w, ly, BIN_DEPTH],
                [w, ly, BIN_DEPTH],
            ],
            positions=[
                [cx, cy, BIN_FLOOR_Z - w / 2],
                [cx, cy + towards_belt * (ly + w) / 2, wall_z],
                [cx, cy - towards_belt * (ly + w) / 2, wall_z],
                [cx + (lx + w) / 2, cy, wall_z],
                [cx - (lx + w) / 2, cy, wall_z],
            ],
            colors=[BIN_FLOOR_COLOR] + [b.color] * 4,
        )
        GeomPrim(paths=tote, apply_collision_apis=True).apply_physics_materials(material)

        # Stand: 4 legs down to the ground + a top frame under the floor.
        hx, hy = lx / 2 + w - leg / 2, ly / 2 + w - leg / 2
        legs = [f"{b.path}/Stand/Leg_{i}" for i in range(4)]
        Cube(
            paths=legs + [f"{b.path}/Stand/Top"],
            sizes=1.0,
            scales=[[leg, leg, stand_top]] * 4 + [[lx + 2 * w, ly + 2 * w, 0.04]],
            positions=[[cx + sx * hx, cy + sy * hy, stand_top / 2] for sx in (-1, 1) for sy in (-1, 1)]
            + [[cx, cy, stand_top - 0.02]],
            colors=STAND_COLOR,
        )
        GeomPrim(paths=legs + [f"{b.path}/Stand/Top"], apply_collision_apis=True)

    bin_set = BinSet(bins)
    if spawner is not None:
        spawner.recycle_rule = bin_set.recycle_rule
    return bin_set


# ---------------------------------------------------------------------------
# Standalone: conveyor + spawner + cameras + robots + bins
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
    robot_mod.print_layout()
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
    robots = robot_mod.build_robots()

    control_window = None
    if not headless:
        control_window = create_speed_window(conveyor)
        x0 = ROBOT_XS[0]
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[x0 - 4.0, -4.5, 3.4], target=[x0, 0.0, 1.0])

    SimulationManager.set_physics_dt(spawner_mod.PHYSICS_DT)
    spawner = spawner_mod.Spawner(conveyor)
    bins = build_bins(spawner)
    app_utils.play()
    simulation_app.update()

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
    print(bins.summary())
    simulation_app.close()
