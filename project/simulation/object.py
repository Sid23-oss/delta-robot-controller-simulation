"""Object catalog for the conveyor simulation (definition + creation only).

Spawning logic (when/where objects appear) lives in a separate file; this
module only defines the object types and builds one on request.

Conditions (docs/object.txt):
  1. Every object fits on the belt: its footprint fits inside a circle of
     radius MAX_FOOTPRINT_RADIUS (< belt width / 2), so any rotation fits.
  2. Random shapes with different centres of mass (and masses).
  3. Every object type has its own colour.
  4. A fixed catalog of NUM_OBJECT_TYPES (100) types, reproducible via SEED.

Use from another script (after creating SimulationApp):
    from object import OBJECT_TYPES, create_object, random_object_id
    oid = random_object_id()            # unique object id, 1..100
    create_object(oid, "/World/Objects/Obj_0", position=[0, 0, conveyor.top_z + 0.01])

Each object's origin is at the bottom centre of its shape, so position z =
the surface it should rest on.

Run on its own to see all 100 types in a grid:
    .\\project\\scripts\\run.ps1 project\\simulation\\object.py
"""

from __future__ import annotations

import colorsys
import math
import random
from dataclasses import dataclass, field

from conveyor import BELT_WIDTH

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
NUM_OBJECT_TYPES = 100
SEED = 42  # same seed -> same 100 object types every run

MAX_FOOTPRINT_RADIUS = 0.45 * BELT_WIDTH  # m, footprint must fit in this circle
MIN_SIZE = 0.06  # m, smallest dimension of any part
MAX_HEIGHT = 0.5  # m
MASS_RANGE = (0.3, 5.0)  # kg
COM_OFFSET_FRACTION = 0.35  # centre-of-mass offset, as a fraction of the half-extents

SHAPE_KINDS = ["box", "cylinder", "sphere", "capsule", "cone", "l_block", "t_block", "dumbbell"]


@dataclass
class Part:
    """One primitive of an object, in the object's local frame (origin = bottom centre)."""

    prim: str  # "cube" | "cylinder" | "sphere" | "capsule" | "cone"
    offset: tuple[float, float, float]  # centre of the part
    size: tuple[float, float, float] = (0.0, 0.0, 0.0)  # cube only: x, y, z edge lengths
    radius: float = 0.0  # cylinder / sphere / capsule / cone
    height: float = 0.0  # cylinder / capsule (cylindrical section) / cone
    axis: str = "Z"  # long axis of cylinder / capsule / cone: "X" or "Z"

    def half_extents(self) -> tuple[float, float, float]:
        """Half size of the part's axis-aligned bounding box."""
        if self.prim == "cube":
            return (self.size[0] / 2, self.size[1] / 2, self.size[2] / 2)
        if self.prim == "sphere":
            return (self.radius,) * 3
        along = self.height / 2 + (self.radius if self.prim == "capsule" else 0.0)
        if self.axis == "X":
            return (along, self.radius, self.radius)
        return (self.radius, self.radius, along)

    def footprint_radius(self) -> float:
        """Distance from the object's z axis to the farthest point of this part, in xy (conservative)."""
        hx, hy, _ = self.half_extents()
        return math.hypot(self.offset[0], self.offset[1]) + math.hypot(hx, hy)

    def z_extent(self) -> tuple[float, float]:
        half = self.half_extents()[2]
        return self.offset[2] - half, self.offset[2] + half


@dataclass
class ObjectType:
    object_id: int  # unique id, 1..NUM_OBJECT_TYPES
    name: str
    kind: str
    parts: list[Part]
    color: tuple[float, float, float]
    mass: float  # kg
    center_of_mass: tuple[float, float, float]  # local frame, m
    footprint_radius: float = field(init=False)
    height: float = field(init=False)

    def __post_init__(self):
        self.footprint_radius = max(p.footprint_radius() for p in self.parts)
        self.height = max(p.z_extent()[1] for p in self.parts)


# ---------------------------------------------------------------------------
# Catalog generation
# ---------------------------------------------------------------------------
def _parts_for(kind: str, rng: random.Random) -> list[Part]:
    """Random parts for one shape kind, origin at bottom centre (z = 0 is the base)."""
    u = rng.uniform
    if kind == "box":
        sx, sy, sz = u(0.1, 0.6), u(0.1, 0.6), u(MIN_SIZE, MAX_HEIGHT)
        return [Part("cube", (0, 0, sz / 2), size=(sx, sy, sz))]
    if kind == "cylinder":
        r, h = u(0.05, 0.3), u(MIN_SIZE, MAX_HEIGHT)
        return [Part("cylinder", (0, 0, h / 2), radius=r, height=h)]
    if kind == "sphere":
        r = u(0.05, 0.25)
        return [Part("sphere", (0, 0, r), radius=r)]
    if kind == "capsule":
        r, h = u(0.04, 0.15), u(0.05, 0.25)
        return [Part("capsule", (0, 0, h / 2 + r), radius=r, height=h)]
    if kind == "cone":
        r, h = u(0.06, 0.3), u(0.1, MAX_HEIGHT)
        return [Part("cone", (0, 0, h / 2), radius=r, height=h)]
    if kind == "l_block":
        t, a, b, h = u(0.06, 0.15), u(0.25, 0.55), u(0.2, 0.45), u(MIN_SIZE, 0.3)
        # long bar along x, short bar along y at one end -> centred around origin
        return [
            Part("cube", (0, 0, h / 2), size=(a, t, h)),
            Part("cube", (a / 2 - t / 2, (b - t) / 2 + t / 2, h / 2), size=(t, b - t, h)),
        ]
    if kind == "t_block":
        t, a, b, h = u(0.06, 0.15), u(0.25, 0.55), u(0.2, 0.4), u(MIN_SIZE, 0.3)
        return [
            Part("cube", (0, 0, h / 2), size=(a, t, h)),
            Part("cube", (0, -(b - t) / 2 - t / 2, h / 2), size=(t, b - t, h)),
        ]
    if kind == "dumbbell":
        r_end, r_bar, length = u(0.06, 0.15), u(0.02, 0.05), u(0.2, 0.5)
        return [
            Part("sphere", (-length / 2, 0, r_end), radius=r_end),
            Part("sphere", (length / 2, 0, r_end), radius=r_end),
            Part("cylinder", (0, 0, r_end), radius=r_bar, height=length, axis="X"),
        ]
    raise ValueError(f"unknown shape kind {kind!r}")


def _fit_on_belt(parts: list[Part]) -> list[Part]:
    """Uniformly shrink the object if its footprint is too wide for the belt."""
    radius = max(p.footprint_radius() for p in parts)
    if radius <= MAX_FOOTPRINT_RADIUS:
        return parts
    s = MAX_FOOTPRINT_RADIUS / radius * 0.98
    return [
        Part(
            p.prim,
            tuple(c * s for c in p.offset),
            size=tuple(c * s for c in p.size),
            radius=p.radius * s,
            height=p.height * s,
            axis=p.axis,
        )
        for p in parts
    ]


_SHADES = [(0.95, 0.95), (0.55, 0.95), (0.95, 0.6), (0.6, 0.7)]  # (saturation, value) levels


def _distinct_color(i: int) -> tuple[float, float, float]:
    """25 evenly spaced hues x 4 shades = 100 clearly different colours."""
    hue_steps = math.ceil(NUM_OBJECT_TYPES / len(_SHADES))
    hue = ((i * 7) % hue_steps) / hue_steps  # step by 7 so consecutive ids differ a lot in hue
    sat, val = _SHADES[(i // hue_steps) % len(_SHADES)]
    return colorsys.hsv_to_rgb(hue, sat, val)


def _bounds(parts: list[Part]) -> tuple[list[float], list[float]]:
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for p in parts:
        half = p.half_extents()
        for k in range(3):
            lo[k] = min(lo[k], p.offset[k] - half[k])
            hi[k] = max(hi[k], p.offset[k] + half[k])
    return lo, hi


def build_catalog(num_types: int = NUM_OBJECT_TYPES, seed: int = SEED) -> list[ObjectType]:
    rng = random.Random(seed)
    catalog = []
    for i in range(num_types):
        kind = SHAPE_KINDS[i % len(SHAPE_KINDS)] if i < len(SHAPE_KINDS) else rng.choice(SHAPE_KINDS)
        parts = _fit_on_belt(_parts_for(kind, rng))

        # Centre of mass: random point inside the object's bounding box (not just the middle).
        lo, hi = _bounds(parts)
        center = [(lo[k] + hi[k]) / 2 for k in range(3)]
        half = [(hi[k] - lo[k]) / 2 for k in range(3)]
        com = tuple(center[k] + rng.uniform(-1, 1) * COM_OFFSET_FRACTION * half[k] for k in range(3))

        catalog.append(
            ObjectType(
                object_id=i + 1,
                name=f"{kind}_{i + 1:03d}",
                kind=kind,
                parts=parts,
                color=_distinct_color(i),
                mass=round(rng.uniform(*MASS_RANGE), 3),
                center_of_mass=com,
            )
        )
    return catalog


OBJECT_TYPES: list[ObjectType] = build_catalog()


def get_object_type(object_id: int) -> ObjectType:
    """Look up an object type by its unique id (1..NUM_OBJECT_TYPES)."""
    if not 1 <= object_id <= len(OBJECT_TYPES):
        raise ValueError(f"object_id must be 1..{len(OBJECT_TYPES)}, got {object_id}")
    return OBJECT_TYPES[object_id - 1]


def random_object_id(rng: random.Random | None = None) -> int:
    """Uniformly random object id, 1..NUM_OBJECT_TYPES."""
    return (rng or random).randint(1, len(OBJECT_TYPES))


# ---------------------------------------------------------------------------
# Creating an object in the simulation
# ---------------------------------------------------------------------------
def create_object(
    object_id: int,
    prim_path: str,
    position=(0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
    scale: float = 1.0,
) -> str:
    """Create a dynamic rigid body of the given type. Returns the prim path.

    object_id: unique object id, 1..NUM_OBJECT_TYPES.
    position: where the bottom centre of the object goes (world frame, m).
    scale: uniform size factor (e.g. 0.85..1.15 for +-15% jitter); footprint
        radius and height scale by this, mass by scale**3.
    SimulationApp must already exist before calling this.
    """
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, UsdGeom, UsdPhysics

    obj = get_object_type(object_id)
    stage = stage_utils.get_current_stage(backend="usd")

    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*position))
    root.AddRotateZOp().Set(float(yaw_deg))
    root.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    root_prim = root.GetPrim()
    # Self-describing prim: perception code reads these to know what an object is.
    root_prim.SetCustomDataByKey("object_id", int(object_id))
    root_prim.SetCustomDataByKey("object_name", obj.name)
    root_prim.SetCustomDataByKey("object_kind", obj.kind)

    UsdPhysics.RigidBodyAPI.Apply(root_prim)
    mass_api = UsdPhysics.MassAPI.Apply(root_prim)
    mass_api.CreateMassAttr(obj.mass * scale**3)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*obj.center_of_mass))

    color = [Gf.Vec3f(*obj.color)]
    for n, part in enumerate(obj.parts):
        path = f"{prim_path}/part_{n}"
        if part.prim == "cube":
            gprim = UsdGeom.Cube.Define(stage, path)
            gprim.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(gprim)
            xf.AddTranslateOp().Set(Gf.Vec3d(*part.offset))
            xf.AddScaleOp().Set(Gf.Vec3f(*part.size))
        elif part.prim in ("cylinder", "cone"):
            # Faceted mesh + convex-hull collider. PhysX's analytic cylinder/cone
            # ("custom geometry") sinks through the kinematic conveyor belt.
            gprim = _define_convex_mesh(stage, path, part)
            UsdGeom.Xformable(gprim).AddTranslateOp().Set(Gf.Vec3d(*part.offset))
        else:
            if part.prim == "sphere":
                gprim = UsdGeom.Sphere.Define(stage, path)
            elif part.prim == "capsule":
                gprim = UsdGeom.Capsule.Define(stage, path)
                gprim.CreateHeightAttr(part.height)
                gprim.CreateAxisAttr(part.axis)
            else:
                raise ValueError(part.prim)
            gprim.CreateRadiusAttr(part.radius)
            UsdGeom.Xformable(gprim).AddTranslateOp().Set(Gf.Vec3d(*part.offset))
        gprim.CreateDisplayColorAttr(color)
        UsdPhysics.CollisionAPI.Apply(gprim.GetPrim())
        if part.prim in ("cylinder", "cone"):
            UsdPhysics.MeshCollisionAPI.Apply(gprim.GetPrim()).CreateApproximationAttr("convexHull")

    return prim_path


MESH_SEGMENTS = 32  # sides of the faceted cylinder / cone meshes


def _define_convex_mesh(stage, path: str, part: Part):
    """Cylinder or cone as a closed UsdGeom.Mesh centred on the part origin."""
    from pxr import Gf, UsdGeom

    n, r, h = MESH_SEGMENTS, part.radius, part.height
    ring = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    bottom = [(x, y, -h / 2) for x, y in ring]
    if part.prim == "cylinder":
        top = [(x, y, h / 2) for x, y in ring]
        points = bottom + top
        counts = [4] * n + [n, n]
        indices = [i for k in range(n) for i in (k, (k + 1) % n, n + (k + 1) % n, n + k)]
        indices += list(range(n - 1, -1, -1)) + list(range(n, 2 * n))  # bottom cap (down), top cap (up)
    else:  # cone: apex on top
        points = bottom + [(0.0, 0.0, h / 2)]
        counts = [3] * n + [n]
        indices = [i for k in range(n) for i in (k, (k + 1) % n, n)]
        indices += list(range(n - 1, -1, -1))
    if part.axis == "X":  # local z -> x
        points = [(z, y, x) for x, y, z in points]
        indices = [indices[i] for f in _faces(counts) for i in reversed(f)]  # keep outward winding

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def _faces(counts):
    """Index ranges of each face in a flat faceVertexIndices list."""
    start = 0
    for c in counts:
        yield range(start, start + c)
        start += c


# ---------------------------------------------------------------------------
# Standalone: show all object types in a grid on the ground
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    headless = "--headless" in sys.argv
    if headless:
        sys.argv.remove("--headless")

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": headless})

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.experimental.objects import DistantLight, GroundPlane
    from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
    from isaacsim.core.simulation_manager import SimulationManager

    stage_utils.create_new_stage()
    GroundPlane("/World/GroundPlane", positions=[0, 0, 0], sizes=100)
    DistantLight("/World/Light").set_intensities(300)

    cols, spacing = 10, 1.2
    for obj in OBJECT_TYPES:
        row, col = divmod(obj.object_id - 1, cols)
        create_object(obj.object_id, f"/World/Catalog/{obj.name}", position=[col * spacing, row * spacing, 0.0])

    if not headless:
        center = (cols - 1) * spacing / 2
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[center, -8.0, 9.0], target=[center, center, 0.0])

    SimulationManager.set_physics_dt(1.0 / 60.0)
    app_utils.play()
    simulation_app.update()

    max_steps = 120 if headless else None
    step = 0
    while simulation_app.is_running() and (max_steps is None or step < max_steps):
        SimulationManager.step()
        RenderingManager.render()
        simulation_app.update()
        step += 1

    simulation_app.close()
