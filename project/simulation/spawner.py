"""Batch spawner for the conveyor (rules: docs/2.spawining.txt).

Run from the project folder:
    .\\project\\scripts\\run.ps1 project\\simulation\\spawner.py

Belt speed is yours to control (slider window / Property panel / code). Spawning
is driven by belt *distance*, not wall time: a new batch is placed once the belt
has carried the previous one BATCH_LENGTH + MIN_BATCH_GAP + random extra metres
away from the feed zone. That keeps batches from merging at any speed, and
pauses spawning automatically when the belt is stopped or reversed.

Pipeline per batch:
  1. Plan the layout in Python (no physics): weighted-random object ids,
     per-kind resting pose, random yaw, +-15% scale (7 sizes), fit check inside the belt
     edges, top-down overlap check (every object <= MAX_OVERLAP), objects that
     overlap a footprint go on a higher layer (never interpenetrating).
  2. Spawn it (lower layers first), reusing pooled prims where possible.
  3. When the batch reaches the pick zone, measure the real top-down overlap
     from the settled poses and log VALID / INVALID.
  4. Recycle objects past the despawn line, off the belt sides, or fallen.
Everything is logged by logger.py into project/logs/.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# logger.py lives in <project root>/utils/logger
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils" / "logger"))

from conveyor import BELT_TOP_HEIGHT, BELT_WIDTH
from logger import SpawnLogger, SpawnRecord
from object import NUM_OBJECT_TYPES, ObjectType, Part, get_object_type

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
SEED = 1234  # master seed; batch seed = SEED + batch_index

# Zones along the belt (belt moves +x). Belt speed itself is controlled manually.
FEED_X = 0.0  # start of the spawn (feed) zone
BATCH_LENGTH = 1.0  # m, spawn zone is x in [FEED_X, FEED_X + BATCH_LENGTH] (square with the 1 m belt)
MIN_BATCH_GAP = 0.05  # m of empty belt between consecutive batches
EXTRA_GAP_RANGE = (0.0, 0.15)  # m, random extra gap on top (the "random extra delay")
NOMINAL_MAX_SPEED = 2.0  # m/s, top of the slider; used to place the pick zone
SETTLE_TIME = 2.0  # s for objects to stop tumbling after landing
PICK_ZONE_START = FEED_X + BATCH_LENGTH + NOMINAL_MAX_SPEED * SETTLE_TIME  # 5.5 m
PICK_ZONE_LENGTH = 2.0  # m
DESPAWN_X = 22.0  # m, past here objects are recycled; must be beyond the last robot cell (camera.py checks)
DESPAWN_BACK_X = FEED_X - 2.0  # if the belt is reversed
DESPAWN_SIDE_MARGIN = 0.1  # m beyond the belt edge
DESPAWN_FALL = 0.1  # m below the belt surface
OFF_BELT_TOLERANCE = 0.02  # m; validation flags objects beyond the belt edge / below its surface by more

# Batch layout
OBJECTS_PER_BATCH = (1, 4)  # target count, random in this range (inclusive), new draw every batch
EDGE_MARGIN = 0.03  # m, footprints stay inside [-W/2 + margin, W/2 - margin]
MAX_OVERLAP = 0.30  # fraction of an object's top-down footprint
MAX_LAYERS = 2
CLEARANCE = 0.01  # m gap above whatever an object is placed on
DROP_HEIGHT = 0.03  # m extra drop for objects on upper layers
MAX_SAMPLE_TRIES = 300  # attempts per batch before accepting a smaller batch
SCALE_JITTER = 0.15  # +-15 %
SCALE_LEVELS = 7  # discrete sizes in [1 - JITTER, 1 + JITTER]: pooled objects are reused at their own size,
# never rescaled - rescaling a convex-mesh collider mid-run rebuilds it and invalidates every physics view
MAX_ACTIVE = 90  # skip a spawn if it would exceed this many objects on the belt

# Class mix: weighted random with a realistic imbalance (a few common classes,
# a long tail of rare ones). Zipf-like weights over a seeded shuffle of the ids.
CLASS_IMBALANCE = 0.8  # 0 = uniform, larger = more imbalanced

# Resting poses per shape kind: rotation about X / Y (deg) applied before yaw.
REST_POSES = {
    "box": [(0, 0), (90, 0), (0, 90)],  # lies flat on any face
    "cylinder": [(0, 0), (90, 0)],  # standing or lying on its side
    "sphere": [(0, 0)],
    "capsule": [(90, 0)],  # lies on its side
    "cone": [(0, 0)],  # stands on its base
    "l_block": [(0, 0)],
    "t_block": [(0, 0)],
    "dumbbell": [(0, 0)],  # bar already horizontal
}

PHYSICS_DT = 1.0 / 120.0
GRID_CELL = 0.01  # m, resolution of the top-down overlap masks
POOL_PARK_X, POOL_PARK_Z, POOL_PARK_SPACING = -100.0, 20.0, 1.5  # recycled objects wait here (gravity off, hidden)


# ---------------------------------------------------------------------------
# Geometry: per-type sample points, poses, top-down footprints
# ---------------------------------------------------------------------------
def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _circle(n: int) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def _part_points(p: Part) -> np.ndarray:
    """Points on the convex hull of one part (object frame, unscaled)."""
    o = np.asarray(p.offset, dtype=float)
    if p.prim == "cube":
        h = np.asarray(p.size) / 2
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        return o + corners * h
    if p.prim == "sphere":
        return o + _fibonacci_sphere(64) * p.radius
    c = _circle(24) * p.radius
    if p.prim in ("cylinder", "capsule"):
        half = p.height / 2
        ends = [np.column_stack([c, np.full(len(c), s * half)]) for s in (-1, 1)]
        pts = np.vstack(ends)
        if p.prim == "capsule":
            caps = [_fibonacci_sphere(48) * p.radius + [0, 0, s * half] for s in (-1, 1)]
            pts = np.vstack([pts, *caps])
    elif p.prim == "cone":
        base = np.column_stack([c, np.full(len(c), -p.height / 2)])
        pts = np.vstack([base, [0, 0, p.height / 2]])
    else:
        raise ValueError(p.prim)
    if p.axis == "X":  # local z -> x
        pts = pts[:, [2, 1, 0]]
    return o + pts


_POINT_CACHE: dict[int, list[np.ndarray]] = {}


def part_points(obj: ObjectType) -> list[np.ndarray]:
    if obj.object_id not in _POINT_CACHE:
        _POINT_CACHE[obj.object_id] = [_part_points(p) for p in obj.parts]
    return _POINT_CACHE[obj.object_id]


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def matrix_to_quat_wxyz(r: np.ndarray) -> list[float]:
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    return [w, x, y, z]


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain; returns CCW hull vertices."""
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def world_part_points(obj: ObjectType, rot: np.ndarray, scale: float, origin) -> list[np.ndarray]:
    return [(pts * scale) @ rot.T + np.asarray(origin) for pts in part_points(obj)]


def footprint_hulls(parts_world: list[np.ndarray]) -> list[np.ndarray]:
    """Top-down footprint = union of the convex hulls of each part's projection."""
    return [convex_hull_2d(p[:, :2]) for p in parts_world]


class Grid:
    """Top-down occupancy grid used to measure footprint overlap."""

    def __init__(self, x0, x1, y0, y1, cell=GRID_CELL):
        self.x0, self.y0, self.cell = x0, y0, cell
        self.nx, self.ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
        self.cx = x0 + (np.arange(self.nx) + 0.5) * cell
        self.cy = y0 + (np.arange(self.ny) + 0.5) * cell

    def rasterize(self, hulls: list[np.ndarray]) -> np.ndarray:
        mask = np.zeros((self.nx, self.ny), dtype=bool)
        for h in hulls:
            if len(h) < 3:
                continue
            i0 = max(0, int((h[:, 0].min() - self.x0) / self.cell))
            i1 = min(self.nx, int((h[:, 0].max() - self.x0) / self.cell) + 1)
            j0 = max(0, int((h[:, 1].min() - self.y0) / self.cell))
            j1 = min(self.ny, int((h[:, 1].max() - self.y0) / self.cell) + 1)
            if i0 >= i1 or j0 >= j1:
                continue
            X, Y = np.meshgrid(self.cx[i0:i1], self.cy[j0:j1], indexing="ij")
            inside = np.ones(X.shape, dtype=bool)
            for k in range(len(h)):
                (ax, ay), (bx, by) = h[k], h[(k + 1) % len(h)]
                inside &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) >= 0
            mask[i0:i1, j0:j1] |= inside
        return mask


def overlaps(masks: list[np.ndarray]) -> list[float]:
    """overlap_i = area(mask_i & union(others)) / area(mask_i)."""
    if not masks:
        return []
    count = np.sum(masks, axis=0)
    result = []
    for m in masks:
        area = m.sum()
        result.append(float((m & (count - m > 0)).sum() / area) if area else 0.0)
    return result


# ---------------------------------------------------------------------------
# Batch planning (pure Python, no physics)
# ---------------------------------------------------------------------------
@dataclass
class Placement:
    object_id: int
    scale: float
    yaw_deg: float
    rest_pose: tuple[int, int]
    rotation: np.ndarray
    position: np.ndarray  # world position of the object origin
    layer: int
    top_z: float
    mask: np.ndarray = field(repr=False)
    planned_overlap: float = 0.0


def class_weights(seed: int = SEED, imbalance: float = CLASS_IMBALANCE) -> list[float]:
    order = list(range(1, NUM_OBJECT_TYPES + 1))
    random.Random(seed).shuffle(order)
    w = [0.0] * NUM_OBJECT_TYPES
    for rank, oid in enumerate(order, start=1):
        w[oid - 1] = 1.0 / rank**imbalance
    total = sum(w)
    return [x / total for x in w]


def plan_batch(rng: random.Random, weights: list[float], max_objects: int) -> tuple[list[Placement], int]:
    """Sample a batch layout satisfying fit + overlap + layer rules. Returns (placements, tries used)."""
    grid = Grid(FEED_X, FEED_X + BATCH_LENGTH, -BELT_WIDTH / 2, BELT_WIDTH / 2)
    y_lo, y_hi = -BELT_WIDTH / 2 + EDGE_MARGIN, BELT_WIDTH / 2 - EDGE_MARGIN
    target = min(rng.randint(*OBJECTS_PER_BATCH), max_objects)
    ids = list(range(1, NUM_OBJECT_TYPES + 1))
    placed: list[Placement] = []
    tries = 0

    while len(placed) < target and tries < MAX_SAMPLE_TRIES:
        tries += 1
        oid = rng.choices(ids, weights=weights)[0]
        obj = get_object_type(oid)
        scale = 1 + SCALE_JITTER * (2 * rng.randrange(SCALE_LEVELS) / (SCALE_LEVELS - 1) - 1)
        yaw = rng.uniform(0, 360)
        pose = rng.choice(REST_POSES[obj.kind])
        rot = rot_z(yaw) @ rot_y(pose[1]) @ rot_x(pose[0])

        # Footprint/extent at the origin, then pick a position that fits the zone.
        local = world_part_points(obj, rot, scale, (0, 0, 0))
        allpts = np.vstack(local)
        (xmin, ymin, zmin), (xmax, ymax, zmax) = allpts.min(axis=0), allpts.max(axis=0)
        x_range = (FEED_X - xmin, FEED_X + BATCH_LENGTH - xmax)
        y_range = (y_lo - ymin, y_hi - ymax)
        if x_range[0] > x_range[1] or y_range[0] > y_range[1]:
            continue  # fit check failed for this pose -> resample
        x, y = rng.uniform(*x_range), rng.uniform(*y_range)

        hulls = [h + [x, y] for h in footprint_hulls(local)]
        mask = grid.rasterize(hulls)

        # Overlap rule: neither the new object nor any existing one may exceed MAX_OVERLAP.
        ov = overlaps([p.mask for p in placed] + [mask])
        if max(ov) > MAX_OVERLAP:
            continue

        # Layering: sit above every object whose footprint this one touches.
        below = [p for p in placed if (p.mask & mask).any()]
        layer = 1 + max((p.layer for p in below), default=-1)
        if layer >= MAX_LAYERS:
            continue
        support = max((p.top_z for p in below), default=BELT_TOP_HEIGHT)
        bottom = support + CLEARANCE + (DROP_HEIGHT if layer > 0 else 0.0)
        z = bottom - zmin
        placed.append(Placement(oid, scale, yaw, pose, rot, np.array([x, y, z]), layer, z + zmax, mask))

    for p, o in zip(placed, overlaps([p.mask for p in placed])):
        p.planned_overlap = o
    placed.sort(key=lambda p: p.layer)  # spawn lower layers first
    return placed, tries


# ---------------------------------------------------------------------------
# Simulation side: pool, spawning, validation, recycling
# ---------------------------------------------------------------------------
@dataclass
class Instance:
    name: str
    path: str
    object_id: int
    index: int  # index in the pool's RigidPrim view
    active: bool = False
    batch_id: int = -1
    scale: float = 1.0


class ObjectPool:
    """Reuses object prims instead of creating/deleting them for every spawn."""

    def __init__(self, root="/World/Objects"):
        self.root = root
        self.instances: list[Instance] = []
        self.view = None
        self._dirty = False

    def acquire(self, object_id: int, scale: float) -> Instance | None:
        for inst in self.instances:
            if not inst.active and inst.object_id == object_id and abs(inst.scale - scale) < 1e-9:
                return inst
        return None

    def create(self, object_id: int, placement: Placement) -> Instance:
        from object import create_object

        name = f"Obj_{len(self.instances):04d}"
        path = f"{self.root}/{name}"
        create_object(object_id, path, position=placement.position.tolist(), yaw_deg=0.0, scale=placement.scale)
        _set_orientation_op(path, placement.rotation)
        inst = Instance(name, path, object_id, len(self.instances), active=True, scale=placement.scale)
        self.instances.append(inst)
        self._dirty = True
        return inst

    def refresh_view(self):
        if self._dirty or self.view is None:
            from isaacsim.core.experimental.prims import RigidPrim

            self.view = RigidPrim(paths=[i.path for i in self.instances]) if self.instances else None
            self._dirty = False

    def active(self) -> list[Instance]:
        return [i for i in self.instances if i.active]


def _set_orientation_op(path: str, rot: np.ndarray) -> None:
    """Replace the yaw-only rotateZ op from create_object with a full orientation."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, UsdGeom

    prim = stage_utils.get_current_stage(backend="usd").GetPrimAtPath(path)
    xf = UsdGeom.Xformable(prim)
    w, x, y, z = matrix_to_quat_wxyz(rot)
    ops = xf.GetOrderedXformOps()
    translate = ops[0].Get()
    scale = ops[-1].Get()
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(translate)
    xf.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
    xf.AddScaleOp().Set(scale)


def _set_visible(path: str, visible: bool) -> None:
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import UsdGeom

    img = UsdGeom.Imageable(stage_utils.get_current_stage(backend="usd").GetPrimAtPath(path))
    img.MakeVisible() if visible else img.MakeInvisible()


class Spawner:
    def __init__(self, conveyor, seed: int = SEED):
        self.conveyor = conveyor
        self.seed = seed
        self.weights = class_weights(seed)
        self.pool = ObjectPool()
        self.log = SpawnLogger(
            seed=seed,
            max_overlap=MAX_OVERLAP,
            num_object_types=NUM_OBJECT_TYPES,
            describe=lambda oid: (get_object_type(oid).name, get_object_type(oid).kind),
        )
        self.batch_index = 0
        self.distance_since_spawn = math.inf  # spawn the first batch immediately
        self.next_gap = 0.0
        self.pending_validation: dict[int, list[Instance]] = {}
        # Optional override for recycling, called for every active object each step:
        #   rule(inst, (x, y, z), reason or None, sim_time) -> final reason, or None to keep it.
        # bins.py uses it so objects carried to / sitting in a bin are not recycled as "off the belt".
        self.recycle_rule = None
        self.log.log_config(
            seed=seed, physics_dt=PHYSICS_DT, belt_width=BELT_WIDTH, belt_top=BELT_TOP_HEIGHT,
            feed_x=FEED_X, batch_length=BATCH_LENGTH, min_batch_gap=MIN_BATCH_GAP,
            extra_gap_range=EXTRA_GAP_RANGE, objects_per_batch=OBJECTS_PER_BATCH, max_overlap=MAX_OVERLAP,
            max_layers=MAX_LAYERS, edge_margin=EDGE_MARGIN, scale_jitter=SCALE_JITTER, max_active=MAX_ACTIVE,
            pick_zone=(PICK_ZONE_START, PICK_ZONE_START + PICK_ZONE_LENGTH), despawn_x=DESPAWN_X,
            class_imbalance=CLASS_IMBALANCE,
            top5_classes=sorted(range(1, NUM_OBJECT_TYPES + 1), key=lambda i: -self.weights[i - 1])[:5],
        )

    # ---------------------------------------------------------------- spawning
    def spawn_batch(self, sim_time: float) -> None:
        free = MAX_ACTIVE - len(self.pool.active())
        if free <= 0:
            self.log.log_skip(sim_time, f"MAX_ACTIVE={MAX_ACTIVE} reached")
            self.distance_since_spawn = 0.0
            self.next_gap = MIN_BATCH_GAP  # try again after a little more belt travel
            return

        batch_id = self.batch_index
        batch_seed = self.seed + batch_id
        rng = random.Random(batch_seed)
        placements, tries = plan_batch(rng, self.weights, max_objects=free)
        self.batch_index += 1

        records, members = [], []
        reused = []
        for p in placements:
            inst = self.pool.acquire(p.object_id, p.scale)
            if inst is None:
                inst = self.pool.create(p.object_id, p)
            else:
                inst.active = True
                _set_visible(inst.path, True)
                reused.append((inst, p))
            inst.batch_id = batch_id
            members.append(inst)
            records.append(SpawnRecord(inst.name, p.object_id, p.scale, p.yaw_deg, p.layer,
                                       p.planned_overlap, tuple(float(v) for v in p.position)))

        self.pool.refresh_view()
        if reused:  # teleport pooled bodies into place, at rest, gravity back on
            idx = [i.index for i, _ in reused]
            v = self.pool.view
            v.set_world_poses(
                positions=[p.position.tolist() for _, p in reused],
                orientations=[matrix_to_quat_wxyz(p.rotation) for _, p in reused],
                indices=idx,
            )
            v.set_velocities(np.zeros((len(idx), 3)), np.zeros((len(idx), 3)), indices=idx)
            v.set_enabled_gravities(True, indices=idx)

        self.log.log_batch(batch_id, sim_time, records, batch_seed=batch_seed)
        if len(placements) < OBJECTS_PER_BATCH[0]:
            self.log.log_skip(sim_time, f"batch {batch_id}: only {len(placements)} objects fit after {tries} tries")
        self.pending_validation[batch_id] = members
        self.distance_since_spawn = 0.0
        self.next_gap = BATCH_LENGTH + MIN_BATCH_GAP + rng.uniform(*EXTRA_GAP_RANGE)

    # ---------------------------------------------------------------- per step
    def update(self, sim_time: float, dt: float) -> None:
        self.distance_since_spawn += self.conveyor.get_speed() * dt
        if self.distance_since_spawn >= self.next_gap and self._feed_zone_clear():
            self.spawn_batch(sim_time)
        self._validate_batches(sim_time)
        self._recycle(sim_time)

    def _poses(self):
        if self.pool.view is None:
            return None, None
        pos, quat = self.pool.view.get_world_poses()
        return pos.numpy(), quat.numpy()

    def _feed_zone_clear(self) -> bool:
        pos, _ = self._poses()
        if pos is None:
            return True
        xs = [pos[i.index][0] for i in self.pool.active()]
        return not any(FEED_X - 0.2 < x < FEED_X + BATCH_LENGTH + MIN_BATCH_GAP for x in xs)

    def _validate_batches(self, sim_time: float) -> None:
        """Once a batch is in the pick zone, measure real top-down overlap from settled poses."""
        pos, quat = self._poses()
        if pos is None:
            return
        for batch_id, members in list(self.pending_validation.items()):
            live = [m for m in members if m.active and m.batch_id == batch_id]
            if not live:
                del self.pending_validation[batch_id]
                continue
            xs = [pos[m.index][0] for m in live]
            if float(np.mean(xs)) < PICK_ZONE_START + BATCH_LENGTH / 2:
                continue
            grid = Grid(min(xs) - 1.0, max(xs) + 1.0, -BELT_WIDTH / 2 - 0.3, BELT_WIDTH / 2 + 0.3)
            masks, off_belt = [], []
            for m in live:
                rot = quat_wxyz_to_matrix(quat[m.index])
                pts = world_part_points(get_object_type(m.object_id), rot, m.scale, pos[m.index])
                masks.append(grid.rasterize(footprint_hulls(pts)))
                allpts = np.vstack(pts)
                y_out = np.abs(allpts[:, 1]).max() - BELT_WIDTH / 2
                z_low = BELT_TOP_HEIGHT - allpts[:, 2].min()
                if y_out > OFF_BELT_TOLERANCE:
                    off_belt.append(f"{m.name}(over edge {100 * y_out:.0f}cm)")
                elif z_low > OFF_BELT_TOLERANCE:
                    off_belt.append(f"{m.name}(below belt {100 * z_low:.0f}cm)")
            measured = dict(zip((m.name for m in live), overlaps(masks)))
            self.log.log_validation(batch_id, sim_time, measured, off_belt=off_belt)
            del self.pending_validation[batch_id]

    def _recycle(self, sim_time: float) -> None:
        pos, _ = self._poses()
        if pos is None:
            return
        done = []
        for inst in self.pool.active():
            x, y, z = pos[inst.index]
            reason = None
            if x > DESPAWN_X:
                reason = "past despawn line"
            elif x < DESPAWN_BACK_X:
                reason = "carried backwards past the feed"
            elif abs(y) > BELT_WIDTH / 2 + DESPAWN_SIDE_MARGIN:
                reason = "off the belt side"
            elif z < BELT_TOP_HEIGHT - DESPAWN_FALL:
                reason = "fell off the belt"
            if self.recycle_rule is not None:
                reason = self.recycle_rule(inst, (x, y, z), reason, sim_time)
            if reason:
                self.log.log_despawn(inst.name, inst.object_id, sim_time, reason)
                inst.active = False
                done.append(inst.index)
                _set_visible(inst.path, False)
        if done:
            # Park: each body gets its own spot far from the belt, at rest with gravity off.
            v = self.pool.view
            v.set_enabled_gravities(False, indices=done)
            v.set_velocities(np.zeros((len(done), 3)), np.zeros((len(done), 3)), indices=done)
            v.set_world_poses(
                positions=[[POOL_PARK_X - POOL_PARK_SPACING * i, 0.0, POOL_PARK_Z] for i in done],
                orientations=[[1.0, 0.0, 0.0, 0.0]] * len(done),
                indices=done,
            )

    def close(self) -> None:
        self.log.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    headless = "--headless" in sys.argv
    if headless:
        sys.argv.remove("--headless")
    run_seconds = None  # GUI: run until the window is closed
    for a in list(sys.argv):
        if a.startswith("--seconds="):
            run_seconds = float(a.split("=", 1)[1])
            sys.argv.remove(a)
    if headless and run_seconds is None:
        run_seconds = 30.0

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": headless})

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager

    from conveyor import build_conveyor, create_speed_window, set_camera_view

    stage_utils.create_new_stage()
    conveyor = build_conveyor()
    control_window = None
    if not headless:
        control_window = create_speed_window(conveyor)
        set_camera_view()

    SimulationManager.set_physics_dt(PHYSICS_DT)
    app_utils.play()
    simulation_app.update()

    spawner = Spawner(conveyor)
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
        spawner.close()  # before simulation_app.close(), which may exit the process
    print(f"spawner done: batches={spawner.log.batches} spawned={sum(spawner.log.spawned.values())} "
          f"active={len(spawner.pool.active())} pool={len(spawner.pool.instances)} invalid={spawner.log.invalid_batches}")
    simulation_app.close()
