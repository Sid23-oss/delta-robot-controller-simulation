"""Top-down inspection cameras on gantry stands, evenly spaced along the conveyor.

Layout along the belt (belt moves +x):

    feed | settle | [ CAM 1 view ] robot 1 [ CAM 2 view ] robot 2 [ CAM 3 view ] robot 3 | despawn
                  ^ camera 1's view starts just after objects have settled (PICK_ZONE_START)

  * Cameras are CAMERA_SPACING apart. A robot slot sits halfway after every
    camera, so each robot picks what its upstream camera has just seen.
  * Each camera looks straight down; the image's long side runs ALONG the belt
    (flow left -> right in the image), giving a long frame per camera.
  * Height is computed so the tallest object in the catalog, sitting right at
    the belt edge, is still completely inside the frame; at belt level the
    view then covers the belt, both rails and a margin.

Run from the project folder (conveyor + spawner + cameras):
    .\\project\\scripts\\run.ps1 project\\simulation\\camera.py

Use from another script (after build_conveyor):
    from camera import build_camera_stations, print_layout
    stations = build_camera_stations()
    stations[0].intrinsics            # fx, fy, cx, cy, width, height
    stations[0].pixel_to_belt(u, v)   # pixel -> (x, y, z) on the belt surface
    stations[0].robot_x               # where to put the robot for this camera
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from conveyor import BELT_TOP_HEIGHT, BELT_WIDTH, RAIL_THICKNESS
from object import OBJECT_TYPES
from spawner import PICK_ZONE_START, REST_POSES, SCALE_JITTER, rot_x, rot_y, world_part_points

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
NUM_CAMERAS = 3
CAMERA_SPACING = 4.0  # m between cameras (= room for one robot cell in between)

SETTLED_X = PICK_ZONE_START  # objects have stopped tumbling from here on
VIEW_START_GAP = 0.2  # m: camera 1's view starts this far past SETTLED_X

# Lens / sensor: standard machine-vision 2/3" sensor (8.8 x 6.6 mm), 6 mm wide-angle lens, 4:3 image.
SENSOR_LONG_MM = 8.8  # image width  -> along the belt
SENSOR_SHORT_MM = 6.6  # image height -> across the belt
FOCAL_LENGTH_MM = 6.0
RESOLUTION = (1920, 1440)  # (width, height) pixels

EDGE_VIEW_MARGIN = 0.03  # m kept in view beyond each rail, even at the top of the tallest object

# Gantry stand
POST_SIZE = 0.08  # m, square steel posts
POST_VIEW_CLEARANCE = 0.10  # m between the edge of the camera's view (at floor level) and the posts
BEAM_SIZE = 0.08  # m, crossbeam section
HOUSING_SIZE = (0.09, 0.07, 0.06)  # m, camera body under the beam
STAND_COLOR = "slategray"
HOUSING_COLOR = "black"

SHOW_CAMERA_VIEWPORTS = True  # one small preview window per camera (GUI only)
VIEWPORT_RESOLUTION = (480, 360)


# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------
def tallest_object_height() -> float:
    """Highest top above the belt over every object type, resting pose and the max scale jitter."""
    best = 0.0
    for obj in OBJECT_TYPES:
        for ax, ay in REST_POSES[obj.kind]:
            pts = np.vstack(world_part_points(obj, rot_y(ay) @ rot_x(ax), 1.0, (0, 0, 0)))
            best = max(best, float(pts[:, 2].max() - pts[:, 2].min()))
    return best * (1 + SCALE_JITTER)


MAX_OBJECT_HEIGHT = tallest_object_height()  # m above the belt (single layer)
RAIL_OUTER_Y = BELT_WIDTH / 2 + RAIL_THICKNESS

H_FOV = 2 * math.atan(SENSOR_LONG_MM / (2 * FOCAL_LENGTH_MM))  # rad, along the belt
V_FOV = 2 * math.atan(SENSOR_SHORT_MM / (2 * FOCAL_LENGTH_MM))  # rad, across the belt

# At the top of the tallest object, the view must still reach past both rails:
#   (H - h_max) * tan(V_FOV / 2) = RAIL_OUTER_Y + EDGE_VIEW_MARGIN
CAMERA_HEIGHT_ABOVE_BELT = MAX_OBJECT_HEIGHT + (RAIL_OUTER_Y + EDGE_VIEW_MARGIN) / math.tan(V_FOV / 2)
CAMERA_Z = BELT_TOP_HEIGHT + CAMERA_HEIGHT_ABOVE_BELT

COVER_ACROSS = 2 * CAMERA_HEIGHT_ABOVE_BELT * math.tan(V_FOV / 2)  # m seen across, at belt level
COVER_ALONG = 2 * CAMERA_HEIGHT_ABOVE_BELT * math.tan(H_FOV / 2)  # m seen along, at belt level
COVER_ALONG_AT_TOP = 2 * (CAMERA_HEIGHT_ABOVE_BELT - MAX_OBJECT_HEIGHT) * math.tan(H_FOV / 2)
GROUND_SAMPLE_MM = 1000 * COVER_ALONG / RESOLUTION[0]  # mm per pixel on the belt

FIRST_CAMERA_X = SETTLED_X + VIEW_START_GAP + COVER_ALONG / 2
CAMERA_XS = [FIRST_CAMERA_X + i * CAMERA_SPACING for i in range(NUM_CAMERAS)]
ROBOT_XS = [x + CAMERA_SPACING / 2 for x in CAMERA_XS]  # robot after each camera
LAST_ROBOT_CELL_END = ROBOT_XS[-1] + CAMERA_SPACING / 2

# Posts stay out of the picture all the way down to the floor (the view is widest there).
POST_Y = CAMERA_Z * math.tan(V_FOV / 2) + POST_VIEW_CLEARANCE + POST_SIZE / 2
BEAM_Z = CAMERA_Z + HOUSING_SIZE[2] + BEAM_SIZE / 2  # beam sits on top of the housing


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float  # pixels
    fy: float
    cx: float
    cy: float


INTRINSICS = Intrinsics(
    width=RESOLUTION[0],
    height=RESOLUTION[1],
    fx=FOCAL_LENGTH_MM / SENSOR_LONG_MM * RESOLUTION[0],
    fy=FOCAL_LENGTH_MM / SENSOR_SHORT_MM * RESOLUTION[1],
    cx=RESOLUTION[0] / 2,
    cy=RESOLUTION[1] / 2,
)


@dataclass
class CameraStation:
    index: int
    camera_path: str
    position: tuple[float, float, float]  # optical centre, world frame
    robot_x: float  # suggested robot location along the belt (after this camera)
    intrinsics: Intrinsics = INTRINSICS

    # Camera looks straight down, unrotated: image right = world +x (belt flow), image down = world -y.
    def pixel_to_belt(self, u: float, v: float, z: float = BELT_TOP_HEIGHT) -> tuple[float, float, float]:
        """Pixel (u right, v down) -> world point on the horizontal plane at height z."""
        k = self.intrinsics
        depth = self.position[2] - z
        dx = (u - k.cx) / k.fx * depth
        dy = -(v - k.cy) / k.fy * depth
        return (self.position[0] + dx, self.position[1] + dy, z)

    def world_to_pixel(self, x: float, y: float, z: float = BELT_TOP_HEIGHT) -> tuple[float, float] | None:
        """World point -> pixel (u, v), or None if outside the image."""
        k = self.intrinsics
        depth = self.position[2] - z
        if depth <= 0:
            return None
        u = k.cx + (x - self.position[0]) / depth * k.fx
        v = k.cy - (y - self.position[1]) / depth * k.fy
        return (u, v) if 0 <= u < k.width and 0 <= v < k.height else None


def layout_report() -> str:
    lines = [
        "Camera layout",
        f"  lens            : {FOCAL_LENGTH_MM:.0f} mm on {SENSOR_LONG_MM}x{SENSOR_SHORT_MM} mm sensor, "
        f"FOV {math.degrees(H_FOV):.1f} (along) x {math.degrees(V_FOV):.1f} (across) deg, "
        f"{RESOLUTION[0]}x{RESOLUTION[1]} px",
        f"  tallest object  : {MAX_OBJECT_HEIGHT:.3f} m above the belt (all types, all rest poses, +{SCALE_JITTER:.0%} scale)",
        f"  camera height   : {CAMERA_HEIGHT_ABOVE_BELT:.3f} m above belt  (z = {CAMERA_Z:.3f} m)",
        f"  view at belt    : {COVER_ALONG:.2f} m along x {COVER_ACROSS:.2f} m across "
        f"(belt is {BELT_WIDTH} m, rail-to-rail {2 * RAIL_OUTER_Y:.2f} m), {GROUND_SAMPLE_MM:.2f} mm/px",
        f"  view at obj top : {COVER_ALONG_AT_TOP:.2f} m along x {2 * (RAIL_OUTER_Y + EDGE_VIEW_MARGIN):.2f} m across",
        f"  intrinsics      : fx={INTRINSICS.fx:.1f} fy={INTRINSICS.fy:.1f} cx={INTRINSICS.cx:.0f} cy={INTRINSICS.cy:.0f}",
        f"  first camera    : x = {FIRST_CAMERA_X:.2f} m (view starts at {FIRST_CAMERA_X - COVER_ALONG / 2:.2f} m, "
        f"objects settled from {SETTLED_X:.2f} m)",
        f"  spacing         : {CAMERA_SPACING:.2f} m, free belt between views {CAMERA_SPACING - COVER_ALONG:.2f} m per robot",
    ]
    for i, (cx, rx) in enumerate(zip(CAMERA_XS, ROBOT_XS), start=1):
        lines.append(f"  camera {i}: x = {cx:6.2f} m   ->  robot {i}: x = {rx:6.2f} m")
    lines.append(f"  gantry posts at y = +-{POST_Y:.3f} m, crossbeam at z = {BEAM_Z:.3f} m")
    lines.append(f"  last robot cell ends at x = {LAST_ROBOT_CELL_END:.2f} m")
    return "\n".join(lines)


def print_layout() -> None:
    print(layout_report())


# ---------------------------------------------------------------------------
# Building the stands + cameras
# ---------------------------------------------------------------------------
def build_camera_stations(root_path: str = "/World/Cameras", show_viewports: bool = False) -> list[CameraStation]:
    """Create gantry stands + top-down cameras. SimulationApp must already exist."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.experimental.objects import Cube
    from isaacsim.core.experimental.prims import GeomPrim
    from pxr import Gf, Sdf, UsdGeom

    stage = stage_utils.get_current_stage(backend="usd")
    stations = []
    post_height = BEAM_Z + BEAM_SIZE / 2  # from the ground to the top of the beam
    beam_length = 2 * POST_Y + POST_SIZE

    for i, x in enumerate(CAMERA_XS):
        base = f"{root_path}/Station_{i + 1}"

        # Gantry: two posts beside the belt + a crossbeam over it (static colliders).
        frame = [f"{base}/PostLeft", f"{base}/PostRight", f"{base}/Beam"]
        Cube(
            paths=frame,
            sizes=1.0,
            scales=[
                [POST_SIZE, POST_SIZE, post_height],
                [POST_SIZE, POST_SIZE, post_height],
                [BEAM_SIZE, beam_length, BEAM_SIZE],
            ],
            positions=[[x, POST_Y, post_height / 2], [x, -POST_Y, post_height / 2], [x, 0.0, BEAM_Z]],
            colors=STAND_COLOR,
        )
        GeomPrim(paths=frame, apply_collision_apis=True)

        # Camera body hanging under the beam (visual only).
        Cube(
            paths=f"{base}/Housing",
            sizes=1.0,
            scales=list(HOUSING_SIZE),
            positions=[x, 0.0, CAMERA_Z + HOUSING_SIZE[2] / 2],
            colors=HOUSING_COLOR,
        )

        # Stands don't cast shadows: otherwise the beam's shadow lands right under the camera.
        for path in frame + [f"{base}/Housing"]:
            UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path)).CreatePrimvar(
                "doNotCastShadows", Sdf.ValueTypeNames.Bool
            ).Set(True)

        # The camera itself, at the bottom face of the housing, looking straight down.
        # Unrotated USD camera: looks along -Z, image right = +x (belt flow), image up = +y.
        cam_path = f"{base}/Camera"
        cam = UsdGeom.Camera.Define(stage, cam_path)
        UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(x, 0.0, CAMERA_Z))
        cam.CreateFocalLengthAttr(FOCAL_LENGTH_MM)
        cam.CreateHorizontalApertureAttr(SENSOR_LONG_MM)
        cam.CreateVerticalApertureAttr(SENSOR_SHORT_MM)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 20.0))
        cam.CreateProjectionAttr("perspective")

        stations.append(CameraStation(i, cam_path, (x, 0.0, CAMERA_Z), ROBOT_XS[i]))

    if show_viewports:
        from isaacsim.core.rendering_manager import ViewportManager

        for s in stations:
            ViewportManager.create_viewport_window(
                camera=s.camera_path, title=f"Camera {s.index + 1}", resolution=VIEWPORT_RESOLUTION
            )
    return stations


# ---------------------------------------------------------------------------
# Standalone: conveyor + spawner + cameras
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

    print_layout()

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": headless})

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
    from isaacsim.core.simulation_manager import SimulationManager

    import spawner as spawner_mod
    from conveyor import build_conveyor, create_speed_window

    if LAST_ROBOT_CELL_END > spawner_mod.DESPAWN_X:
        print(f"WARNING: last robot cell ends at x={LAST_ROBOT_CELL_END:.2f} m but objects are "
              f"recycled at spawner.DESPAWN_X={spawner_mod.DESPAWN_X:.2f} m - raise DESPAWN_X.")

    stage_utils.create_new_stage()
    conveyor = build_conveyor()
    stations = build_camera_stations(show_viewports=SHOW_CAMERA_VIEWPORTS and not headless)

    control_window = None
    if not headless:
        control_window = create_speed_window(conveyor)
        mid = (CAMERA_XS[0] + CAMERA_XS[-1]) / 2
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[mid - 8.0, -7.0, 4.5], target=[mid, 0.0, 1.0])

    SimulationManager.set_physics_dt(spawner_mod.PHYSICS_DT)
    app_utils.play()
    simulation_app.update()

    spawner = spawner_mod.Spawner(conveyor)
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
    simulation_app.close()
