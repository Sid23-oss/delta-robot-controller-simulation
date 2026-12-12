"""Endless conveyor belt (conveyor only - objects go in a separate file).

The belt is 2 km long, centred on the origin, so its ends are far past the
horizon and it looks endless from anywhere near the work area.

Run on its own (from the project folder):
    .\\project\\scripts\\run.ps1 project\\simulation\\conveyor.py

Use from another script (after creating SimulationApp):
    from conveyor import build_conveyor, create_speed_window
    conveyor = build_conveyor(speed=0.5)
    conveyor.set_speed(1.0)
    print(conveyor.top_z)          # height of the belt surface, for placing objects

Speed can be changed:
  1. CONVEYOR_SPEED below, or conveyor.set_speed(...) in code.
  2. The "Conveyor Control" slider window (create_speed_window).
  3. Stage panel -> /World/Conveyor/ConveyorBeltGraph/ConveyorNode
     -> Property panel -> Inputs -> velocity.
"""

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
CONVEYOR_SPEED = 0.5  # m/s, negative = reverse
CONVEYOR_DIRECTION = [1.0, 0.0, 0.0]  # along the belt (+x)
SPEED_SLIDER_RANGE = (-2.0, 2.0)  # m/s

# Standard industrial sorting/picking conveyor dimensions.
BELT_LENGTH = 2000.0  # m - long enough that the ends are never visible
BELT_WIDTH = 1.0  # m - standard 1000 mm belt
BELT_THICKNESS = 0.1  # m - belt + slider bed
BELT_TOP_HEIGHT = 0.85  # m - standard ergonomic working height of the belt surface
BELT_HEIGHT = BELT_TOP_HEIGHT - BELT_THICKNESS / 2  # m, height of the belt centre above the ground
GROUND_SIZE = 2 * BELT_LENGTH  # m

# Rubber belt surface (spawn rules: static ~0.7, dynamic ~0.6, restitution <= 0.1).
BELT_STATIC_FRICTION = 0.7
BELT_DYNAMIC_FRICTION = 0.6
BELT_RESTITUTION = 0.1

# Side guide rails (skirt boards) just outside the belt edges, so the full width stays usable.
RAIL_HEIGHT = 0.15  # m above the belt surface
RAIL_THICKNESS = 0.02  # m


class Conveyor:
    """Handle to a built conveyor: change speed, read where its surface is."""

    def __init__(self, node_path: str, body_path: str, top_z: float):
        self.node_path = node_path
        self.body_path = body_path
        self.top_z = top_z  # z of the belt's top surface

    def set_speed(self, speed: float) -> None:
        import omni.graph.core as og

        og.Controller.set(og.Controller.attribute(f"{self.node_path}.inputs:velocity"), float(speed))

    def get_speed(self) -> float:
        import omni.graph.core as og

        return float(og.Controller.get(og.Controller.attribute(f"{self.node_path}.inputs:velocity")))


def build_conveyor(
    speed: float = CONVEYOR_SPEED,
    direction=CONVEYOR_DIRECTION,
    root_path: str = "/World/Conveyor",
    add_ground: bool = True,
    add_light: bool = True,
    add_rails: bool = True,
) -> Conveyor:
    """Create the endless belt (plus ground, light and guide rails) on the current stage.

    SimulationApp must already exist before calling this.
    """
    import omni.kit.app

    # The conveyor extension is not loaded by default in the Python app.
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.asset.gen.conveyor", True
    )

    import isaacsim.core.experimental.utils.stage as stage_utils
    import omni.graph.core as og
    from isaacsim.asset.gen.conveyor import create_conveyor_belt
    from isaacsim.core.experimental.materials import PreviewSurfaceMaterial, RigidBodyMaterial
    from isaacsim.core.experimental.objects import Cube, DistantLight, GroundPlane
    from isaacsim.core.experimental.prims import GeomPrim
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    stage = stage_utils.get_current_stage(backend="usd")

    if add_ground:
        GroundPlane("/World/GroundPlane", positions=[0, 0, 0], sizes=GROUND_SIZE)
    if add_light:
        DistantLight("/World/Light").set_intensities(300)

    # Unscaled Xform carries the kinematic rigid body + surface velocity, so the
    # velocity is in real m/s (on a scaled prim the surface velocity gets scaled too).
    body_path = f"{root_path}/BeltBody"
    body = UsdGeom.Xform.Define(stage, body_path)
    body.AddTranslateOp().Set(Gf.Vec3d(0, 0, BELT_HEIGHT))
    body_prim = body.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body_prim).CreateKinematicEnabledAttr(True)
    PhysxSchema.PhysxSurfaceVelocityAPI.Apply(body_prim)

    # Child cube stretched into the belt shape; provides the visual and the collision.
    shape_path = f"{body_path}/Shape"
    belt_shape = Cube(
        paths=shape_path,
        sizes=1.0,
        scales=[BELT_LENGTH, BELT_WIDTH, BELT_THICKNESS],
        translations=[0, 0, 0],
        colors="dimgray",
    )
    # Matte rubber look: no specular hot spot in the inspection cameras.
    belt_look = PreviewSurfaceMaterial(f"{root_path}/BeltLook")
    belt_look.set_input_values("diffuseColor", [0.3, 0.3, 0.3])
    belt_look.set_input_values("roughness", 0.95)
    belt_look.set_input_values("metallic", 0.0)
    belt_shape.apply_visual_materials(belt_look)
    belt_geom = GeomPrim(paths=shape_path, apply_collision_apis=True)
    belt_material = RigidBodyMaterial(
        f"{root_path}/BeltMaterial",
        static_frictions=BELT_STATIC_FRICTION,
        dynamic_frictions=BELT_DYNAMIC_FRICTION,
        restitutions=BELT_RESTITUTION,
    )
    belt_geom.apply_physics_materials(belt_material)

    if add_rails:
        # Static colliders (no rigid body) along both edges, full belt length.
        rail_paths = [f"{root_path}/RailLeft", f"{root_path}/RailRight"]
        rail_y = BELT_WIDTH / 2 + RAIL_THICKNESS / 2
        rail_z = BELT_TOP_HEIGHT + RAIL_HEIGHT / 2 - BELT_THICKNESS / 2  # from belt bed up to rail top
        Cube(
            paths=rail_paths,
            sizes=1.0,
            scales=[[BELT_LENGTH, RAIL_THICKNESS, RAIL_HEIGHT + BELT_THICKNESS]] * 2,
            positions=[[0, rail_y, rail_z], [0, -rail_y, rail_z]],
            colors="goldenrod",
        )
        rails = GeomPrim(paths=rail_paths, apply_collision_apis=True)
        rails.apply_physics_materials(belt_material)

    # Action graph: OnPlaybackTick -> IsaacConveyor node driving the belt.
    node_prim = create_conveyor_belt(stage, body_prim, prim_name="ConveyorBeltGraph")
    node_path = str(node_prim.GetPath())
    graph_path = str(node_prim.GetParent().GetPath())

    # The generated graph feeds velocity from a graph variable; disconnect it so the
    # node's own "velocity" input is the single source of truth (code, slider, Property panel).
    og.Controller.disconnect(f"{graph_path}/read_speed.outputs:value", f"{node_path}.inputs:velocity")
    og.Controller.set(og.Controller.attribute(f"{node_path}.inputs:direction"), list(direction))

    conveyor = Conveyor(node_path, body_path, top_z=BELT_TOP_HEIGHT)
    conveyor.set_speed(speed)
    return conveyor


def create_speed_window(conveyor: Conveyor, slider_range=SPEED_SLIDER_RANGE):
    """Small GUI window with a speed slider. Keep the returned window referenced."""
    import omni.ui as ui

    window = ui.Window("Conveyor Control", width=320, height=110)
    with window.frame:
        with ui.VStack(spacing=6):
            ui.Label("Conveyor speed (m/s)")
            slider = ui.FloatSlider(min=slider_range[0], max=slider_range[1], step=0.05)
            slider.model.set_value(conveyor.get_speed())
            slider.model.add_value_changed_fn(lambda model: conveyor.set_speed(model.get_value_as_float()))
            ui.Button("Stop belt", clicked_fn=lambda: slider.model.set_value(0.0))
    return window


def set_camera_view(eye=(-4.0, -4.0, 2.8), target=(4.0, 0.0, BELT_TOP_HEIGHT)) -> None:
    """Look along the belt so it disappears into the distance."""
    from isaacsim.core.rendering_manager import ViewportManager

    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=list(eye), target=list(target))


if __name__ == "__main__":
    import sys

    headless = "--headless" in sys.argv
    if headless:
        sys.argv.remove("--headless")

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": headless})

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager

    stage_utils.create_new_stage()
    conveyor = build_conveyor()

    control_window = None
    if not headless:
        control_window = create_speed_window(conveyor)
        set_camera_view()

    SimulationManager.set_physics_dt(1.0 / 60.0)
    app_utils.play()
    simulation_app.update()

    max_steps = 120 if headless else None  # headless = quick test run
    step = 0
    while simulation_app.is_running() and (max_steps is None or step < max_steps):
        SimulationManager.step()
        RenderingManager.render()
        simulation_app.update()
        step += 1

    print(f"conveyor ok: speed={conveyor.get_speed():+.2f} m/s, belt top z={conveyor.top_z:.2f} m")
    simulation_app.close()
