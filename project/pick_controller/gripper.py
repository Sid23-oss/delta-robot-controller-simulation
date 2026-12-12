"""Gripper behind an interface. Implementation: Isaac's surface gripper (suction-style attach).

The surface gripper casts from an attachment point at the cup face along the cup axis and,
when closed, locks the first body within max_grip_distance to the tool with a joint. It is
built for attaching at runtime (no physics re-parse, articulation views stay valid), which
makes it the most reliable choice here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

OPEN, CLOSING, CLOSED = 0, 1, 2


class Gripper(ABC):
    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def holding(self) -> str | None:
        """Prim path of the held body, or None."""

    def update(self, dt: float) -> None:
        pass


def author_surface_gripper(stage, tool_link_path: str, tool_length: float, cup_world_pos, max_grip_distance: float) -> str:
    """Create the surface gripper prim + its attachment joint. Must run before play()."""
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        "isaacsim.robot.surface_gripper", True
    )
    from isaacsim.robot.surface_gripper import create_surface_gripper
    from pxr import Gf, Sdf, UsdPhysics
    from usd.schema.isaac import robot_schema

    g = create_surface_gripper(stage, tool_link_path)
    g.GetAttribute(robot_schema.Attributes.COAXIAL_FORCE_LIMIT.name).Set(0.0)  # 0 = unlimited
    g.GetAttribute(robot_schema.Attributes.SHEAR_FORCE_LIMIT.name).Set(0.0)
    g.GetAttribute(robot_schema.Attributes.MAX_GRIP_DISTANCE.name).Set(float(max_grip_distance))
    down = Gf.Quatf(0.0, 1.0, 0.0, 0.0)  # joint +z points out of the cup (down)
    jp = f"{tool_link_path}/SuctionSeal"
    j = UsdPhysics.Joint.Define(stage, jp)
    robot_schema.ApplyAttachmentPointAPI(j.GetPrim())
    j.GetPrim().GetAttribute(robot_schema.Attributes.FORWARD_AXIS.name).Set(UsdPhysics.Tokens.z)
    for axis in ("rotX", "rotY", "rotZ", "transX", "transY", "transZ"):
        lim = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
        lim.CreateLowAttr().Set(1.0)
        lim.CreateHighAttr().Set(-1.0)  # low > high = locked
    j.CreateBody0Rel().SetTargets([tool_link_path])
    j.CreateExcludeFromArticulationAttr(True)
    j.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, -float(tool_length)))
    j.CreateLocalRot0Attr().Set(down)
    j.CreateLocalPos1Attr().Set(Gf.Vec3f(*map(float, cup_world_pos)))
    j.CreateLocalRot1Attr().Set(down)
    g.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name).SetTargets([Sdf.Path(jp)])
    return str(g.GetPrim().GetPath())


class SurfaceGripper(Gripper):
    def __init__(self, gripper_path: str):
        from isaacsim.robot.surface_gripper import GripperView

        self.view = GripperView(paths=[gripper_path])
        self._closed_cmd = False

    def close(self) -> None:
        self._closed_cmd = True
        self.view.apply_gripper_action([1.0], indices=[0])

    def open(self) -> None:
        self._closed_cmd = False
        self.view.apply_gripper_action([-1.0], indices=[0])

    def status(self) -> int:
        return int(self.view.get_surface_gripper_status(indices=[0])[0])

    def holding(self) -> str | None:
        if self.status() != CLOSED:
            return None
        objs = self.view.get_gripped_objects(indices=[0])[0]
        return objs[0] if objs else None
