"""Pick scenarios for tests and the UI: spawn catalog objects, measure their true pick point,
send a TargetMsg (with simulated perception latency), verify the object ends in the tray.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import harness
from messages import ManualSource, TargetMsg

PERCEPTION_LATENCY = 0.05  # s between measuring a pose and the message reaching the controller


@dataclass
class SpawnedObject:
    path: str
    object_id: int
    name: str
    scale: float
    mass: float


class PickBench:
    """One robot cell + task + object spawner; sequential picks with ground-truth targets."""

    def __init__(self, cfg: dict, controller: str = "ftsmc", seed: int = 0):
        from gripper import SurfaceGripper
        from task import PickTask

        self.cfg = cfg
        self.scene, self.cell = harness.setup(cfg, controller=controller)
        self.gripper = SurfaceGripper(self.scene.gripper_path)
        self.source = ManualSource()
        self.task = PickTask(self.cell, self.gripper, self.source, cfg)
        self.rng = np.random.default_rng(seed)
        self.count = 0
        self.objects: list[SpawnedObject] = []
        harness.run(cfg, 0.3)

    # ------------------------------------------------------------------ objects
    def spawn(self, x: float, y: float, object_id: int | None = None, yaw: float | None = None,
              scale: float | None = None) -> SpawnedObject:
        from object import NUM_OBJECT_TYPES, create_object, get_object_type
        from robot import BELT_TOP_HEIGHT

        oid = int(object_id if object_id is not None else self.rng.integers(1, NUM_OBJECT_TYPES + 1))
        yaw = float(yaw if yaw is not None else self.rng.uniform(0, 360))
        scale = float(scale if scale is not None else self.rng.uniform(0.85, 1.15))
        path = f"/World/PickObjects/Obj_{self.count:03d}"
        self.count += 1
        create_object(oid, path, position=[x, y, BELT_TOP_HEIGHT + 0.005], yaw_deg=yaw, scale=scale)
        o = get_object_type(oid)
        obj = SpawnedObject(path, oid, o.name, scale, o.mass * scale**3)
        self.objects.append(obj)
        return obj

    def pose(self, obj: SpawnedObject):
        from isaacsim.core.experimental.prims import RigidPrim

        pos, quat = RigidPrim(obj.path).get_world_poses()
        return pos.numpy()[0].astype(float), quat.numpy()[0].astype(float)

    def geometry(self, obj: SpawnedObject) -> tuple[np.ndarray, np.ndarray]:
        """(pick point, size) from the true pose. Pick point = centre of a real top face: the highest
        part's top (largest one if parts tie), so an L/T-block never gets a point over its empty corner."""
        from object import get_object_type
        from spawner import quat_wxyz_to_matrix, world_part_points

        pos, quat = self.pose(obj)
        parts = world_part_points(get_object_type(obj.object_id), quat_wxyz_to_matrix(quat), obj.scale, pos)
        allp = np.vstack(parts)
        top = allp[:, 2].max()
        best, best_area = None, -1.0
        for pts in parts:
            if pts[:, 2].max() < top - 0.01:
                continue
            face = pts[pts[:, 2] > pts[:, 2].max() - 0.01]
            area = np.ptp(face[:, 0]) * np.ptp(face[:, 1]) + 1e-9 * len(face)
            if area > best_area:
                best, best_area = face, area
        pick = np.array([best[:, 0].mean(), best[:, 1].mean(), top])
        size = allp.max(axis=0) - allp.min(axis=0)
        return pick, size

    def top_point(self, obj: SpawnedObject) -> np.ndarray:
        return self.geometry(obj)[0]

    def settle(self, obj: SpawnedObject, max_s: float = 6.0, v_tol: float = 0.003, w_tol: float = 0.05,
               hold: float = 0.3) -> bool:
        """Wait until the object rests on the (stopped) belt - |v| < v_tol and |w| < w_tol for `hold`
        seconds (round objects keep rocking slowly); False if it is still moving after max_s."""
        from isaacsim.core.experimental.prims import RigidPrim

        rp = RigidPrim(obj.path)
        t0 = self.cell.t
        still_since = None
        harness.run(self.cfg, 0.3)
        while self.cell.t - t0 < max_s:
            v, w = (a.numpy()[0] for a in rp.get_velocities())
            if np.linalg.norm(v) < v_tol and np.linalg.norm(w) < w_tol:
                still_since = self.cell.t if still_since is None else still_since
                if self.cell.t - still_since >= hold:
                    return True
            else:
                still_since = None
            harness.run(self.cfg, 0.05)
        return False

    def park(self, obj: SpawnedObject) -> None:
        """Move a finished object far away (keeps the tray from filling up)."""
        from isaacsim.core.experimental.prims import RigidPrim

        rp = RigidPrim(obj.path)
        k = self.objects.index(obj) if obj in self.objects else 0
        rp.set_world_poses(positions=[[-50.0 - 1.5 * k, 20.0, 0.5]])
        rp.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

    def in_bin(self, obj: SpawnedObject) -> bool:
        """Object came to rest inside the chute bin beside the belt."""
        b = self.cfg["task"]["bin"]
        x0 = self.cfg["sim"]["robot_x"]
        p, _ = self.pose(obj)
        return bool(abs(p[0] - x0) < b["x_half"] and b["y_far"] < p[1] < b["y_near"]
                    and b["floor"] - 0.05 < p[2] < b["floor"] + b["wall"])

    def set_belt_speed(self, speed: float) -> None:
        from sim_env import set_belt_speed

        set_belt_speed(self.scene, speed)

    # ------------------------------------------------------------------ one pick
    def make_msg(self, obj: SpawnedObject, belt_speed: float) -> TargetMsg:
        p, size = self.geometry(obj)
        return TargetMsg(pose=(*p, 0.0), timestamp=self.cell.t, cls=obj.name, belt_velocity=(belt_speed, 0.0, 0.0),
                         size=tuple(float(v) for v in size), object_id=obj.path, meta={"mass": obj.mass})

    def pick(self, obj: SpawnedObject, belt_speed: float, timeout: float = 12.0) -> dict:
        """Measure, wait the perception latency, hand the message over, run until the task is idle again."""
        msg = self.make_msg(obj, belt_speed)
        harness.run(self.cfg, PERCEPTION_LATENCY)  # message arrives late; its timestamp is the measurement time
        n_before = len(self.task.results)
        accepted, why = self.task.request(msg)
        rec = {"object": obj.name, "object_id": obj.object_id, "mass_kg": round(obj.mass, 3), "accepted": accepted,
               "belt_speed": belt_speed, "reason": why}
        if not accepted:
            rec.update(success=False, in_bin=False)
            return rec
        t0 = self.cell.t
        while self.task.busy and self.cell.t - t0 < timeout:
            harness.run(self.cfg, 0.05)
        res = self.task.results[n_before] if len(self.task.results) > n_before else None
        harness.run(self.cfg, 0.8)  # let a released object land
        landed = self.in_bin(obj)
        rec.update(task_success=bool(res and res.success), reason=(res.reason if res else "no result (timeout)"),
                   cycle_s=round(res.cycle_time, 3) if res else math.nan,
                   grasp_err_mm=round(res.grasp_error_mm, 3) if res else math.nan,
                   in_bin=landed, success=bool(res and res.success and landed))
        return rec
