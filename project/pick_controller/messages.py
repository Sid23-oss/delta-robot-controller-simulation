"""One target interface, two sources.

TargetMsg is the only thing the task layer consumes. Swap the source, nothing downstream changes:
  * ManualSource      - fed by the omni.ui panel (or a test script): push() a target, the
                        controller pops it.
  * PipelineAdapter   - stub for the VisionSense pipeline: converts a detection frame
                        (project/simulation/cmaera_model.py DetectionStore) into TargetMsgs.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field


@dataclass
class TargetMsg:
    pose: tuple[float, float, float, float]  # world x, y, z (pick point = top-surface centre) + yaw (rad)
    timestamp: float  # sim time (s) at which `pose` was valid
    cls: str = "unknown"  # object class
    belt_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s, how the target moves after timestamp
    size: tuple[float, float, float] = (0.1, 0.1, 0.1)  # m, extent x, y, z (for clearance)
    object_id: str = ""  # tracking key (prim path / instance name)
    meta: dict = field(default_factory=dict)

    def position_at(self, t: float):
        x, y, z, _ = self.pose
        vx, vy, vz = self.belt_velocity
        dt = t - self.timestamp
        return (x + vx * dt, y + vy * dt, z + vz * dt)


class TargetSource:
    """Interface: the task layer only ever calls poll()."""

    def poll(self, now: float) -> TargetMsg | None:  # pragma: no cover - interface
        raise NotImplementedError


class ManualSource(TargetSource):
    def __init__(self):
        self._queue: collections.deque[TargetMsg] = collections.deque()

    def push(self, msg: TargetMsg) -> None:
        self._queue.append(msg)

    def clear(self) -> None:
        self._queue.clear()

    def poll(self, now: float) -> TargetMsg | None:
        return self._queue.popleft() if self._queue else None

    def __len__(self) -> int:
        return len(self._queue)


class PipelineAdapter(TargetSource):
    """VisionSense pipeline -> TargetMsg (stub with the real mapping, ready to plug in).

    `store` is anything with targets(camera, now, belt_speed) -> list[dict] like
    cmaera_model.DetectionStore; `belt_speed` is a callable returning m/s along +x.
    """

    def __init__(self, store, camera: int, belt_speed, picked: set | None = None, min_interval: float = 0.05):
        self.store = store
        self.camera = camera
        self.belt_speed = belt_speed
        self.picked = picked if picked is not None else set()
        self.min_interval = min_interval  # s between store queries (detections come at camera rate anyway)
        self._last_poll = -1e9
        self._cooldown: dict[str, float] = {}  # rejected targets: not offered again before this time

    def release(self, msg: TargetMsg, now: float, retry_after: float = 0.5) -> None:
        """The task rejected msg (e.g. not reachable yet): offer it again later."""
        self.picked.discard(msg.object_id)
        self._cooldown[msg.object_id] = now + retry_after

    def poll(self, now: float) -> TargetMsg | None:
        if now - self._last_poll < self.min_interval:
            return None
        self._last_poll = now
        speed = float(self.belt_speed())
        for t in self.store.targets(self.camera, now, speed):
            key = t["instance"]
            if key in self.picked or self._cooldown.get(key, -1e9) > now:
                continue
            x, y, z = t["world_xyz"]
            sx, sy = t["size_m"]
            self.picked.add(key)
            return TargetMsg(pose=(x, y, z, 0.0), timestamp=now, cls=t["name"], belt_velocity=(speed, 0.0, 0.0),
                             size=(sx, sy, 0.1), object_id=key, meta={"object_id": t["object_id"]})
        return None
