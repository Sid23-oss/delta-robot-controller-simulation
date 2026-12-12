"""Object location tracking: where is every object now, and inside which boundary?

Only camera 1 measures positions (the robots work downstream, out of its view):

    camera 1 view            robot 1          robot 2          robot 3
  |==== measured ====|---- predicted (dead reckoning on the belt encoder) ---->

  * One Kalman filter per object, state [x, y, b, vy]:
        x' = x + (v_belt + b) * dt     v_belt = belt encoder (conveyor speed), b = slip bias
        y' = y + vy * dt               vy     = sideways drift (normally ~0)
    Measurement = the pick point (top-surface centre) from camera 1 detections.
  * Data association: a detection joins the track of the same class with the
    smallest Mahalanobis distance inside the gate; otherwise it starts a new track.
  * Out of view the covariance keeps growing (slip / drift noise), so every track
    can give its boundary: the object's top-down footprint (from the image) moved
    with the belt and inflated by N_SIGMA standard deviations. "The object is
    somewhere inside this rectangle." The pick planner uses its size to judge the
    risk of missing the object with the cup.
  * The detector's instance name is kept only to measure tracking accuracy; the
    controller never uses it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MEASUREMENT_SIGMA = 0.002  # m, pick point noise per detection
PARTIAL_MEASUREMENT_SIGMA = 0.08  # m, pick point of a partly visible object (gating only)
EXIT_ZONE = 0.6  # m before the end of camera 1's view where cut-off objects never start a track
PROCESS_SIGMA_SLIP = 0.0005  # m/s per sqrt(s): random walk of the belt-slip bias b (rubber belt + encoder)
PROCESS_SIGMA_DRIFT = 0.0005  # m/s per sqrt(s): random walk of the sideways speed
PROCESS_SIGMA_POS = 0.0005  # m per sqrt(s): unmodelled position noise (rolling, settling)
INITIAL_SIGMA_SPEED = 0.02  # m/s, first guess of b and vy
GATE_CHI2 = 13.8  # 99.9 % for 2 dof
GATE_MAX_DISTANCE = 0.25  # m, never associate further than this
N_SIGMA = 3.0  # boundary inflation
MISSING_IN_VIEW_TIMEOUT = 0.8  # s without a detection while still inside camera 1's view -> lost
CONFIRM_HITS = 3  # detections before a track is trusted
DROP_PAST_X = 2.0  # m beyond the last robot: forget the track


@dataclass
class Track:
    track_id: int
    object_id: int  # class (from the classifier)
    name: str
    kind: str
    t: float  # time of the state below
    x: np.ndarray  # [x, y, b, vy]
    P: np.ndarray  # 4x4 covariance
    top_z: float  # m, top surface (pick height)
    height: float  # m, top surface above the belt (= how far the item hangs below the cup)
    yaw_deg: float
    rect_offset: np.ndarray  # (4, 2) footprint corners relative to the pick point
    size: tuple[float, float]  # m, footprint along x, along y
    first_seen: float
    last_seen: float
    hits: int = 1
    pickable: bool = False  # last detection: fully in frame and nothing on top of it
    occluded_by: list[int] = field(default_factory=list)  # track ids lying on top of this one
    status: str = "tracking"  # tracking | claimed | picked | lost | missed | failed
    claimed_by: int | None = None
    truth: str = ""  # detector instance name - evaluation only
    _z_samples: list[float] = field(default_factory=list)

    @property
    def confirmed(self) -> bool:
        return self.hits >= CONFIRM_HITS

    def predict(self, t: float, belt_speed: float) -> tuple[np.ndarray, np.ndarray]:
        """Mean (x, y) and 2x2 covariance at time t (belt speed assumed constant from self.t)."""
        x, P = _propagate(self.x, self.P, t - self.t, belt_speed)
        return x[:2].copy(), P[:2, :2].copy()

    def velocity(self, belt_speed: float) -> np.ndarray:
        return np.array([belt_speed + self.x[2], self.x[3]])

    def boundary(self, t: float, belt_speed: float, n_sigma: float = N_SIGMA) -> np.ndarray:
        """(4, 2) corners of the region the object's footprint is in at time t (n_sigma confidence)."""
        mean, cov = self.predict(t, belt_speed)
        sx, sy = n_sigma * math.sqrt(max(cov[0, 0], 0)), n_sigma * math.sqrt(max(cov[1, 1], 0))
        c = self.rect_offset.mean(axis=0)
        grow = np.sign(self.rect_offset - c) * [sx, sy]
        return mean + self.rect_offset + grow

    def position_sigma(self, t: float, belt_speed: float) -> float:
        _, cov = self.predict(t, belt_speed)
        return math.sqrt(max(np.linalg.eigvalsh(cov).max(), 0.0))


def _propagate(x: np.ndarray, P: np.ndarray, dt: float, belt_speed: float) -> tuple[np.ndarray, np.ndarray]:
    if dt <= 0:
        return x.copy(), P.copy()
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    xn = F @ x
    xn[0] += belt_speed * dt
    q = np.diag([PROCESS_SIGMA_POS**2 * dt, PROCESS_SIGMA_POS**2 * dt,
                 PROCESS_SIGMA_SLIP**2 * dt, PROCESS_SIGMA_DRIFT**2 * dt])
    return xn, F @ P @ F.T + q


class ObjectTracker:
    """Tracks every object camera 1 has seen; call update() every control step."""

    def __init__(self, station, view_x_range: tuple[float, float], forget_x: float):
        self.station = station  # camera.CameraStation of camera 1
        self.view_x = view_x_range  # belt x seen by camera 1
        self.forget_x = forget_x
        self.tracks: dict[int, Track] = {}
        self.finished: list[Track] = []  # dropped tracks (for statistics)
        self._next_id = 1
        self._last_frame = -1
        self.associations = 0
        self.association_errors = 0  # detection joined a track of a different real object

    # ------------------------------------------------------------- per step
    def update(self, now: float, belt_speed: float, frame=None) -> None:
        """Propagate every track to `now`; fold in camera 1's frame if it is new."""
        for tr in self.tracks.values():
            tr.x, tr.P = _propagate(tr.x, tr.P, now - tr.t, belt_speed)
            tr.t = now
        if frame is not None and frame.frame != self._last_frame:
            self._last_frame = frame.frame
            self._ingest(frame, belt_speed)
        self._expire(now)

    def _ingest(self, frame, belt_speed: float) -> None:
        t_img = frame.sim_time
        free = set(self.tracks)
        by_instance = {}
        for det in sorted(frame.detections, key=lambda d: d.instance):
            z = np.array(det.world_xyz[:2])
            # A partly visible object (cut by the frame edge or covered) has a pick point that can
            # jump by centimetres: it may only keep its track alive (loose gate), never move it.
            partial = not det.pickable
            r_sigma = PARTIAL_MEASUREMENT_SIGMA if partial else MEASUREMENT_SIGMA
            best, best_d2 = None, GATE_CHI2
            for tid in free:
                tr = self.tracks[tid]
                if tr.object_id != det.object_id or tr.status not in ("tracking", "claimed"):
                    continue
                mean, cov = tr.predict(t_img, belt_speed)  # back/forward to the image time
                r = z - mean
                if np.linalg.norm(r) > GATE_MAX_DISTANCE:
                    continue
                S = cov + np.eye(2) * r_sigma**2
                d2 = float(r @ np.linalg.solve(S, r))
                if d2 < best_d2:
                    best, best_d2 = tid, d2
            if best is None:
                if partial and det.world_xyz[0] > self.view_x[1] - EXIT_ZONE:
                    continue  # leaving the view: never start a track from a cut-off object
                tr = self._new_track(det, belt_speed)
            else:
                free.discard(best)
                tr = self.tracks[best]
                if partial:
                    tr.last_seen = det.sim_time
                else:
                    self._correct(tr, det, belt_speed)
                self.associations += 1
                if tr.truth and tr.truth != det.instance:
                    self.association_errors += 1
            by_instance[det.instance] = tr
        # Occlusion: detector reports covering objects by instance name of the same frame.
        for det in frame.detections:
            tr = by_instance.get(det.instance)
            if tr is not None:
                tr.occluded_by = [by_instance[o].track_id for o in det.occluded_by if o in by_instance]

    def _rect_offset(self, det) -> np.ndarray:
        u0, v0, u1, v1 = det.bbox_xyxy
        z = det.world_xyz[2]
        corners = [self.station.pixel_to_belt(u, v, z)[:2] for u, v in ((u0, v1), (u1, v1), (u1, v0), (u0, v0))]
        return np.array(corners) - np.array(det.world_xyz[:2])

    def _new_track(self, det, belt_speed: float) -> Track:
        x = np.array([det.world_xyz[0], det.world_xyz[1], 0.0, 0.0])
        # state is kept at the image time; update() brings it to "now" on the next step
        sigma = MEASUREMENT_SIGMA if det.pickable else PARTIAL_MEASUREMENT_SIGMA
        P = np.diag([sigma**2] * 2 + [INITIAL_SIGMA_SPEED**2] * 2)
        tr = Track(self._next_id, det.object_id, det.name, det.kind, det.sim_time, x, P, det.world_xyz[2],
                   det.height_above_belt_m, det.yaw_deg, self._rect_offset(det), tuple(det.size_m),
                   det.sim_time, det.sim_time, pickable=det.pickable, truth=det.instance)
        tr._z_samples.append(det.world_xyz[2])
        self.tracks[tr.track_id] = tr
        self._next_id += 1
        return tr

    def _correct(self, tr: Track, det, belt_speed: float) -> None:
        # Kalman update at the later of (state time, image time). An image older than the state
        # (normally they coincide) is moved forward with the track's own velocity first.
        z = np.array(det.world_xyz[:2], dtype=float)
        if det.sim_time > tr.t:
            tr.x, tr.P = _propagate(tr.x, tr.P, det.sim_time - tr.t, belt_speed)
            tr.t = det.sim_time
        else:
            z = z + tr.velocity(belt_speed) * (tr.t - det.sim_time)
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        S = H @ tr.P @ H.T + np.eye(2) * MEASUREMENT_SIGMA**2
        K = tr.P @ H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (z - H @ tr.x)
        tr.P = (np.eye(4) - K @ H) @ tr.P
        tr.hits += 1
        tr.last_seen = det.sim_time
        tr.pickable = True  # (only fully visible detections get here)
        tr.yaw_deg = det.yaw_deg
        tr._z_samples = (tr._z_samples + [det.world_xyz[2]])[-9:]
        tr.top_z = float(np.median(tr._z_samples))
        tr.height = det.height_above_belt_m
        tr.rect_offset = self._rect_offset(det)
        tr.size = tuple(det.size_m)

    def _expire(self, now: float) -> None:
        for tid, tr in list(self.tracks.items()):
            x = tr.x[0]
            in_view = self.view_x[0] <= x <= self.view_x[1] - 0.05
            if tr.status in ("picked", "failed"):
                self._finish(tid)
            elif in_view and now - tr.last_seen > MISSING_IN_VIEW_TIMEOUT:
                tr.status = "lost"
                self._finish(tid)
            elif x > self.forget_x:
                if tr.status in ("tracking", "claimed"):
                    tr.status = "missed"
                self._finish(tid)

    def _finish(self, tid: int) -> None:
        self.finished.append(self.tracks.pop(tid))
        del self.finished[:-500]

    # ------------------------------------------------------------- queries
    def candidates(self, classes, now: float) -> list[Track]:
        """Confirmed, unclaimed tracks of these classes whose geometry was seen in full."""
        out = []
        for tr in self.tracks.values():
            if tr.object_id in classes and tr.status == "tracking" and tr.confirmed and tr.pickable:
                out.append(tr)
        return out

    def is_covered(self, tr: Track) -> bool:
        """Something still lies on it (a covering track that has not been picked)."""
        return any(o in self.tracks and self.tracks[o].status != "picked" for o in tr.occluded_by)
