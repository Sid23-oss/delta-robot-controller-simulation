"""Cartesian minimum-jerk trajectories with velocity / acceleration limits, mapped to joint references.

A segment is a quintic in time with given boundary positions and velocities and zero
boundary accelerations (rest-to-rest it is the classic minimum-jerk profile). Non-zero
end velocities let the TCP match the belt speed at grasp time.

Duration: the shortest T for which max|v| <= v_max and max|a| <= a_max (checked on a dense
sample, found by bisection; T only increases the margin for rest-to-rest moves).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kinematics import DeltaKinematics


@dataclass
class Quintic:
    t0: float
    T: float
    p0: np.ndarray
    p1: np.ndarray
    v0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v1: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.T = max(float(self.T), 1e-3)
        self.p0, self.p1, self.v0, self.v1 = (np.asarray(a, dtype=float) for a in (self.p0, self.p1, self.v0, self.v1))
        T = self.T
        d = self.p1 - self.p0 - self.v0 * T
        dv = (self.v1 - self.v0) * T
        # p(s) = p0 + v0 T s + c3 s^3 + c4 s^4 + c5 s^5, s = (t - t0) / T, zero boundary accelerations
        self.c = (self.p0, self.v0 * T, 10 * d - 4 * dv, -15 * d + 7 * dv, 6 * d - 3 * dv)

    @property
    def t_end(self) -> float:
        return self.t0 + self.T

    def __call__(self, t: float):
        """(p, v, a, jerk-free flag) at time t. After the end it coasts at v1 (belt tracking)."""
        T = self.T
        s = min(max((t - self.t0) / T, 0.0), 1.0)
        c0, c1, c3, c4, c5 = self.c
        p = c0 + c1 * s + c3 * s**3 + c4 * s**4 + c5 * s**5
        v = (c1 + 3 * c3 * s**2 + 4 * c4 * s**3 + 5 * c5 * s**4) / T
        a = (6 * c3 * s + 12 * c4 * s**2 + 20 * c5 * s**3) / T**2
        if t > self.t_end:
            p = p + self.v1 * (t - self.t_end)
            v = self.v1.copy()
            a = np.zeros(3)
        if t < self.t0:
            v, a = self.v0.copy(), np.zeros(3)
        return p, v, a

    def peaks(self, n: int = 200) -> tuple[float, float]:
        ts = self.t0 + np.linspace(0.0, self.T, n)
        vs = [np.linalg.norm(self(t)[1]) for t in ts]
        acs = [np.linalg.norm(self(t)[2]) for t in ts]
        return max(vs), max(acs)


def plan_segment(t0, p0, p1, v_max: float, a_max: float, v0=(0, 0, 0), v1=(0, 0, 0), t_min: float = 0.05) -> Quintic:
    """Shortest quintic within the Cartesian speed / acceleration limits."""
    p0, p1, v0, v1 = (np.asarray(a, dtype=float) for a in (p0, p1, v0, v1))
    dist = float(np.linalg.norm(p1 - p0))
    # rest-to-rest closed form as the starting guess: v_peak = 1.875 D/T, a_peak = 5.7735 D/T^2
    T = max(t_min, 1.875 * dist / v_max, (5.7735 * dist / a_max) ** 0.5)

    def ok(T):
        v, a = Quintic(t0, T, p0, p1, v0, v1).peaks()
        return v <= v_max * 1.0001 and a <= a_max * 1.0001

    if ok(T):
        lo, hi = t_min, T  # try shorter (only when end velocities make the guess conservative)
        if ok(lo):
            return Quintic(t0, lo, p0, p1, v0, v1)
    else:
        lo, hi = T, T
        while not ok(hi):
            lo, hi = hi, hi * 1.5
            if hi > 60.0:
                raise ValueError("segment cannot satisfy the limits (end velocity above v_max?)")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return Quintic(t0, hi, p0, p1, v0, v1)


class Hold:
    """Constant position (or constant velocity drift for belt tracking)."""

    def __init__(self, t0, p, v=(0, 0, 0)):
        self.t0, self.p, self.v = t0, np.asarray(p, float), np.asarray(v, float)
        self.t_end = t0

    def __call__(self, t):
        return self.p + self.v * (t - self.t0), self.v.copy(), np.zeros(3)


class Chain:
    """Segments back to back (each starts where / when the previous ends)."""

    def __init__(self, segments):
        self.segments = list(segments)
        self.t_end = self.segments[-1].t_end

    def __call__(self, t):
        for seg in self.segments:
            if t <= seg.t_end:
                return seg(t)
        return self.segments[-1](t)


def chain_through(t0, points, v_max, a_max, dwell: float = 0.0) -> Chain:
    """Rest-to-rest min-jerk moves through `points` (world), optional dwell at each point."""
    segs, t = [], t0
    for p0, p1 in zip(points[:-1], points[1:]):
        seg = plan_segment(t, p0, p1, v_max, a_max)
        segs.append(seg)
        t = seg.t_end
        if dwell > 0:
            h = Quintic(t, dwell, p1, p1)
            segs.append(h)
            t = h.t_end
    return Chain(segs)


def joint_reference(kin: DeltaKinematics, base, p_world, v_world, a_world):
    """Cartesian reference (world) -> (q_d, qd_d, qdd_d) or None if out of reach."""
    p = np.asarray(p_world, float) - np.asarray(base, float)
    q = kin.ik(p)
    if q is None:
        return None
    J = kin.jacobian(q, p)
    qd = np.linalg.solve(J, np.asarray(v_world, float))
    qdd = np.linalg.solve(J, np.asarray(a_world, float) - kin.jdot_qdot(q, qd, p))
    return q, qd, qdd
