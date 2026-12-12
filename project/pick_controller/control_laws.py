"""Joint-space torque controllers behind one interface (pure NumPy).

FTSMC: computed torque + fast terminal sliding mode + super-twisting reaching law
    e   = q - q_d
    s   = e_dot + alpha e + beta |e|^gamma sgn(e)                     0 < gamma < 1
    u   = q_ddot_d - alpha e_dot - beta gamma (|e| + eps)^(gamma-1) e_dot - k1 |s|^1/2 sgn(s) + v
    v_dot = -k2 sgn(s)
    tau = M_hat(q) u + C_hat(q, q_dot) q_dot + G_hat(q)          then clipped at the motor limit
  With an exact model the error obeys s_dot = -k1 |s|^1/2 sgn(s) + v + d: a super-twisting
  loop that drives s to 0 in finite time for |d_dot| <= L when k1 = 1.5 sqrt(L), k2 = 1.1 L,
  after which e reaches 0 in the finite time T_s below.
  Handled:
    * chattering         : sgn(s) -> sat(s / phi) with a boundary layer phi sized from the measured
                           noise floor of s (phi = 0 gives the exact discontinuous law). Outside
                           |s| > phi the law is unchanged; inside, k1 |s|^1/2 sgn(s) no longer has
                           infinite gain at s = 0, which is what amplified velocity noise.
    * e = 0 singularity  : (|e| + eps)^(gamma - 1) instead of |e|^(gamma - 1)
    * velocity noise     : the caller passes a low-pass filtered q_dot (VelocityFilter)
    * integrator windup  : |v| <= v_max, and v is frozen while tau is saturated in the
                           direction v would push further (conditional integration)
    * saturation         : tau clipped to +-tau_max per joint

PD baseline: tau = Kp (q_d - q) + Kd (q_dot_d - q_dot) + G_hat(q)   (gravity compensated),
same saturation, same interface.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from dynamics import DeltaDynamics


# ---------------------------------------------------------------------------
# Theory: settling time and gain design
# ---------------------------------------------------------------------------
def ftsm_settling_time(alpha: float, beta: float, gamma: float, e0: float) -> float:
    """Finite time for e to go from e0 to 0 on the sliding surface s = 0.

    s = 0  =>  e_dot = -alpha e - beta |e|^gamma sgn(e), which integrates to
    T_s = 1 / (alpha (1 - gamma)) * ln((alpha |e0|^(1 - gamma) + beta) / beta).
    """
    return math.log((alpha * abs(e0) ** (1.0 - gamma) + beta) / beta) / (alpha * (1.0 - gamma))


def design_sliding_gains(t_settle: float, e0: float, gamma: float, e_cross: float) -> tuple[float, float]:
    """alpha, beta such that T_s(alpha, beta, gamma, e0) = t_settle.

    The second condition fixes where the linear and the terminal term are equal:
    alpha e_cross = beta e_cross^gamma  ->  beta = alpha e_cross^(1 - gamma).
    Below e_cross the terminal term dominates (finite-time, fast near zero); above it
    the linear term does (fast for large errors).
    """
    ratio = e_cross ** (1.0 - gamma)

    def ts(alpha):
        return ftsm_settling_time(alpha, alpha * ratio, gamma, e0)

    lo, hi = 1e-3, 1e5  # ts is monotonically decreasing in alpha
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if ts(mid) > t_settle:
            lo = mid
        else:
            hi = mid
    alpha = hi
    return alpha, alpha * ratio


def supertwisting_gains(L: float, k1_factor: float = 1.5, k2_factor: float = 1.1) -> tuple[float, float]:
    """Levant's rule for |d_dot| <= L (rad/s^3): k1 = 1.5 sqrt(L), k2 = 1.1 L."""
    return k1_factor * math.sqrt(L), k2_factor * L


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class VelocityFilter:
    """First-order low-pass on the measured joint velocity (cut-off in Hz; 0 = pass-through)."""

    def __init__(self, cutoff_hz: float, n: int = 3):
        self.fc = cutoff_hz
        self.y = np.zeros(n)
        self.started = False

    def reset(self, value) -> None:
        self.y = np.asarray(value, dtype=float).copy()
        self.started = True

    def __call__(self, x, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if not self.started or self.fc <= 0:
            self.reset(x)
            return self.y.copy()
        a = dt / (dt + 1.0 / (2.0 * math.pi * self.fc))
        self.y = self.y + a * (x - self.y)
        return self.y.copy()


class KalmanVelocityObserver:
    """Model-based joint state observer (steady-state Kalman filter per joint), the default q_dot filter.

    State per joint x = [q, q_dot, d]: d is the unmodelled acceleration (payload error, friction ...).
        predict:  q += q_dot dt + (a + d) dt^2/2,  q_dot += (a + d) dt,  d += w,   a = model acceleration
                  M^-1 (tau - C q_dot - G) of the torque just applied
        correct:  with the measured q (encoder, sigma_q = quantisation step / sqrt(12)) and the
                  measured q_dot (sigma_qd)
    The disturbance random walk w has sigma = L dt, with L the measured |d_dot| bound - the same
    number the super-twisting gains come from. Because the model prediction is accurate (0.4 %
    torque mismatch), the estimate follows fast motion without the lag of a low-pass filter while
    rejecting most of the velocity noise.
    """

    def __init__(self, dt: float, sigma_q: float, sigma_qd: float, sigma_ddot: float, n: int = 3):
        F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        self.B = np.array([0.5 * dt * dt, dt, 0.0])
        H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        Q = np.diag([0.0, 1e-12, (sigma_ddot * dt) ** 2])
        R = np.diag([max(sigma_q, 1e-12) ** 2, max(sigma_qd, 1e-9) ** 2])
        P = np.eye(3)
        for _ in range(20000):  # discrete Riccati iteration to the steady-state covariance
            Pp = F @ P @ F.T + Q
            K = Pp @ H.T @ np.linalg.inv(H @ Pp @ H.T + R)
            P_new = (np.eye(3) - K @ H) @ Pp
            if np.max(np.abs(P_new - P)) < 1e-18:
                P = P_new
                break
            P = P_new
        self.F, self.H, self.K = F, H, K
        self.x = np.zeros((n, 3))
        self.started = False

    def reset(self, q, qd) -> None:
        self.x[:, 0], self.x[:, 1], self.x[:, 2] = q, qd, 0.0
        self.started = True

    def __call__(self, q_meas, qd_meas, a_model) -> np.ndarray:
        """Update with this step's measurements; a_model = acceleration predicted for the last step."""
        if not self.started:
            self.reset(q_meas, qd_meas)
            return self.x[:, 1].copy()
        xp = self.x @ self.F.T + np.outer(np.asarray(a_model, float), self.B)
        innov = np.column_stack([q_meas, qd_meas]) - xp @ self.H.T
        self.x = xp + innov @ self.K.T
        return self.x[:, 1].copy()

    @property
    def disturbance(self) -> np.ndarray:
        return self.x[:, 2].copy()


@dataclass
class ControlOutput:
    tau: np.ndarray  # saturated torque command (N m)
    tau_raw: np.ndarray  # before saturation
    e: np.ndarray  # q - q_d (rad)
    e_dot: np.ndarray
    s: np.ndarray  # sliding variable (FTSMC) / zeros (PD)
    v: np.ndarray  # super-twisting integral term (FTSMC) / zeros
    saturated: np.ndarray  # bool per joint
    extra: dict = field(default_factory=dict)


class JointController(ABC):
    name = "base"

    def __init__(self, dyn: DeltaDynamics, tau_max):
        self.dyn = dyn
        self.tau_max = np.broadcast_to(np.asarray(tau_max, dtype=float), (3,)).copy()

    def reset(self) -> None:
        pass

    @abstractmethod
    def compute(self, dt: float, q, qd, q_d, qd_d, qdd_d) -> ControlOutput: ...

    def _saturate(self, tau):
        sat = np.abs(tau) > self.tau_max
        return np.clip(tau, -self.tau_max, self.tau_max), sat


# ---------------------------------------------------------------------------
# FTSMC
# ---------------------------------------------------------------------------
@dataclass
class FTSMCGains:
    alpha: float
    beta: float
    gamma: float
    k1: float
    k2: float
    eps: float = 1e-4  # rad, regularises |e|^(gamma-1) at e = 0
    v_max: float = 200.0  # rad/s^2, clamp on the super-twisting integrator
    phi: float = 0.0  # rad/s, boundary layer: sgn(s) -> sat(s/phi) (0 = exact sgn)

    def __post_init__(self):
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must be in (0, 1)")


def sat_sign(s, phi: float):
    """sgn(s) outside the boundary layer |s| > phi, linear inside (phi = 0 -> exact sgn).

    Inside the layer k1 |s|^1/2 sat(s/phi) ~ |s|^3/2 has finite (zero) gain at s = 0, so
    measurement noise near the surface is no longer amplified without bound.
    """
    if phi <= 0.0:
        return np.sign(s)
    return np.clip(s / phi, -1.0, 1.0)


class FTSMC(JointController):
    name = "ftsmc"

    def __init__(self, dyn: DeltaDynamics, tau_max, gains: FTSMCGains):
        super().__init__(dyn, tau_max)
        self.k = gains
        self.v = np.zeros(3)

    def reset(self) -> None:
        self.v[:] = 0.0

    def sliding(self, e, ed) -> np.ndarray:
        k = self.k
        return ed + k.alpha * e + k.beta * np.abs(e) ** k.gamma * np.sign(e)

    def compute(self, dt, q, qd, q_d, qd_d, qdd_d) -> ControlOutput:
        k = self.k
        q, qd = np.asarray(q, float), np.asarray(qd, float)
        e = q - np.asarray(q_d, float)
        ed = qd - np.asarray(qd_d, float)
        s = self.sliding(e, ed)
        ssgn = sat_sign(s, k.phi)
        u = (np.asarray(qdd_d, float)
             - k.alpha * ed
             - k.beta * k.gamma * (np.abs(e) + k.eps) ** (k.gamma - 1.0) * ed
             - k.k1 * np.sqrt(np.abs(s)) * ssgn
             + self.v)
        M, Cqd, G = self.dyn.terms(q, qd)
        tau_raw = M @ u + Cqd + G
        tau, sat = self._saturate(tau_raw)

        # super-twisting integrator with anti-windup: don't integrate further into saturation
        v_dot = -k.k2 * ssgn
        push = np.sign(M @ v_dot)  # direction v_dot moves the torque (M is positive definite, ~diagonal)
        frozen = sat & (np.sign(tau_raw) == push)
        self.v = np.where(frozen, self.v, self.v + v_dot * dt)
        self.v = np.clip(self.v, -k.v_max, k.v_max)
        return ControlOutput(tau, tau_raw, e, ed, s, self.v.copy(), sat, {"u": u, "terms": (M, Cqd, G)})


# ---------------------------------------------------------------------------
# PD baseline
# ---------------------------------------------------------------------------
@dataclass
class PDGains:
    kp: float  # N m / rad
    kd: float  # N m s / rad
    gravity_comp: bool = True


class PD(JointController):
    name = "pd"

    def __init__(self, dyn: DeltaDynamics, tau_max, gains: PDGains):
        super().__init__(dyn, tau_max)
        self.k = gains

    def compute(self, dt, q, qd, q_d, qd_d, qdd_d) -> ControlOutput:
        q, qd = np.asarray(q, float), np.asarray(qd, float)
        e = q - np.asarray(q_d, float)
        ed = qd - np.asarray(qd_d, float)
        tau_raw = -self.k.kp * e - self.k.kd * ed
        terms = self.dyn.terms(q, qd)
        if self.k.gravity_comp:
            tau_raw = tau_raw + terms[2]
        tau, sat = self._saturate(tau_raw)
        z = np.zeros(3)
        return ControlOutput(tau, tau_raw, e, ed, z, z, sat, {"terms": terms})


def make_controller(kind: str, dyn: DeltaDynamics, cfg: dict) -> JointController:
    """kind = 'ftsmc' or 'pd'; cfg = the loaded config.yaml."""
    tau_max = cfg["limits"]["tau_max"]
    if kind == "ftsmc":
        g = cfg["ftsmc"]
        return FTSMC(dyn, tau_max, FTSMCGains(g["alpha"], g["beta"], g["gamma"], g["k1"], g["k2"],
                                              g.get("eps", 1e-4), g.get("v_max", 200.0), g.get("phi", 0.0)))
    if kind == "pd":
        g = cfg["pd"]
        return PD(dyn, tau_max, PDGains(g["kp"], g["kd"], g.get("gravity_comp", True)))
    raise ValueError(f"unknown controller {kind!r}")
