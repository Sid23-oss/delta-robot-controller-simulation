"""Closed-form kinematics of the 3-DOF delta robot (pure NumPy, no Isaac imports).

Frame: robot base frame, origin on the motor-axis plane at the robot centre, axes
parallel to the world, z up. Position p is the TCP (suction cup face); the platform
only translates, so the platform centre is p + (0, 0, tool_length).

Joint angle theta_i = upper arm angle below the horizontal (+ = arm down), the same
convention as the motor joints of the simulated robot (project/simulation/robot.py).

    elbow     E_i = R u_i + L (cos(theta_i) u_i - sin(theta_i) z)
    platform  P_i = p + (0, 0, tool) + r u_i
    loop      |P_i - E_i| = l                      (one constraint per arm)

Differentiating the loop constraint gives  A p_dot = B theta_dot  with
    A rows a_i = (P_i - E_i)^T,   B = diag(b_i),  b_i = a_i . dE_i/dtheta_i
so the Jacobian is J = A^-1 B (p_dot = J theta_dot).
    det(A) -> 0   parallel (platform) singularity: the platform gains a free motion
    b_i    -> 0   serial singularity: arm i fully stretched / folded, it loses a direction
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DeltaGeometry:
    motor_radius: float  # R, base centre -> motor axis (m)
    platform_radius: float  # r, platform centre -> platform joint (m)
    upper_arm: float  # L (m)
    forearm: float  # l (m)
    tool_length: float  # platform joint plane -> TCP (m)
    arm_angles_deg: tuple[float, float, float] = (90.0, 210.0, 330.0)
    joint_limits: tuple[float, float] = (math.radians(-60.0), math.radians(110.0))  # rad

    @property
    def phi(self) -> np.ndarray:
        return np.radians(self.arm_angles_deg)

    @property
    def radial(self) -> np.ndarray:  # u_i, (3, 3)
        p = self.phi
        return np.stack([np.cos(p), np.sin(p), np.zeros(3)], axis=1)

    @property
    def tangent(self) -> np.ndarray:  # motor axis direction
        p = self.phi
        return np.stack([-np.sin(p), np.cos(p), np.zeros(3)], axis=1)


_Z = np.array([0.0, 0.0, 1.0])


def geometry_from_asset() -> DeltaGeometry:
    """Geometry of the simulated robot (project/simulation/robot.py)."""
    import robot as robot_mod  # needs project/simulation on sys.path

    return DeltaGeometry(
        motor_radius=robot_mod.MOTOR_RADIUS,
        platform_radius=robot_mod.PLATFORM_RADIUS,
        upper_arm=robot_mod.UPPER_ARM_LENGTH,
        forearm=robot_mod.FOREARM_LENGTH,
        tool_length=robot_mod.TOOL_LENGTH,
        arm_angles_deg=tuple(robot_mod.ARM_ANGLES_DEG),
        joint_limits=tuple(math.radians(a) for a in robot_mod.MOTOR_LIMITS_DEG),
    )


class DeltaKinematics:
    def __init__(self, geo: DeltaGeometry):
        self.g = geo
        self.u = geo.radial
        self.t = geo.tangent
        self.motors = geo.motor_radius * self.u

    # ------------------------------------------------------------------ points
    def elbows(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)[:, None]
        return self.motors + self.g.upper_arm * (np.cos(q) * self.u - np.sin(q) * _Z)

    def d_elbows(self, q) -> np.ndarray:
        """dE_i/dtheta_i, (3, 3)."""
        q = np.asarray(q, dtype=float)[:, None]
        return self.g.upper_arm * (-np.sin(q) * self.u - np.cos(q) * _Z)

    def dd_elbows(self, q) -> np.ndarray:
        """d2E_i/dtheta_i2, (3, 3)."""
        q = np.asarray(q, dtype=float)[:, None]
        return self.g.upper_arm * (-np.cos(q) * self.u + np.sin(q) * _Z)

    def platform_joints(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float) + [0.0, 0.0, self.g.tool_length] + self.g.platform_radius * self.u

    # ------------------------------------------------------------------ IK / FK
    def ik(self, p) -> np.ndarray | None:
        """TCP position -> joint angles (rad), elbows out; None if unreachable."""
        g = self.g
        plat = np.asarray(p, dtype=float) + [0.0, 0.0, g.tool_length]
        q = np.empty(3)
        for i, phi in enumerate(g.phi):
            c, s = math.cos(phi), math.sin(phi)
            # platform joint in the arm frame (x out, y along the motor axis, z up), relative to the motor
            x0 = c * plat[0] + s * plat[1] + g.platform_radius - g.motor_radius
            y0 = -s * plat[0] + c * plat[1]
            z0 = plat[2]
            a, b = -2.0 * g.upper_arm * x0, 2.0 * g.upper_arm * z0
            rhs = g.forearm**2 - g.upper_arm**2 - x0 * x0 - y0 * y0 - z0 * z0
            n = math.hypot(a, b)
            if n == 0.0 or abs(rhs) > n:
                return None
            base, spread = math.atan2(b, a), math.acos(rhs / n)
            chosen = None
            for th in (base + spread, base - spread):
                ex, ez = g.upper_arm * math.cos(th), -g.upper_arm * math.sin(th)
                if x0 * ez - z0 * ex > 0.0:  # elbow outside the line motor -> platform joint
                    chosen = math.atan2(math.sin(th), math.cos(th))
            if chosen is None:
                return None
            q[i] = chosen
        return q

    def fk(self, q) -> np.ndarray | None:
        """Joint angles -> TCP position; None if the arms cannot close."""
        c = self.elbows(q) - self.g.platform_radius * self.u  # sphere centres for the platform centre
        ex = c[1] - c[0]
        d = np.linalg.norm(ex)
        ex = ex / d
        i = ex @ (c[2] - c[0])
        ey = c[2] - c[0] - i * ex
        ny = np.linalg.norm(ey)
        if ny < 1e-12:
            return None
        ey = ey / ny
        ez = np.cross(ex, ey)
        j = ey @ (c[2] - c[0])
        x = d / 2.0
        y = (i * i + j * j - 2.0 * i * x) / (2.0 * j)
        zz = self.g.forearm**2 - x * x - y * y
        if zz < 0.0:
            return None
        root = c[0] + x * ex + y * ey
        p = root + math.sqrt(zz) * ez
        if p[2] > c[0][2]:  # the solution below the elbows
            p = root - math.sqrt(zz) * ez
        return p - [0.0, 0.0, self.g.tool_length]

    # ------------------------------------------------------------------ differential
    def _ab(self, q, p):
        a = self.platform_joints(p) - self.elbows(q)  # rows a_i = P_i - E_i
        b = np.einsum("ij,ij->i", a, self.d_elbows(q))
        return a, b

    def jacobian(self, q, p=None) -> np.ndarray:
        """J with p_dot = J q_dot (3x3). p = FK(q) if not given."""
        if p is None:
            p = self.fk(q)
        a, b = self._ab(q, p)
        return np.linalg.solve(a, np.diag(b))

    def jdot_qdot(self, q, qd, p=None) -> np.ndarray:
        """J_dot(q, q_dot) @ q_dot, i.e. p_ddot = J q_ddot + jdot_qdot."""
        if p is None:
            p = self.fk(q)
        qd = np.asarray(qd, dtype=float)
        a, b = self._ab(q, p)
        pd = np.linalg.solve(a, b * qd)
        de = self.d_elbows(q)
        a_dot = pd[None, :] - de * qd[:, None]  # d/dt (P_i - E_i)
        b_dot = np.einsum("ij,ij->i", a_dot, de) + np.einsum("ij,ij->i", a, self.dd_elbows(q)) * qd
        return np.linalg.solve(a, b_dot * qd - a_dot @ pd)

    def joint_rates(self, q, p_dot, p=None) -> np.ndarray:
        return np.linalg.solve(self.jacobian(q, p), np.asarray(p_dot, dtype=float))

    def joint_accels(self, q, qd, p_ddot, p=None) -> np.ndarray:
        return np.linalg.solve(self.jacobian(q, p), np.asarray(p_ddot, dtype=float) - self.jdot_qdot(q, qd, p))

    # ------------------------------------------------------------------ singularities / limits
    def singularity_measures(self, q, p=None) -> dict:
        """Distances from the two singularity types (dimensionless, 0 = singular) + J condition number."""
        if p is None:
            p = self.fk(q)
        a, b = self._ab(q, p)
        an = a / np.linalg.norm(a, axis=1, keepdims=True)
        parallel = abs(np.linalg.det(an))  # |det| of unit forearm directions
        serial = float(np.min(np.abs(b) / (self.g.upper_arm * self.g.forearm)))
        cond = float(np.linalg.cond(np.linalg.solve(a, np.diag(b)))) if parallel > 1e-9 else math.inf
        return {"parallel": float(parallel), "serial": serial, "cond": cond}

    def within_joint_limits(self, q, margin: float = 0.0) -> bool:
        lo, hi = self.g.joint_limits
        q = np.asarray(q)
        return bool(np.all(q >= lo + margin) and np.all(q <= hi - margin))

    def reachable(self, p, joint_margin: float = 0.0, min_parallel: float = 0.05, min_serial: float = 0.05) -> tuple[bool, str]:
        """Is p reachable with margin to joint limits and singularities? (ok, reason)."""
        q = self.ik(p)
        if q is None:
            return False, "outside the arm length envelope"
        if not self.within_joint_limits(q, joint_margin):
            return False, f"joint limit (q = {np.degrees(q).round(1).tolist()} deg)"
        m = self.singularity_measures(q, p)
        if m["parallel"] < min_parallel:
            return False, f"near parallel singularity ({m['parallel']:.3f})"
        if m["serial"] < min_serial:
            return False, f"near serial singularity ({m['serial']:.3f})"
        return True, "ok"
