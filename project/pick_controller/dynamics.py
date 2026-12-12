"""Reduced rigid-body dynamics of the delta robot in joint space (pure NumPy).

Model (standard reduced delta model, forearms massless with half their mass lumped at each end):
  * each upper arm rotates about its motor axis:  inertia I_b = I_arm + m_elbow L^2
        I_arm   = upper-arm inertia about the motor axis (from the asset: I_cm + m d_c^2)
        m_elbow = elbow universal-joint cross + half a forearm  (point mass at the elbow)
  * the travelling platform is a point mass m_n that only translates:
        m_n = platform + tool + payload + 3 x (wrist cross + half a forearm)

Joint-space equations (q = motor angles, p = TCP position, p_dot = J q_dot):
    tau = M(q) q_ddot + C(q, q_dot) q_dot + G(q)
    M   = diag(I_b) + m_n J^T J
    C q_dot = m_n J^T (J_dot q_dot)
    G   = G_arm + m_n g J^T z,      G_arm_i = -(m_a d_c + m_elbow L) g cos(q_i)
(positive torque drives the arm down, like the simulated motor joints).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from kinematics import DeltaKinematics

GRAVITY = 9.81


@dataclass(frozen=True)
class DynamicParams:
    arm_mass: float  # m_a, upper arm (kg)
    arm_com: float  # d_c, motor axis -> upper-arm COM (m)
    arm_inertia_cm: float  # upper-arm inertia about its COM, about the motor-axis direction (kg m^2)
    elbow_mass: float  # lumped at each elbow (kg)
    platform_mass: float  # lumped travelling mass without payload (kg)
    payload: float = 0.0  # kg carried by the cup
    upper_arm: float = 0.6  # L (m)
    forearm_mass: float = 0.0  # m_f, used only by the exact-rod correction
    rod_correction: bool = False  # True: forearms are uniform rods, not two lumped half-masses

    @property
    def arm_inertia(self) -> float:
        """Upper arm + elbow lump about the motor axis (kg m^2)."""
        return self.arm_inertia_cm + self.arm_mass * self.arm_com**2 + self.elbow_mass * self.upper_arm**2

    @property
    def moving_mass(self) -> float:
        return self.platform_mass + self.payload

    def with_payload(self, payload: float) -> "DynamicParams":
        return replace(self, payload=float(payload))

    def with_rod_correction(self, on: bool = True) -> "DynamicParams":
        return replace(self, rod_correction=bool(on))

    def describe(self) -> str:
        return (f"I_b = {self.arm_inertia:.4f} kg m^2 per arm (arm {self.arm_mass:.2f} kg, COM {self.arm_com:.3f} m, "
                f"I_cm {self.arm_inertia_cm:.4f}; elbow lump {self.elbow_mass:.2f} kg), "
                f"m_n = {self.platform_mass:.2f} kg + payload {self.payload:.2f} kg"
                + (f", exact-rod correction (m_f = {self.forearm_mass:.2f} kg)" if self.rod_correction else ""))


def params_from_masses(arm_mass, arm_com, arm_inertia_cm, elbow_cross, forearm, wrist_cross, platform, tool,
                       upper_arm, payload=0.0) -> DynamicParams:
    return DynamicParams(
        arm_mass=arm_mass,
        arm_com=arm_com,
        arm_inertia_cm=arm_inertia_cm,
        elbow_mass=elbow_cross + forearm / 2.0,
        platform_mass=platform + tool + 3.0 * (wrist_cross + forearm / 2.0),
        payload=payload,
        upper_arm=upper_arm,
        forearm_mass=forearm,
    )


def params_from_robot_module() -> DynamicParams:
    """Parameters from the constants the asset is built from (project/simulation/robot.py)."""
    import robot as r

    return params_from_masses(
        arm_mass=r.UPPER_ARM_MASS, arm_com=r.UPPER_ARM_LENGTH / 2,
        arm_inertia_cm=r.UPPER_ARM_MASS * r.UPPER_ARM_LENGTH**2 / 12,
        elbow_cross=r.JOINT_CROSS_MASS, forearm=r.FOREARM_MASS, wrist_cross=r.JOINT_CROSS_MASS,
        platform=r.PLATFORM_MASS, tool=r.TOOL_MASS, upper_arm=r.UPPER_ARM_LENGTH,
    )


def params_from_stage(stage, articulation_path: str, upper_arm: float, payload: float = 0.0) -> DynamicParams:
    """Read the mass properties of the built robot from its USD prims (the asset itself)."""
    from pxr import UsdPhysics

    def mass_props(name):
        prim = stage.GetPrimAtPath(f"{articulation_path}/{name}")
        api = UsdPhysics.MassAPI(prim)
        m = api.GetMassAttr().Get()
        com = api.GetCenterOfMassAttr().Get()
        inertia = api.GetDiagonalInertiaAttr().Get()
        return float(m), np.array(com, dtype=float), np.array(inertia, dtype=float)

    m_a, com_a, i_a = mass_props("UpperArm_1")
    m_ec, _, _ = mass_props("ElbowCross_1")
    m_f, _, _ = mass_props("Forearm_1")
    m_wc, _, _ = mass_props("PlatformCross_1")
    m_p, _, _ = mass_props("Platform")
    m_t, _, _ = mass_props("Tool")
    # Upper-arm inertia is authored isotropic (diag i, i, i) in the unrotated link frame, so its
    # component about the motor axis is i whatever the axis direction.
    return params_from_masses(m_a, float(np.linalg.norm(com_a)), float(i_a[0]), m_ec, m_f, m_wc, m_p, m_t,
                              upper_arm, payload)


class DeltaDynamics:
    def __init__(self, kin: DeltaKinematics, params: DynamicParams, gravity: float = GRAVITY):
        self.kin = kin
        self.p = params
        self.g = gravity

    def terms(self, q, qd):
        """(M, C q_dot, G) at the current state."""
        q = np.asarray(q, dtype=float)
        qd = np.asarray(qd, dtype=float)
        pos = self.kin.fk(q)
        if pos is None:
            raise ValueError(f"FK failed for q = {q}")
        J = self.kin.jacobian(q, pos)
        mn = self.p.moving_mass
        M = np.diag(np.full(3, self.p.arm_inertia)) + mn * J.T @ J
        Cqd = mn * J.T @ self.kin.jdot_qdot(q, qd, pos)
        g_arm = -(self.p.arm_mass * self.p.arm_com + self.p.elbow_mass * self.p.upper_arm) * self.g * np.cos(q)
        G = g_arm + mn * self.g * J[2, :]
        if self.p.rod_correction:
            M = M + self._rod_dm(q, J)
            Cqd = Cqd + self._rod_cqd(q, qd)
        return M, Cqd, G

    # ------------------------------------------------------------------ exact-rod correction
    # A uniform rod with end velocities vA (elbow) and vB (platform) has KE = m/6 (vA^2 + vA.vB + vB^2);
    # the lumped model gives m/4 (vA^2 + vB^2). The difference is -m/12 |vB - vA|^2, and
    # vB - vA = D_i q_dot with D_i = J - dE_i/dq_i e_i^T  ->  dM = -(m/6) sum_i D_i^T D_i.
    def _rod_dm(self, q, J=None) -> np.ndarray:
        if J is None:
            J = self.kin.jacobian(q)
        de = self.kin.d_elbows(q)
        dm = np.zeros((3, 3))
        for i in range(3):
            D = J.copy()
            D[:, i] -= de[i]
            dm += D.T @ D
        return -(self.p.forearm_mass / 6.0) * dm

    def _rod_cqd(self, q, qd, h: float = 1e-6) -> np.ndarray:
        """Coriolis/centrifugal torque of dM: M_dot q_dot - 1/2 grad_q (q_dot^T dM q_dot) (numerical)."""
        if not np.any(qd):
            return np.zeros(3)
        mdot = (self._rod_dm(q + h * qd) - self._rod_dm(q - h * qd)) / (2 * h)
        grad = np.array([(qd @ self._rod_dm(q + h * e) @ qd - qd @ self._rod_dm(q - h * e) @ qd) / (2 * h)
                         for e in np.eye(3)])
        return mdot @ qd - 0.5 * grad

    def inverse(self, q, qd, qdd) -> np.ndarray:
        """Torque that produces q_ddot at (q, q_dot)."""
        M, Cqd, G = self.terms(q, qd)
        return M @ np.asarray(qdd, dtype=float) + Cqd + G

    def forward(self, q, qd, tau) -> np.ndarray:
        """q_ddot produced by torque tau at (q, q_dot)."""
        M, Cqd, G = self.terms(q, qd)
        return np.linalg.solve(M, np.asarray(tau, dtype=float) - Cqd - G)

    def energy(self, q, qd) -> float:
        """Kinetic + potential energy (for model self-consistency tests)."""
        q = np.asarray(q, dtype=float)
        qd = np.asarray(qd, dtype=float)
        pos = self.kin.fk(q)
        J = self.kin.jacobian(q, pos)
        v = J @ qd
        ke = 0.5 * self.p.arm_inertia * float(qd @ qd) + 0.5 * self.p.moving_mass * float(v @ v)
        if self.p.rod_correction:
            ke += 0.5 * float(qd @ self._rod_dm(q, J) @ qd)
        z_arm = -np.sin(q)  # COM / elbow height relative to the motor plane, per unit length
        pe = self.g * (self.p.arm_mass * self.p.arm_com + self.p.elbow_mass * self.p.upper_arm) * float(z_arm.sum())
        pe += self.g * self.p.moving_mass * float(pos[2])
        return ke + pe
