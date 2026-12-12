"""One robot cell: plant + sensor + filter + controller + reference, run once per physics step.

    reference (Cartesian p, v, a  or  joint q_d, qd_d, qdd_d)
        -> IK / J^-1 -> q_d, qd_d, qdd_d
    plant.read -> sensor (quantise, noise) -> low-pass q_dot -> controller -> tau -> plant.apply

The step function is registered as a PHYSICS_PRE_STEP callback, so it runs every physics step
whoever advances the simulation (a test loop calling step(), or the GUI app update).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import settings  # noqa: F401
from control_laws import KalmanVelocityObserver, VelocityFilter, make_controller
from dynamics import DeltaDynamics, params_from_stage
from kinematics import DeltaKinematics, geometry_from_asset
from sim_env import Sensor, TorquePlant
from trajectory import Hold, joint_reference

LOG_COLUMNS = (["t", "state"] + [f"q{i}" for i in range(1, 4)] + [f"q_ref{i}" for i in range(1, 4)]
               + [f"e{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 4)] + [f"tau{i}" for i in range(1, 4)]
               + ["px", "py", "pz", "px_ref", "py_ref", "pz_ref", "err_mm"])


class Recorder:
    """In-memory log of the control loop; .to_csv() and numpy arrays for analysis/plots."""

    def __init__(self):
        self.rows: list[list] = []
        self.enabled = True

    def add(self, row) -> None:
        if self.enabled:
            self.rows.append(row)

    def clear(self) -> None:
        self.rows = []

    def array(self) -> dict:
        if not self.rows:
            return {}
        cols = list(zip(*self.rows))
        out = {}
        for name, col in zip(LOG_COLUMNS, cols):
            out[name] = np.array(col) if name != "state" else list(col)
        return out

    def to_csv(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(LOG_COLUMNS)
            for r in self.rows:
                w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r])
        return path


class RobotCell:
    def __init__(self, cfg: dict, scene, controller: str | None = None, model_payload: float | None = None):
        import robot as robot_mod

        self.cfg = cfg
        self.scene = scene
        self.robot = scene.robot
        self.base = np.asarray(self.robot.base_position, dtype=float)
        self.kin = DeltaKinematics(geometry_from_asset())
        payload = cfg["model"]["nominal_payload"] if model_payload is None else model_payload
        self.params = params_from_stage(scene.stage, self.robot.articulation_path, robot_mod.UPPER_ARM_LENGTH,
                                        payload).with_rod_correction(cfg["model"].get("rod_correction", True))
        self.dyn = DeltaDynamics(self.kin, self.params)
        self.plant = TorquePlant(self.robot, cfg["limits"]["tau_max"])
        s = cfg["control"]["sensor"]
        self.sensor = Sensor(s["encoder_bits"], s["qd_noise_std"])
        self.filter = VelocityFilter(cfg["control"]["velocity_filter_hz"])
        self.estimator = cfg["control"].get("velocity_estimator", "lowpass")
        dt = 1.0 / cfg["sim"]["physics_hz"]
        self.observer = KalmanVelocityObserver(dt, self.sensor.res / np.sqrt(12.0), s["qd_noise_std"],
                                               cfg["control"].get("observer_sigma_ddot", 600.0))
        self._a_pred = np.zeros(3)
        self.kind = controller or cfg["control"]["controller"]
        self.ctrl = make_controller(self.kind, self.dyn, cfg)
        self.recorder = Recorder()
        self.t = 0.0
        self.enabled = True  # False: zero torque (UI disable)
        self.estop = False  # True: zero torque + latched until reset
        self.state = "IDLE"
        self.ref = None  # callable t -> (p, v, a) world, Cartesian
        self.joint_ref = None  # callable t -> (q_d, qd_d, qdd_d), overrides ref
        self.last = None  # last ControlOutput
        self.p_ref = self.tcp()
        self.ref_failures = 0
        self.on_step = []  # extra callbacks (task layer) called after the control law: f(cell, dt)
        self._uid = None
        q, _ = self.plant.read()
        self.hold(self.tcp())

    # ------------------------------------------------------------------ references
    def tcp(self, q=None) -> np.ndarray:
        if q is None:
            q, _ = self.plant.read()
        return self.kin.fk(q) + self.base

    def hold(self, p) -> None:
        self.joint_ref = None
        self.ref = Hold(self.t, p)

    # ------------------------------------------------------------------ safety
    def set_enabled(self, on: bool) -> None:
        """Disable = motors off, brakes on (robot holds where it is). Enable = brakes off, hold here."""
        self.enabled = bool(on)
        self._apply_brakes()

    def trigger_estop(self) -> None:
        self.estop = True
        self._apply_brakes()

    def reset_estop(self) -> None:
        self.estop = False
        self._apply_brakes()

    def _apply_brakes(self) -> None:
        stop = self.estop or not self.enabled
        if stop != self.plant.braked:
            self.plant.brake(stop)
            if not stop:  # resume: hold the current pose, fresh integrator / observer
                self.ctrl.reset()
                self.observer.started = False
                self.hold(self.tcp())

    def set_controller(self, kind: str) -> None:
        self.kind = kind
        self.ctrl = make_controller(kind, self.dyn, self.cfg)

    def set_model_payload(self, kg: float) -> None:
        """Tell the model about a held payload (e.g. after a grasp of a known object)."""
        self.dyn.p = self.params.with_payload(kg)

    # ------------------------------------------------------------------ loop
    def attach(self) -> None:
        from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

        if self._uid is None:
            self._uid = SimulationManager.register_callback(self._callback, event=SimulationEvent.PHYSICS_PRE_STEP)

    def detach(self) -> None:
        from isaacsim.core.simulation_manager import SimulationManager

        if self._uid is not None:
            SimulationManager.deregister_callback(self._uid)
            self._uid = None

    def _callback(self, dt, context=None) -> None:
        self.step(float(dt))

    def step(self, dt: float) -> None:
        q, qd = self.plant.read()
        qm, qdm = self.sensor.measure(q, qd)
        if self.estimator == "kalman":
            qdf = self.observer(qm, qdm, self._a_pred)  # _a_pred: model acceleration of the last torque
        else:
            qdf = self.filter(qdm, dt)
        self.qd_est = qdf

        if self.joint_ref is not None:
            q_d, qd_d, qdd_d = self.joint_ref(self.t)
            p_ref = self.kin.fk(q_d) + self.base
        else:
            p_ref, v_ref, a_ref = self.ref(self.t)
            r = joint_reference(self.kin, self.base, p_ref, v_ref, a_ref)
            if r is None:  # unreachable reference: hold the last reachable one
                self.ref_failures += 1
                p_ref = self.p_ref
                r = joint_reference(self.kin, self.base, p_ref, np.zeros(3), np.zeros(3))
            q_d, qd_d, qdd_d = r
        self.p_ref = np.asarray(p_ref, dtype=float)

        if self.estop or not self.enabled:
            tau = self.plant.apply(np.zeros(3))
            out = None
        else:
            out = self.ctrl.compute(dt, qm, qdf, q_d, qd_d, qdd_d)
            tau = self.plant.apply(out.tau)
        self.last = out
        if self.estimator == "kalman":  # model acceleration this torque produces -> observer prediction
            terms = out.extra.get("terms") if out is not None else None
            M, Cqd, G = terms if terms is not None else self.dyn.terms(qm, qdf)
            self._a_pred = np.linalg.solve(M, tau - Cqd - G)

        p = self.kin.fk(q) + self.base
        err_mm = 1000.0 * float(np.linalg.norm(p - self.p_ref))
        e = out.e if out is not None else q - q_d
        s = out.s if out is not None else np.zeros(3)
        self.recorder.add([self.t, self.state, *q, *q_d, *e, *s, *tau, *p, *self.p_ref, err_mm])
        for fn in self.on_step:
            fn(self, dt)
        self.t += dt

    def reset_controller(self) -> None:
        self.ctrl.reset()
