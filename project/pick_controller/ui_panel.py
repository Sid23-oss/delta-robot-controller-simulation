"""omni.ui control panel: manual target input, spawn / pick, enable, E-stop, controller switch, live status."""

from __future__ import annotations

import math

import numpy as np

from messages import ManualSource, TargetMsg


class PickPanel:
    def __init__(self, bench, source: ManualSource | None):
        import omni.ui as ui

        self.bench = bench
        self.cell = bench.cell
        self.task = bench.task
        self.source = source  # None when the pipeline adapter feeds the task
        self.last_obj = None
        x0 = bench.cfg["sim"]["robot_x"]

        self.window = ui.Window("Pick controller", width=430, height=560)
        with self.window.frame:
            with ui.VStack(spacing=5, height=0):
                ui.Label("Target (world, m)  - z = top of the object", height=18)
                self.x = self._field(ui, "x", x0 + 0.2)
                self.y = self._field(ui, "y", 0.1)
                self.z = self._field(ui, "z", 0.95)
                self.speed = self._field(ui, "belt speed (m/s)", 0.0)
                self.size = self._field(ui, "object size (m)", 0.12)
                with ui.HStack(height=26, spacing=4):
                    ui.Button("Spawn object", clicked_fn=self.spawn)
                    ui.Button("Use last object", clicked_fn=self.use_last)
                    ui.Button("Pick", clicked_fn=self.pick)
                with ui.HStack(height=26, spacing=4):
                    ui.Button("Set belt speed", clicked_fn=self.set_speed)
                    ui.Button("Home", clicked_fn=self.task.go_home)
                ui.Spacer(height=4)
                with ui.HStack(height=24, spacing=6):
                    self.enable = ui.CheckBox(width=20)
                    self.enable.model.set_value(True)
                    self.enable.model.add_value_changed_fn(lambda m: self.cell.set_enabled(m.get_value_as_bool()))
                    ui.Label("Enabled (off = motors off, brakes on)", width=0)
                with ui.HStack(height=30, spacing=4):
                    ui.Button("E-STOP", clicked_fn=self.cell.trigger_estop,
                              style={"background_color": 0xFF2020C0, "color": 0xFFFFFFFF})
                    ui.Button("Reset E-stop", clicked_fn=self.cell.reset_estop)
                with ui.HStack(height=26, spacing=4):
                    ui.Label("Controller", width=80)
                    ui.Button("FTSMC", clicked_fn=lambda: self.cell.set_controller("ftsmc"))
                    ui.Button("PD", clicked_fn=lambda: self.cell.set_controller("pd"))
                ui.Spacer(height=6)
                ui.Label("Status", height=18)
                self.status = ui.Label("", height=170, word_wrap=True, alignment=ui.Alignment.LEFT_TOP)

    @staticmethod
    def _field(ui, label, value):
        with ui.HStack(height=22):
            ui.Label(label, width=140)
            f = ui.FloatField()
            f.model.set_value(float(value))
        return f

    # ------------------------------------------------------------------ actions
    def spawn(self, object_id: int | None = None) -> None:
        """Spawn a catalog object on the belt at (x, y), scaled so its footprint is about `size`."""
        from object import get_object_type

        oid = int(object_id if object_id is not None else self.bench.rng.integers(1, 101))
        o = get_object_type(oid)
        scale = float(np.clip(self.size.model.get_value_as_float() / max(2 * o.footprint_radius, 1e-3), 0.3, 1.5))
        self.last_obj = self.bench.spawn(self.x.model.get_value_as_float(), self.y.model.get_value_as_float(),
                                         object_id=oid, scale=scale)

    def use_last(self) -> None:
        if self.last_obj is None:
            return
        p = self.bench.top_point(self.last_obj)
        self.x.model.set_value(float(p[0]))
        self.y.model.set_value(float(p[1]))
        self.z.model.set_value(float(p[2]))

    def set_speed(self) -> None:
        self.bench.set_belt_speed(self.speed.model.get_value_as_float())

    def pick(self) -> None:
        v = self.speed.model.get_value_as_float()
        size = self.size.model.get_value_as_float()
        meta = {}
        if self.last_obj is not None:
            meta["mass"] = self.last_obj.mass
            _, sz = self.bench.geometry(self.last_obj)
            size_xyz = tuple(float(s) for s in sz)
        else:
            size_xyz = (size, size, size)
        msg = TargetMsg(pose=(self.x.model.get_value_as_float(), self.y.model.get_value_as_float(),
                              self.z.model.get_value_as_float(), 0.0),
                        timestamp=self.cell.t, cls="manual", belt_velocity=(v, 0.0, 0.0), size=size_xyz,
                        object_id=self.last_obj.path if self.last_obj else "manual", meta=meta)
        if self.source is not None:
            self.source.push(msg)  # the task polls it in IDLE
        else:
            print("[ui] pipeline source active: manual picks are disabled")

    # ------------------------------------------------------------------ status
    def refresh(self) -> None:
        c, t = self.cell, self.task
        err = 1000 * float(np.linalg.norm(c.tcp() - c.p_ref))
        res = t.results
        ok = sum(r.success for r in res)
        last = res[-1] if res else None
        rej = t.rejections[-1][1] if t.rejections else "-"
        mode = "E-STOP" if c.estop else ("DISABLED" if not c.enabled else "running")
        lines = [
            f"mode: {mode}   controller: {c.kind.upper()}",
            f"state: {t.state}",
            f"tracking error: {err:.3f} mm",
            f"picks: {ok} ok / {len(res)} attempts",
            f"last: {'OK' if last and last.success else ('FAIL' if last else '-')} "
            f"{last.reason if last else ''}  cycle {last.cycle_time:.2f} s" if last else "last: -",
            f"last rejection: {rej}",
            f"t = {c.t:.2f} s",
        ]
        self.status.text = "\n".join(lines)
