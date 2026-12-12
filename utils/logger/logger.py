"""Spawn logger: records every batch / object and counts spawns per object id (1..100).

Plain Python (no Isaac Sim imports), so the spawner just calls it.

Files written to utils/logger/logs/ for each run:
    spawn.log            human-readable event log (batches, objects, skips, despawns, validation, summary)
    spawn_objects.csv    one row per spawned object (for Excel / pandas)
    spawn_counts.csv     per object id 1..100: spawned / despawned / on belt  (rewritten after every batch)

Log rotation: when a new run starts, the last run's files are renamed to
*.previous.* (e.g. spawn.previous.log) and the run before that is deleted.
So you always have this run + the previous run, and the folder never grows.

Usage in the spawner (utils/logger must be on sys.path):
    from logger import SpawnLogger, SpawnRecord

    log = SpawnLogger(seed=SEED, describe=lambda oid: (name_of(oid), kind_of(oid)))
    log.log_config(belt_speed=0.5, batch_length=1.5, max_overlap=0.3)
    log.log_batch(batch_id=0, sim_time=t, batch_seed=SEED + 0, objects=[
        SpawnRecord(instance="Obj_0", object_id=17, scale=1.05, yaw_deg=120.0,
                    layer=0, planned_overlap=0.12, position=(0.4, -0.1, 0.36)),
    ])
    log.log_despawn("Obj_0", object_id=17, sim_time=t, reason="past belt end")
    log.log_validation(batch_id=0, sim_time=t, measured_overlaps={"Obj_0": 0.10})
    log.close()   # call BEFORE simulation_app.close() (close() exits the process)
"""

from __future__ import annotations

import atexit
import csv
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from typing import Callable

LOG_DIR = Path(__file__).resolve().parent / "logs"  # utils/logger/logs
NUM_OBJECT_TYPES = 100  # default number of object ids (1..100)
MAX_OVERLAP = 0.30  # default validity threshold (fraction of an object's footprint)

LOG_FILE = "spawn.log"
OBJECTS_CSV = "spawn_objects.csv"
COUNTS_CSV = "spawn_counts.csv"

OBJECT_COLUMNS = [
    "batch_id", "sim_time_s", "instance", "object_id", "name", "kind",
    "scale", "yaw_deg", "layer", "planned_overlap", "x", "y", "z",
]


@dataclass
class SpawnRecord:
    """One object placed in a batch."""

    instance: str  # unique instance / prim name, e.g. "Obj_42"
    object_id: int  # 1..100
    scale: float = 1.0
    yaw_deg: float = 0.0
    layer: int = 0
    planned_overlap: float = 0.0  # fraction 0..1, from the pre-spawn layout
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _rotate(path: Path) -> bool:
    """spawn.log -> spawn.previous.log (replacing any older previous file).

    Returns False if the file is locked (another simulation still has it open).
    """
    if not path.exists():
        return True
    previous = path.with_name(f"{path.stem}.previous{path.suffix}")
    try:
        previous.unlink(missing_ok=True)
        path.rename(previous)
    except PermissionError:
        return False
    return True


class SpawnLogger:
    def __init__(
        self,
        seed: int | None = None,
        log_dir: Path | str = LOG_DIR,
        max_overlap: float = MAX_OVERLAP,
        console: bool = False,
        num_object_types: int = NUM_OBJECT_TYPES,
        describe: Callable[[int], tuple[str, str]] | None = None,
    ):
        """describe(object_id) -> (name, kind) labels the ids in the logs; defaults to ("id_017", "")."""
        self.num_types = num_object_types
        self._describe = describe or (lambda oid: (f"id_{oid:03d}", ""))
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_overlap = max_overlap

        # Rotate last run's files. If another simulation still has them open (Windows locks them),
        # don't crash: this run writes to its own files, e.g. spawn.pid1234.log.
        self._suffix = ""
        if not all([_rotate(self.log_dir / name) for name in (LOG_FILE, OBJECTS_CSV, COUNTS_CSV)]):
            self._suffix = f".pid{os.getpid()}"
            print(f"[SpawnLogger] WARNING: {self.log_dir / LOG_FILE} is open in another process "
                  f"(is another simulation still running?). Logging this run to *{self._suffix}.* instead.")

        self.spawned: Counter[int] = Counter()  # object_id -> times spawned
        self.despawned: Counter[int] = Counter()  # object_id -> times despawned
        self.batches = 0
        self.skipped = 0
        self.invalid_batches: list[int] = []
        self._closed = False
        self._start = time.time()

        self._log = logging.getLogger(f"spawn.{id(self)}")
        self._log.setLevel(logging.INFO)
        self._log.propagate = False
        fmt = logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
        self._file_handler = logging.FileHandler(self._file(LOG_FILE), mode="w", encoding="utf-8")
        self._file_handler.setFormatter(fmt)
        self._log.addHandler(self._file_handler)
        if console:
            stream = logging.StreamHandler()
            stream.setFormatter(fmt)
            self._log.addHandler(stream)

        self._objects_file = open(self._file(OBJECTS_CSV), "w", newline="", encoding="utf-8")
        self._objects_csv = csv.writer(self._objects_file)
        self._objects_csv.writerow(OBJECT_COLUMNS)

        self._log.info("=== spawn run started  seed=%s  logs=%s", seed, self.log_dir)
        self.write_counts()
        atexit.register(self.close)  # still writes the summary if the window is closed

    def _file(self, name: str) -> Path:
        """Path of one of this run's log files (with the per-process suffix if rotation was blocked)."""
        p = Path(name)
        return self.log_dir / f"{p.stem}{self._suffix}{p.suffix}"

    # ------------------------------------------------------------------ events
    def log_config(self, **settings) -> None:
        """Record the spawner settings used for this run."""
        for key, value in settings.items():
            self._log.info("config  %s = %s", key, value)

    def log_batch(
        self,
        batch_id: int,
        sim_time: float,
        objects: list[SpawnRecord],
        batch_seed: int | None = None,
    ) -> None:
        """Record a spawned batch and count its objects."""
        self.batches += 1
        self._log.info(
            "BATCH %d  t=%.2fs  seed=%s  objects=%d  layers=%d",
            batch_id, sim_time, batch_seed, len(objects), 1 + max((o.layer for o in objects), default=-1),
        )
        for o in objects:
            name, kind = self._describe(o.object_id)
            self.spawned[o.object_id] += 1
            x, y, z = o.position
            self._log.info(
                "  spawn %-10s id=%3d %-12s scale=%.2f yaw=%6.1f layer=%d planned_overlap=%4.1f%%  pos=(%.2f, %.2f, %.2f)",
                o.instance, o.object_id, name, o.scale, o.yaw_deg, o.layer, 100 * o.planned_overlap, x, y, z,
            )
            if o.planned_overlap > self.max_overlap:
                self._log.warning("  %s planned overlap %.1f%% > %.0f%%", o.instance, 100 * o.planned_overlap, 100 * self.max_overlap)
            self._objects_csv.writerow([
                batch_id, f"{sim_time:.3f}", o.instance, o.object_id, name, kind,
                f"{o.scale:.3f}", f"{o.yaw_deg:.1f}", o.layer, f"{o.planned_overlap:.4f}",
                f"{x:.4f}", f"{y:.4f}", f"{z:.4f}",
            ])
        self._objects_file.flush()
        self.write_counts()

    def log_skip(self, sim_time: float, reason: str) -> None:
        """Record a spawn that was skipped (e.g. MAX_ACTIVE reached)."""
        self.skipped += 1
        self._log.info("SKIP  t=%.2fs  %s", sim_time, reason)

    def log_despawn(self, instance: str, object_id: int, sim_time: float, reason: str) -> None:
        """Record an object leaving the belt (past the end, fell off, recycled...)."""
        self.despawned[object_id] += 1
        self._log.info("despawn %-10s id=%3d  t=%.2fs  %s", instance, object_id, sim_time, reason)

    def log_validation(
        self,
        batch_id: int,
        sim_time: float,
        measured_overlaps: dict[str, float],
        off_belt: list[str] | None = None,
    ) -> bool:
        """Record measured overlaps in the pick zone. Returns whether the batch is valid."""
        off_belt = off_belt or []
        too_much = {k: v for k, v in measured_overlaps.items() if v > self.max_overlap}
        valid = not too_much and not off_belt
        worst = max(measured_overlaps.values(), default=0.0)
        self._log.log(
            logging.INFO if valid else logging.WARNING,
            "VALIDATE batch %d  t=%.2fs  %s  max_overlap=%.1f%%%s%s",
            batch_id, sim_time, "VALID" if valid else "INVALID", 100 * worst,
            "".join(f"  {k}={100 * v:.1f}%" for k, v in too_much.items()),
            f"  off_belt={off_belt}" if off_belt else "",
        )
        if not valid:
            self.invalid_batches.append(batch_id)
        return valid

    # ------------------------------------------------------------------ counts
    def on_belt(self, object_id: int) -> int:
        return self.spawned[object_id] - self.despawned[object_id]

    def write_counts(self) -> None:
        """Rewrite spawn_counts.csv: one row per object id 1..100 (zeros included)."""
        total = sum(self.spawned.values())
        with open(self._file(COUNTS_CSV), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["object_id", "name", "kind", "spawned", "despawned", "on_belt", "percent_of_spawns"])
            for oid in range(1, self.num_types + 1):
                name, kind = self._describe(oid)
                n = self.spawned[oid]
                w.writerow([oid, name, kind, n, self.despawned[oid], self.on_belt(oid),
                            f"{100 * n / total:.2f}" if total else "0.00"])

    # ------------------------------------------------------------------ end
    def close(self) -> None:
        """Write the run summary and close files. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        total = sum(self.spawned.values())
        never = [oid for oid in range(1, self.num_types + 1) if self.spawned[oid] == 0]
        self._log.info("=== summary  (%.0f s wall time)", time.time() - self._start)
        self._log.info("batches=%d  skipped=%d  invalid=%d %s", self.batches, self.skipped,
                       len(self.invalid_batches), self.invalid_batches or "")
        self._log.info("objects spawned=%d  despawned=%d  distinct ids=%d/%d",
                       total, sum(self.despawned.values()), self.num_types - len(never), self.num_types)
        for oid, n in self.spawned.most_common(10):
            self._log.info("  top  id=%3d %-12s x%d", oid, self._describe(oid)[0], n)
        if never:
            self._log.info("never spawned ids: %s", never)
        self.write_counts()
        self._objects_file.close()
        self._file_handler.close()
        self._log.removeHandler(self._file_handler)
