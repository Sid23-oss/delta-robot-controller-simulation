"""Optimisation used by the controller.

  1. Class assignment   - which 2 classes each robot picks (priority = market value).
       market_value   : rank all classes by market value; robot 1 gets ranks 1-2, robot 2 ranks 3-4, ...
                        (each robot's own 2 classes stay in market-value order).
       expected_value : search the class sets / pairings that maximise value recovered per hour
                        = sum over robots of min(1, capacity / arrival rate) * sum(value * arrival rate).
       Both are evaluated so you can compare them (python optimisation_technique.py).
  2. Move timing        - shortest minimum-jerk duration within the Cartesian speed / acceleration limits.
  3. Intercept search   - earliest time a condition becomes true (coarse scan + bisection).
  4. Vacuum pressure    - lowest pressure that still holds an item (force and centre-of-mass peel moment),
                          and the highest acceleration a given pressure can carry.

Run on its own to (re)write robtot_class_assignment.yaml:
    .\\project\\scripts\\run.ps1 project\\controller\\optimisation_technique.py [--strategy=expected_value]
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import config
from config import Assignment, ClassHierarchy, RobotAssignment

G = 9.81

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
NUM_ROBOTS = 3
CLASSES_PER_ROBOT = 2
ROBOT_CYCLE_TIME = 3.0  # s per pick-and-place (approach, pick, carry, release, return) -> capacity
EXPECTED_VALUE_CANDIDATES = 14  # best classes (by value x rate) searched exhaustively


# ---------------------------------------------------------------------------
# 1. Class assignment
# ---------------------------------------------------------------------------
def class_arrival_rates(belt_speed: float | None = None) -> dict[int, float]:
    """Items per second of every class, from the spawner's class mix and batch spacing (plant statistics)."""
    import conveyor
    import spawner as sp

    v = abs(belt_speed if belt_speed is not None else conveyor.CONVEYOR_SPEED) or 1e-6
    weights = sp.class_weights(sp.SEED)
    total = sum(weights)
    per_batch = sum(sp.OBJECTS_PER_BATCH) / 2
    spacing = sp.BATCH_LENGTH + sp.MIN_BATCH_GAP + sum(sp.EXTRA_GAP_RANGE) / 2  # m of belt per batch
    items_per_s = per_batch * v / spacing
    return {i + 1: items_per_s * w / total for i, w in enumerate(weights)}


@dataclass
class AssignmentScore:
    value_per_hour: float  # USD recovered per hour (expected)
    picks_per_hour: float
    robot_load: list[float]  # arrival rate / capacity per robot (>1 = overloaded)


def score_assignment(groups: list[list[int]], h: ClassHierarchy, rates: dict[int, float],
                     cycle_time: float = ROBOT_CYCLE_TIME) -> AssignmentScore:
    capacity = 1.0 / cycle_time
    value, picks, loads = 0.0, 0.0, []
    for g in groups:
        lam = sum(rates[c] for c in g)
        served = min(1.0, capacity / lam) if lam > 0 else 0.0
        value += served * sum(h.classes[c].market_value * rates[c] for c in g)
        picks += served * lam
        loads.append(lam / capacity)
    return AssignmentScore(value * 3600, picks * 3600, loads)


def _by_market_value(h: ClassHierarchy) -> list[list[int]]:
    ranked = h.ranked()
    return [ranked[r * CLASSES_PER_ROBOT:(r + 1) * CLASSES_PER_ROBOT] for r in range(NUM_ROBOTS)]


def _by_expected_value(h: ClassHierarchy, rates: dict[int, float]) -> list[list[int]]:
    pool = sorted(h.classes, key=lambda c: -h.classes[c].market_value * rates[c])[:EXPECTED_VALUE_CANDIDATES]
    n = NUM_ROBOTS * CLASSES_PER_ROBOT
    best, best_groups = -1.0, None
    for chosen in itertools.combinations(pool, n):
        for groups in _pairings(list(chosen)):
            s = score_assignment(groups, h, rates).value_per_hour
            if s > best:
                best, best_groups = s, groups
    # Most valuable pair to the first robot (it sees the items first); classes inside a pair by value.
    groups = [sorted(g, key=lambda c: -h.classes[c].market_value) for g in best_groups]
    return sorted(groups, key=lambda g: -max(h.classes[c].market_value for c in g))


def _pairings(items: list[int]):
    """All ways to split items into groups of CLASSES_PER_ROBOT (order of groups ignored)."""
    if not items:
        yield []
        return
    first = items[0]
    for rest in itertools.combinations(items[1:], CLASSES_PER_ROBOT - 1):
        remaining = [i for i in items[1:] if i not in rest]
        for tail in _pairings(remaining):
            yield [[first, *rest]] + tail


def assign_classes(h: ClassHierarchy, strategy: str = "market_value", rates: dict[int, float] | None = None,
                   auto_update: bool = True) -> Assignment:
    rates = rates or class_arrival_rates()
    groups = _by_market_value(h) if strategy == "market_value" else _by_expected_value(h, rates)
    robots = [RobotAssignment(r, g, {c: side for c, side in zip(g, ("left", "right"))}) for r, g in enumerate(groups)]
    return Assignment(strategy, auto_update, robots)


def compare_strategies(h: ClassHierarchy, rates: dict[int, float] | None = None) -> list[str]:
    rates = rates or class_arrival_rates()
    lines = []
    for strategy in ("market_value", "expected_value"):
        groups = [r.classes for r in assign_classes(h, strategy, rates).robots]
        s = score_assignment(groups, h, rates)
        load = ", ".join(f"{x:.2f}" for x in s.robot_load)
        lines.append(f"{strategy:14s}: {s.value_per_hour:7.0f} {h.currency}/h, {s.picks_per_hour:5.0f} picks/h, "
                     f"robot load {load}  classes {groups}")
    return lines


# ---------------------------------------------------------------------------
# 2. Move timing (minimum-jerk profile: peak speed 1.875 D/T, peak acceleration 5.774 D/T^2)
# ---------------------------------------------------------------------------
def min_jerk_duration(distance: float, v_max: float, a_max: float, t_min: float = 0.15) -> float:
    d = abs(distance)
    return max(t_min, 1.875 * d / v_max, math.sqrt(5.774 * d / a_max))


def min_jerk(u: float) -> tuple[float, float, float]:
    """Normalised profile s(u), ds/du, d2s/du2 for u in [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return (u**3 * (10 - 15 * u + 6 * u * u), 30 * u * u * (1 - u) ** 2, 60 * u * (1 - u) * (1 - 2 * u))


# ---------------------------------------------------------------------------
# 3. Intercept search
# ---------------------------------------------------------------------------
def earliest_true(cond, t0: float, t1: float, step: float = 0.05, tol: float = 0.005) -> float | None:
    """Earliest t in [t0, t1] with cond(t) True (cond assumed to switch False -> True once in a step)."""
    prev, t = t0, t0
    if cond(t0):
        return t0
    while t < t1:
        t = min(t + step, t1)
        if cond(t):
            lo, hi = prev, t
            while hi - lo > tol:
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if cond(mid) else (mid, hi)
            return hi
        prev = t
    return None


# ---------------------------------------------------------------------------
# 4. Vacuum pressure
# ---------------------------------------------------------------------------
# Suction cup: holding force F = P * A * efficiency; peel (tilting) moment it resists M = F * r * PEEL_ARM.
CUP_EFFICIENCY = 0.85  # leakage / seal losses
PEEL_ARM = 0.5  # effective fraction of the cup radius acting against a tilting moment


def cup_capacity(pressure: float, cup_radius: float) -> tuple[float, float]:
    """(holding force N, peel moment N*m) at `pressure` Pa vacuum."""
    f = pressure * math.pi * cup_radius**2 * CUP_EFFICIENCY
    return f, f * cup_radius * PEEL_ARM


def minimum_vacuum_pressure(mass: float, com_offset: float, accel: float, cup_radius: float,
                            safety: float = 1.5) -> float:
    """Lowest vacuum (Pa) that holds `mass` kg with its centre of mass `com_offset` m from the cup, at `accel`."""
    load = mass * (G + accel)
    f_unit, m_unit = cup_capacity(1.0, cup_radius)  # capacity per Pa
    return safety * max(load / f_unit, load * com_offset / m_unit)


def max_accel_for_pressure(pressure: float, mass: float, com_offset: float, cup_radius: float,
                           safety: float = 1.5) -> float:
    """Highest acceleration (m/s^2) a given vacuum still carries safely (negative = cannot even hold it)."""
    f, m = cup_capacity(pressure, cup_radius)
    per_kg = min(f, m / com_offset if com_offset > 1e-6 else math.inf) / safety / max(mass, 1e-6)
    return per_kg - G


# ---------------------------------------------------------------------------
# Standalone: write the assignment file
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    strategy = "market_value"
    for a in sys.argv[1:]:
        if a.startswith("--strategy="):
            strategy = a.split("=", 1)[1]
    hierarchy = ClassHierarchy.load()
    rates = class_arrival_rates()
    assignment = assign_classes(hierarchy, strategy, rates)
    notes = compare_strategies(hierarchy, rates)
    assignment.save(hierarchy, notes=["expected performance (belt at its default speed):"] + ["  " + n for n in notes])
    print("\n".join(notes))
    for r in assignment.robots:
        print(f"robot {r.robot + 1}: " + ", ".join(
            f"#{c} {hierarchy.classes[c].name} ({hierarchy.classes[c].market_value:.2f}) -> {r.bins[c]} bin"
            for c in r.classes))
    print(f"written {config.ASSIGNMENT_FILE}")
