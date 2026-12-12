"""Shared paths + loaders for the controller (class hierarchy, robot class assignment).

    class_hierarchy.yaml          trash -> category -> material -> class, with market value per class
    robtot_class_assignment.yaml  which 2 classes each robot picks (and into which bin)

Importing this module also puts project/simulation on sys.path, so the controller
can use robot.py / bins.py / camera.py / ... directly.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

CONTROLLER_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CONTROLLER_DIR.parent
SIMULATION_DIR = PROJECT_DIR / "simulation"
DATA_DIR = PROJECT_DIR / "data"
HIERARCHY_FILE = CONTROLLER_DIR / "class_hierarchy.yaml"
ASSIGNMENT_FILE = CONTROLLER_DIR / "robtot_class_assignment.yaml"

for _p in (SIMULATION_DIR, CONTROLLER_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _yaml():
    try:
        import yaml
    except ImportError:  # plain Isaac python (no SimulationApp yet): PyYAML ships in an extension
        exts = Path(sys.executable).resolve().parents[2] / "exts" / "omni.pip.compute" / "pip_prebundle"
        sys.path.append(str(exts))
        import yaml
    return yaml


def load_module(filename: str, name: str):
    """Import a controller file whose name is not a valid module name (e.g. it contains a space)."""
    import importlib.util

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, CONTROLLER_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_tracker_module():
    return load_module("object_location_tracker algorithm.py", "object_location_tracker")


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return _yaml().safe_load(f) or {}


# ---------------------------------------------------------------------------
# Class hierarchy (market value)
# ---------------------------------------------------------------------------
@dataclass
class ClassInfo:
    object_id: int
    name: str
    kind: str
    category: str
    material: str
    grade: str
    mass_kg: float
    price_per_kg: float
    grade_factor: float

    @property
    def market_value(self) -> float:
        """USD per item."""
        return self.price_per_kg * self.mass_kg * self.grade_factor


@dataclass
class ClassHierarchy:
    currency: str
    com_offset_fraction: float
    classes: dict[int, ClassInfo]
    tree: dict[str, dict[str, list[int]]] = field(default_factory=dict)  # category -> material -> ids

    @classmethod
    def load(cls, path: Path = HIERARCHY_FILE) -> ClassHierarchy:
        data = load_yaml(path)
        grades = {str(k): float(v) for k, v in data["grades"].items()}
        material_of = {}  # material -> (category, price)
        tree: dict[str, dict[str, list[int]]] = {}
        for category, materials in data["tree"].items():
            tree[category] = {}
            for material, props in materials.items():
                material_of[material] = (category, float(props["price_per_kg"]))
                tree[category][material] = []
        classes = {}
        for oid, c in data["classes"].items():
            category, price = material_of[c["material"]]
            info = ClassInfo(int(oid), c["name"], c["kind"], category, c["material"], str(c["grade"]),
                             float(c["mass_kg"]), price, grades[str(c["grade"])])
            classes[info.object_id] = info
            tree[category][c["material"]].append(info.object_id)
        return cls(data.get("currency", "USD"), float(data.get("com_offset_fraction", 0.35)), classes, tree)

    def ranked(self) -> list[int]:
        """Class ids, highest market value first (the picking priority order)."""
        return sorted(self.classes, key=lambda i: (-self.classes[i].market_value, i))

    def rank(self, object_id: int) -> int:
        return self.ranked().index(object_id) + 1

    def tree_text(self, highlight: set[int] | None = None, top: int = 3) -> str:
        """trash -> category -> material -> best classes, with market values."""
        highlight = highlight or set()
        lines = ["trash"]
        cats = sorted(self.tree, key=lambda c: -max((self.classes[i].market_value for m in self.tree[c].values()
                                                       for i in m), default=0))
        for c in cats:
            lines.append(f"  {c}")
            for m in sorted(self.tree[c], key=lambda m: -max((self.classes[i].market_value for i in self.tree[c][m]),
                                                              default=0)):
                ids = sorted(self.tree[c][m], key=lambda i: -self.classes[i].market_value)
                price = self.classes[ids[0]].price_per_kg if ids else 0
                lines.append(f"    {m} ({price:.2f} {self.currency}/kg, {len(ids)} classes)")
                for i in ids[:top] + [i for i in ids[top:] if i in highlight]:
                    k = self.classes[i]
                    mark = "  <- assigned" if i in highlight else ""
                    lines.append(f"      #{i:<3} {k.name:<13} grade {k.grade}  {k.mass_kg:.2f} kg  "
                                 f"{k.market_value:6.2f} {self.currency}{mark}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Robot -> classes assignment
# ---------------------------------------------------------------------------
@dataclass
class RobotAssignment:
    robot: int  # 0-based
    classes: list[int]  # priority order: classes[0] is the more valuable one
    bins: dict[int, str]  # object_id -> bin side ("left" / "right")


@dataclass
class Assignment:
    strategy: str
    auto_update: bool
    robots: list[RobotAssignment]

    def robot_for_class(self, object_id: int) -> int | None:
        for r in self.robots:
            if object_id in r.classes:
                return r.robot
        return None

    @classmethod
    def load(cls, path: Path = ASSIGNMENT_FILE) -> Assignment | None:
        if not path.exists() or path.stat().st_size == 0:
            return None
        data = load_yaml(path)
        if not data or "robots" not in data:
            return None
        robots = []
        for r in data["robots"]:
            ids = [int(c["object_id"]) for c in r["classes"]]
            robots.append(RobotAssignment(int(r["robot"]) - 1, ids, {int(c["object_id"]): c["bin"] for c in r["classes"]}))
        return cls(str(data.get("strategy", "market_value")), bool(data.get("auto_update", True)), robots)

    def save(self, hierarchy: ClassHierarchy, path: Path = ASSIGNMENT_FILE, notes: list[str] | None = None) -> None:
        """Write the file by hand (keeps it readable and commented)."""
        lines = [
            "# Which 2 trash classes each delta robot picks, and into which of its bins.",
            "# Written by optimisation_technique.py (main.py rewrites it on start while auto_update is true).",
            "#",
            "# strategy:  market_value   - rank classes by market value; robot 1 gets ranks 1-2, robot 2 ranks 3-4, ...",
            "#            expected_value - choose 6 classes / pairs that maximise value recovered per hour",
            "#                             (market value x how often the class arrives x robot capacity)",
            "# auto_update: false        - keep this file as it is (edit the classes by hand)",
            "# classes are listed in priority order; the first one goes to the left bin.",
        ]
        lines += [f"# {n}" for n in (notes or [])]
        lines += ["", f"strategy: {self.strategy}", f"auto_update: {'true' if self.auto_update else 'false'}", "",
                  "robots:"]
        for r in self.robots:
            lines.append(f"  - robot: {r.robot + 1}")
            lines.append("    classes:")
            for oid in r.classes:
                c = hierarchy.classes[oid]
                lines.append(f"      - {{object_id: {oid}, name: {c.name}, material: {c.material}, "
                             f"market_value: {c.market_value:.2f}, bin: {r.bins[oid]}}}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
