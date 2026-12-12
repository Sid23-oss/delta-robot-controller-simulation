"""Paths + config.yaml loading for the pick controller package."""

from __future__ import annotations

import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent
SIM_DIR = PROJECT_DIR / "simulation"
DATA_DIR = PROJECT_DIR / "data" / "pick_controller"
CONFIG_FILE = PKG_DIR / "config.yaml"

for _p in (SIM_DIR, PKG_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _yaml():
    try:
        import yaml
    except ImportError:  # bare Isaac python before SimulationApp: PyYAML ships in an extension
        exts = Path(sys.executable).resolve().parents[2] / "exts" / "omni.pip.compute" / "pip_prebundle"
        sys.path.append(str(exts))
        import yaml
    return yaml


def load_config(path: Path = CONFIG_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return _yaml().safe_load(f)


def update_config_section(section: str, values: dict, path: Path = CONFIG_FILE) -> None:
    """Rewrite `key: value` lines of one section in place (keeps the file's comments and layout)."""
    import re

    lines = path.read_text(encoding="utf-8").splitlines()
    out, in_section = [], False
    for line in lines:
        if re.match(r"^\S", line):
            in_section = line.split(":")[0].strip() == section
        m = re.match(r"^(\s+)(\w+):\s*([^#]*?)(\s*#.*)?$", line) if in_section else None
        if m and m.group(2) in values:
            v = values[m.group(2)]
            v = f"{v:.6g}" if isinstance(v, float) else str(v)
            line = f"{m.group(1)}{m.group(2)}: {v}" + (f"   {m.group(4).strip()}" if m.group(4) else "")
        out.append(line)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


DATA_DIR.mkdir(parents=True, exist_ok=True)
