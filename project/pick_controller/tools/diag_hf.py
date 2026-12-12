"""Where does the trajectory test's HF torque come from? FTSMC/PD x nominal/payload-only/friction-only/robust."""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness  # noqa: E402
from settings import DATA_DIR, load_config  # noqa: E402

cfg = load_config()
cfg["ftsmc"].update({"k1": 36.97, "k2": 668.1, "phi": 0.1127})  # iteration-5 gains (step tests pass)
harness.start()
import numpy as np  # noqa: E402

import experiments as ex  # noqa: E402

variants = {
    "nominal": {"tool_extra_mass": 0.0, "model_payload": 0.0, "friction": None},
    "payload_only": {"tool_extra_mass": 2.6, "model_payload": 2.0, "friction": None},
    "friction_only": {"tool_extra_mass": 0.0, "model_payload": 0.0, "friction": cfg["acceptance"]["friction"]},
    "robust": {"tool_extra_mass": 2.6, "model_payload": 2.0, "friction": cfg["acceptance"]["friction"]},
}
orig = ex.scenario_kwargs
out = {}
for name, kw in variants.items():
    ex.scenario_kwargs = lambda cfg, robust, kw=kw: kw
    for ctrl in ("ftsmc", "pd"):
        r = ex.trajectory_test(cfg, ctrl, robust=True, keep_log=(name == "robust" and ctrl == "ftsmc"))
        log = r.pop("_log", None)
        out[f"{ctrl}/{name}"] = {k: r[k] for k in ("hf_rms_Nm", "hf_frac", "rms_err_moving_mm", "peak_err_moving_mm")}
        print(f"{ctrl:6s} {name:14s}", json.dumps({k: round(v, 4) for k, v in out[f'{ctrl}/{name}'].items()}))
        if log is not None:
            np.savez(DATA_DIR / "diag_hf_ftsmc_robust.npz", **{k: v for k, v in log.items() if k != "state"})
harness.close()
