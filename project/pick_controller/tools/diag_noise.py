"""Is the trajectory HF torque sensor noise through the derivative path? Vary one thing at a time."""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness  # noqa: E402
from settings import load_config  # noqa: E402

base = load_config()
base["ftsmc"].update({"k1": 36.97, "k2": 668.1, "phi": 0.1127})
harness.start()
import experiments as ex  # noqa: E402

variants = {
    "lowpass 120 Hz": {"control.velocity_estimator": "lowpass"},
    "kalman observer": {"control.velocity_estimator": "kalman"},
    "kalman, no noise": {"control.velocity_estimator": "kalman", "control.sensor.qd_noise_std": 0.0,
                         "control.sensor.encoder_bits": 30},
}
for name, changes in variants.items():
    cfg = copy.deepcopy(base)
    for key, v in changes.items():
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node[p]
        node[last] = v
    import time

    t0 = time.perf_counter()
    r = ex.trajectory_test(cfg, "ftsmc", robust=True)
    print(f"{name:18s}", json.dumps({k: round(r[k], 4) for k in ("hf_rms_Nm", "hf_frac", "rms_err_moving_mm",
                                                                 "peak_err_moving_mm")}),
          f"wall {time.perf_counter() - t0:.0f}s")
harness.close()
