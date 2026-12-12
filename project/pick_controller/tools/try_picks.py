"""Smoke test of the pick pipeline: a few static picks and a few moving picks."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness  # noqa: E402
from settings import load_config  # noqa: E402

cfg = load_config()
harness.start(headless="--gui" not in sys.argv)
from pick_scenario import PickBench  # noqa: E402

bench = PickBench(cfg, seed=1)
x0 = cfg["sim"]["robot_x"]
for k in range(3):
    obj = bench.spawn(x0 + bench.rng.uniform(-0.4, 0.4), bench.rng.uniform(-0.35, 0.35))
    print("settled", bench.settle(obj))
    r = bench.pick(obj, 0.0)
    print("static", json.dumps(r))
    bench.park(obj)
speed = 0.5
bench.set_belt_speed(speed)
for k in range(3):
    obj = bench.spawn(x0 - 1.3, bench.rng.uniform(-0.35, 0.35))
    harness.run(cfg, 0.4)
    r = bench.pick(obj, speed)
    print("moving", json.dumps(r))
    bench.park(obj)
print("rejections", bench.task.rejections)
harness.close()
