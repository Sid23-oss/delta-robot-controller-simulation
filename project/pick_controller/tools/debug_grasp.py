"""Why doesn't the surface gripper attach? Probe TCP vs target, a raycast below the cup, gripper status."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness  # noqa: E402
from settings import load_config  # noqa: E402

cfg = load_config()
harness.start()
import numpy as np  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402

from pick_scenario import PickBench  # noqa: E402

bench = PickBench(cfg, seed=3)
x0 = cfg["sim"]["robot_x"]
for oid in (1, 4, 54):  # box, capsule, L-block
    obj = bench.spawn(x0 + 0.2, 0.1, object_id=oid, yaw=30.0, scale=1.0)
    harness.run(cfg, 0.6)
    top = bench.top_point(obj)
    msg = bench.make_msg(obj, 0.0)
    ok, why = bench.task.request(msg)
    while bench.task.state not in ("GRASP", "IDLE", "HOME") and bench.cell.t < 1e9:
        harness.run(cfg, 0.002)
    tcp = bench.cell.tcp()
    hit = get_physx_scene_query_interface().raycast_closest(tuple(map(float, tcp + [0, 0, -0.001])), (0.0, 0.0, -1.0), 0.2)
    print(f"{obj.name}: state {bench.task.state} target {np.round(top, 4)} tcp {np.round(tcp, 4)} "
          f"dz(tcp-top) {1000 * (tcp[2] - top[2]):.1f} mm, ray hit {hit.get('hit')} body {hit.get('rigidBody')} "
          f"collision {hit.get('collision')} dist {1000 * hit.get('distance', -1):.1f} mm")
    for k in range(6):
        harness.run(cfg, 0.02)
        print(f"   t+{0.02 * (k + 1):.2f}s gripper status {bench.gripper.status()} holding {bench.gripper.holding()}")
    while bench.task.busy:
        harness.run(cfg, 0.05)
    print("   result:", bench.task.results[-1].reason)
    bench.park(obj)
harness.close()
