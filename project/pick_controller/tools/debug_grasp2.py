"""At GRASP: actual object pick point vs cup vs plan; during PLACE: error and where the object hangs."""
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


def probe(obj, speed, label):
    msg = bench.make_msg(obj, speed)
    harness.run(cfg, 0.05)
    ok, why = bench.task.request(msg)
    print(f"{label}: accepted={ok} {why}; msg pick {np.round(msg.pose[:3], 4)} size {np.round(msg.size, 3)}")
    while bench.task.state not in ("GRASP", "IDLE"):
        harness.run(cfg, 0.001)
    if bench.task.state == "GRASP":
        tcp = bench.cell.tcp()
        actual, _ = bench.geometry(obj)
        pred = np.array(msg.position_at(bench.cell.t))
        hit = get_physx_scene_query_interface().raycast_closest(tuple(map(float, tcp + [0, 0, -0.001])), (0.0, 0.0, -1.0), 0.3)
        print(f"   at GRASP t={bench.cell.t:.3f}: tcp {np.round(tcp, 4)} predicted {np.round(pred, 4)} "
              f"actual {np.round(actual, 4)} (actual - predicted = {np.round(1000 * (actual - pred), 1)} mm); "
              f"ray -> {hit.get('rigidBody')} at {1000 * hit.get('distance', -1):.1f} mm")
    worst = 0.0
    while bench.task.busy:
        harness.run(cfg, 0.01)
        if bench.task.state == "PLACE":
            e = 1000 * float(np.linalg.norm(bench.cell.tcp() - bench.cell.p_ref))
            if e > worst:
                worst = e
                p_obj, _ = bench.pose(obj)
                print(f"   PLACE t={bench.cell.t:.2f} err {e:.1f} mm  tcp {np.round(bench.cell.tcp(), 3)} ref "
                      f"{np.round(bench.cell.p_ref, 3)} obj {np.round(p_obj, 3)}")
    print("   result:", bench.task.results[-1].reason if bench.task.results else None)
    bench.park(obj)


obj = bench.spawn(x0 + 0.2, 0.1, object_id=4, yaw=30.0, scale=1.0)
bench.settle(obj)
probe(obj, 0.0, "capsule_004 static")
obj = bench.spawn(x0 + 0.1, -0.1, object_id=15, yaw=0.0, scale=1.0)
bench.settle(obj)
probe(obj, 0.0, "cylinder_015 static")
bench.scene.conveyor.set_speed(0.5)
obj = bench.spawn(x0 - 1.3, 0.1, object_id=91, yaw=20.0, scale=1.0)
harness.run(cfg, 0.4)
probe(obj, 0.5, "t_block_091 moving")
harness.close()
