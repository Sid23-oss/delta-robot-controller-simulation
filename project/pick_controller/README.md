# Pick controller (delta robot, torque control, FTSMC)

Self-contained controller for one delta robot picking objects off the conveyor. Built on the
existing scene (`project/simulation`: conveyor, object catalog, delta robot asset); it does not
change `project/controller/main.py`.

## Run (from the project folder)

| What | Command |
|---|---|
| Unit tests (no simulator) | `.\project\scripts\run.ps1 -m unittest discover -s project\pick_controller\tests -v` |
| Dynamics model vs simulator | `.\project\scripts\run.ps1 project\pick_controller\verify_dynamics.py` |
| Gain design + tuning (writes config.yaml) | `.\project\scripts\run.ps1 project\pick_controller\tune.py` |
| All acceptance tests (headless) | `.\project\scripts\run.ps1 project\pick_controller\acceptance.py` |
| Interactive cell with the control panel | `.\project\scripts\run.ps1 project\pick_controller\run_ui.py` |
| Same, targets through the pipeline adapter | `.\project\scripts\run.ps1 project\pick_controller\run_ui.py --source=pipeline` |

Results land in `project/data/pick_controller/` (`acceptance/results.md`, CSV logs, plots,
`tuning_log.md`, `dynamics_check.json/png`).

## Architecture

```
TargetSource (ManualSource | PipelineAdapter)  --TargetMsg{pose, timestamp, class, belt velocity, size}-->
PickTask: IDLE -> TRACK -> DESCEND -> GRASP -> LIFT -> PLACE -> HOME   (belt compensation, reachability, timeouts)
   | Cartesian min-jerk segments (v/a limits, joint-speed limit)
RobotCell (runs every physics step, 1 kHz):
   reference -> IK / J^-1 -> q_d, qd_d, qdd_d
   plant.read -> Sensor (encoder quantisation, velocity noise) -> Kalman observer (q_dot)
   -> JointController (FTSMC | PD, flag-switchable) -> tau (clipped) -> TorquePlant (drives at 0 stiffness/damping)
Gripper interface -> SurfaceGripper (suction-style attach)
```

| File | Content |
|---|---|
| `kinematics.py` | closed-form IK / FK, Jacobian, J_dot q_dot, singularity measures, reachability (pure NumPy) |
| `dynamics.py` | reduced delta dynamics M, C q_dot, G; parameters read from the USD asset; exact-rod correction |
| `control_laws.py` | FTSMC (computed torque + fast terminal SMC + super-twisting), PD baseline, T_s formula, gain design, Kalman velocity observer |
| `trajectory.py` | min-jerk quintic segments with v/a limits and non-zero end velocities |
| `messages.py` | `TargetMsg`, `ManualSource`, `PipelineAdapter` |
| `task.py` | state machine, intercept planning with reach windows, rejection reasons |
| `cell.py`, `sim_env.py`, `gripper.py` | per-step control loop + CSV recorder, torque plant / sensor / brakes / scene, gripper |
| `tune.py`, `experiments.py`, `acceptance.py` | gain design + tuning log, step/trajectory/disturbance experiments, acceptance tests |
| `ui_panel.py`, `run_ui.py` | omni.ui panel and the interactive app |
| `config.yaml` | every gain and limit |

## Plugging in the VisionSense pipeline

`PipelineAdapter(store, camera, belt_speed)` turns `store.targets(camera, now, belt_speed)` rows
(the format of `project/simulation/cmaera_model.DetectionStore`) into `TargetMsg`s. Give the task
the adapter as its source; nothing downstream changes:

```python
from messages import PipelineAdapter
task.source = PipelineAdapter(perception.store, camera=1, belt_speed=conveyor.get_speed)
```

The pose must be the pick point (top-surface centre) in world coordinates and `timestamp` the time
the image was taken; the task predicts the position at grasp time from it.

## Notes

* **Physics on the CPU.** For one robot the GPU pipeline's per-step sync made a 1 kHz step take 5.7 ms; the CPU takes 1.7 ms. `sim_env.physics_setup` selects CPU.
* **Belt speed in physics-stepped scripts.** The conveyor's OmniGraph node only ticks on app updates. Use `sim_env.set_belt_speed(scene, v)`, which also writes the surface velocity directly.
* **E-stop and Disable** cut the motor torque and engage holding brakes (stiff joint locks), so the arms don't fall.
