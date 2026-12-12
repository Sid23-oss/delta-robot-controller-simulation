"""Camera perception: what is each object in the frame, and where is it.

For every camera station (camera.py), several times per second:
  1. Isaac Sim renders RGB + instance segmentation + depth for that camera.
  2. Each object in the frame becomes a Detection:
       - what:  object_id (1..100), name, kind      (from the prim's customData)
       - where: bounding box + centroid in pixels,
                pick point in the CAMERA frame (x right, y down, z forward, metres),
                pick point in the WORLD frame (what the robot needs),
                yaw on the belt, size, and whether it is fully inside the frame.
       The pick point is the centre of the object's top surface (good for a
       suction / top-down grasp).
  3. Boxes + labels + world positions are drawn on the image and shown live in
     a "Detections - Camera N" window inside Isaac Sim.
  4. Detections are stored for the robot:
       - in memory:  PerceptionSystem.store.latest(cam) / .targets(cam, t, speed)
       - on disk:    project/data/detections/latest.json   (newest frame per camera)
                     project/data/detections/detections.jsonl (every frame, this run;
                     the previous run is kept as detections.previous.jsonl)

This is ground-truth perception from the simulator (a "perfect detector").
The Detection format is the contract with the robot: a trained detector
(e.g. YOLO on the RGB image) can later replace GroundTruthDetector without
changing the robot side.

Run from the project folder (conveyor + spawner + cameras + perception):
    .\\project\\scripts\\run.ps1 project\\simulation\\cmaera_model.py
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from camera import RESOLUTION, CameraStation

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DETECTION_HZ = 5.0  # detection cycles per second of simulation time, per camera
MIN_PIXELS = 400  # ignore slivers smaller than this (pixels)
TOP_SURFACE_PERCENTILE = 1  # depth percentile taken as the object's highest point
TOP_BAND_M = 0.02  # pixels within this of the highest point form the "top surface" (pick area)
OCCLUSION_MIN_PIXELS = 30  # border pixels of a closer object needed to call this object occluded

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "detections"  # project/data/detections
SAVE_ANNOTATED_EVERY = 0  # save every Nth annotated frame per camera as PNG (0 = off)
KEEP_HISTORY = 50  # detection frames kept in memory per camera

SHOW_DETECTION_WINDOWS = True
DISPLAY_SIZE = (640, 480)  # size of the live annotated image in each window
BOX_COLOR = (0, 255, 0)
PARTIAL_BOX_COLOR = (255, 170, 0)  # not pickable yet: cut by the frame edge or covered by another object
TEXT_COLOR = (255, 255, 255)


# ---------------------------------------------------------------------------
# Detection data (the contract with the robot)
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    camera: int  # 1-based camera number
    frame: int
    sim_time: float  # s, when the image was taken
    instance: str  # prim name, e.g. "Obj_0012" (unique while the object is on the belt)
    object_id: int  # 1..100
    name: str  # e.g. "box_017"
    kind: str  # e.g. "box"
    bbox_xyxy: tuple[int, int, int, int]  # pixels (u_min, v_min, u_max, v_max)
    centroid_px: tuple[float, float]  # pixels (u, v) of the visible mask
    pixel_area: int
    camera_xyz: tuple[float, float, float]  # m, pick point in camera frame (x right, y down, z forward)
    world_xyz: tuple[float, float, float]  # m, pick point in world frame
    depth_m: float  # m, distance from the camera to the object's top surface
    height_above_belt_m: float
    yaw_deg: float  # orientation of the object's long axis on the belt, 0..180 from world +x
    size_m: tuple[float, float]  # m, extent along world x, along world y (top-down)
    fully_visible: bool  # False if the object touches the frame edge
    occluded_by: list[str] = field(default_factory=list)  # objects lying over / in front of this one

    @property
    def pickable(self) -> bool:
        """Fully in frame and nothing on top of it: its pick point is reliable."""
        return self.fully_visible and not self.occluded_by

    def predicted_world_xyz(self, now: float, belt_speed: float) -> tuple[float, float, float]:
        """Where the pick point is at time `now`, if it moved with the belt since the image."""
        x, y, z = self.world_xyz
        return (x + belt_speed * (now - self.sim_time), y, z)


@dataclass
class DetectionFrame:
    camera: int
    frame: int
    sim_time: float
    belt_speed: float
    detections: list[Detection] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "camera": self.camera,
            "frame": self.frame,
            "sim_time": round(self.sim_time, 4),
            "belt_speed": round(self.belt_speed, 4),
            "detections": [asdict(d) for d in self.detections],
        }


class DetectionStore:
    """Where the robot gets its data: latest frame per camera, short history, files on disk."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        log = self.data_dir / "detections.jsonl"
        self._latest_name = "latest.json"
        if log.exists():  # keep one previous run, like the spawn logger
            previous = self.data_dir / "detections.previous.jsonl"
            try:
                previous.unlink(missing_ok=True)
                log.rename(previous)
            except PermissionError:  # another simulation still has it open: use this run's own files
                tag = f"pid{os.getpid()}"
                log = self.data_dir / f"detections.{tag}.jsonl"
                self._latest_name = f"latest.{tag}.json"
                print(f"[DetectionStore] WARNING: detections.jsonl is open in another process "
                      f"(is another simulation still running?). Writing {log.name} / {self._latest_name}.")
        self._log = open(log, "w", encoding="utf-8")
        self._latest: dict[int, DetectionFrame] = {}
        self._history: dict[int, list[DetectionFrame]] = {}

    def add(self, frame: DetectionFrame) -> None:
        self._latest[frame.camera] = frame
        hist = self._history.setdefault(frame.camera, [])
        hist.append(frame)
        del hist[:-KEEP_HISTORY]
        record = frame.to_dict()
        self._log.write(json.dumps(record) + "\n")
        self._log.flush()
        with open(self.data_dir / self._latest_name, "w", encoding="utf-8") as f:
            json.dump({str(c): fr.to_dict() for c, fr in sorted(self._latest.items())}, f, indent=1)

    def latest(self, camera: int) -> DetectionFrame | None:
        return self._latest.get(camera)

    def history(self, camera: int) -> list[DetectionFrame]:
        return list(self._history.get(camera, []))

    def targets(self, camera: int, now: float, belt_speed: float, pickable_only: bool = True) -> list[dict]:
        """Pick targets from the camera's newest frame, positions moved forward to `now`.

        pickable_only: skip objects cut by the frame edge or covered by another object
        (the covering object is reported first; pick it, then this one becomes pickable).
        """
        frame = self._latest.get(camera)
        if frame is None:
            return []
        out = []
        for d in frame.detections:
            if pickable_only and not d.pickable:
                continue
            out.append({
                "instance": d.instance, "object_id": d.object_id, "name": d.name, "kind": d.kind,
                "world_xyz": d.predicted_world_xyz(now, belt_speed), "yaw_deg": d.yaw_deg,
                "size_m": d.size_m, "seen_at": d.sim_time,
            })
        return out

    def close(self) -> None:
        self._log.close()


# ---------------------------------------------------------------------------
# Ground-truth detector for one camera
# ---------------------------------------------------------------------------
class GroundTruthDetector:
    """Turns the simulator's segmentation + depth into Detections for one camera station."""

    def __init__(self, station: CameraStation, belt_top_z: float):
        import omni.replicator.core as rep

        self.station = station
        self.camera_no = station.index + 1
        self.belt_top_z = belt_top_z
        self.frame_no = 0
        self.render_product = rep.create.render_product(station.camera_path, RESOLUTION)
        self.annotators = {}
        for name in ("rgb", "instance_id_segmentation_fast", "distance_to_image_plane"):
            ann = rep.AnnotatorRegistry.get_annotator(name)
            ann.attach([self.render_product])
            self.annotators[name] = ann
        self._object_info: dict[str, tuple[str, int, str, str] | None] = {}  # prim path -> object info

    def _object_for(self, prim_path: str, stage) -> tuple[str, int, str, str] | None:
        """Walk up from a part prim to the object root that carries customData object_id."""
        if prim_path not in self._object_info:
            prim = stage.GetPrimAtPath(prim_path)
            info = None
            while prim and prim.IsValid() and str(prim.GetPath()) != "/":
                oid = prim.GetCustomDataByKey("object_id")
                if oid is not None:
                    info = (prim.GetName(), int(oid), str(prim.GetCustomDataByKey("object_name")),
                            str(prim.GetCustomDataByKey("object_kind")))
                    break
                prim = prim.GetParent()
            self._object_info[prim_path] = info
        return self._object_info[prim_path]

    def detect(self, sim_time: float, belt_speed: float) -> tuple[DetectionFrame, np.ndarray | None]:
        import isaacsim.core.experimental.utils.stage as stage_utils

        stage = stage_utils.get_current_stage(backend="usd")
        self.frame_no += 1
        frame = DetectionFrame(self.camera_no, self.frame_no, sim_time, belt_speed)

        rgb = np.asarray(self.annotators["rgb"].get_data())
        seg_out = self.annotators["instance_id_segmentation_fast"].get_data()
        depth = np.asarray(self.annotators["distance_to_image_plane"].get_data())
        if rgb.size == 0 or depth.size == 0 or not isinstance(seg_out, dict):
            return frame, None  # renderer not ready yet
        seg = np.asarray(seg_out["data"])
        id_to_path = seg_out.get("info", {}).get("idToLabels", {})

        # Group segmentation ids by object (an object has one id per part).
        objects: dict[str, tuple] = {}
        sid_to_obj: dict[int, int] = {}
        for sid, path in id_to_path.items():
            info = self._object_for(str(path), stage)
            if info is not None:
                if info[0] not in objects:
                    objects[info[0]] = info
                sid_to_obj[int(sid)] = list(objects).index(info[0])
        if not objects:
            return frame, rgb
        infos = list(objects.values())

        # One pass over the image: segmentation id -> object index, then group pixels by object.
        lut = np.full(int(max(int(seg.max()), max(sid_to_obj))) + 1, -1, dtype=np.int32)
        for sid, k_obj in sid_to_obj.items():
            lut[sid] = k_obj
        obj_idx = lut[seg]
        vs_all, us_all = np.nonzero(obj_idx >= 0)
        labels = obj_idx[vs_all, us_all]
        order = np.argsort(labels, kind="stable")
        labels, vs_all, us_all = labels[order], vs_all[order], us_all[order]
        ds_all = depth[vs_all, us_all]
        bounds = np.searchsorted(labels, np.arange(len(infos) + 1))

        k = self.station.intrinsics
        cam_x, cam_y, cam_z = self.station.position
        h, w = seg.shape[:2]
        for k_obj, info in sorted(enumerate(infos), key=lambda e: e[1][0]):
            sl = slice(bounds[k_obj], bounds[k_obj + 1])
            vs, us, d = vs_all[sl], us_all[sl], ds_all[sl]
            area = int(vs.size)
            if area < MIN_PIXELS:
                continue
            instance = info[0]
            u_min, u_max, v_min, v_max = int(us.min()), int(us.max()), int(vs.min()), int(vs.max())

            finite = np.isfinite(d)
            if not finite.any():
                continue
            us_f, vs_f, d_f = us[finite], vs[finite], d[finite]
            d_top = float(np.percentile(d_f, TOP_SURFACE_PERCENTILE))

            # Pick point: centre of the top surface. Only pixels within TOP_BAND_M of the highest
            # point are used (side faces of off-centre objects would pull it sideways), and each
            # pixel is back-projected with its own depth.
            top = d_f <= d_top + TOP_BAND_M
            u_t, v_t, d_t = us_f[top], vs_f[top], d_f[top]
            xs_c = (u_t - k.cx) / k.fx * d_t
            ys_c = (v_t - k.cy) / k.fy * d_t
            xc, yc, zc = float(xs_c.mean()), float(ys_c.mean()), float(d_t.mean())
            u_c, v_c = float(u_t.mean()), float(v_t.mean())  # pick point in the image
            # Camera looks straight down, unrotated: image right = world +x, image down = world -y.
            world = (cam_x + xc, cam_y - yc, cam_z - zc)

            # Yaw from the whole mask's principal axis (image (du, dv) -> world (du, -dv)).
            du, dv = us - us.mean(), vs - vs.mean()
            cov = np.cov(np.stack([du, dv])) if area > 2 else np.eye(2)
            evals, evecs = np.linalg.eigh(cov)
            major = evecs[:, int(np.argmax(evals))]
            yaw = math.degrees(math.atan2(-major[1], major[0])) % 180.0

            size = ((u_max - u_min + 1) / k.fx * d_top, (v_max - v_min + 1) / k.fy * d_top)
            touches_edge = u_min <= 0 or v_min <= 0 or u_max >= w - 1 or v_max >= h - 1

            # Occlusion: another object, closer to the camera than our top surface, borders our mask.
            r0, r1 = max(v_min - 2, 0), min(v_max + 3, h)
            c0, c1 = max(u_min - 2, 0), min(u_max + 3, w)
            sub_idx, sub_d = obj_idx[r0:r1, c0:c1], depth[r0:r1, c0:c1]
            own = sub_idx == k_obj
            ring = np.zeros_like(own)
            ring[1:, :] |= own[:-1, :]
            ring[:-1, :] |= own[1:, :]
            ring[:, 1:] |= own[:, :-1]
            ring[:, :-1] |= own[:, 1:]
            ring &= ~own
            covering = ring & (sub_idx >= 0) & (sub_d < d_top + TOP_BAND_M)
            occluded_by = sorted({infos[j][0] for j, n in zip(*np.unique(sub_idx[covering], return_counts=True))
                                  if n >= OCCLUSION_MIN_PIXELS})

            frame.detections.append(Detection(
                camera=self.camera_no, frame=self.frame_no, sim_time=sim_time,
                instance=instance, object_id=info[1], name=info[2], kind=info[3],
                bbox_xyxy=(u_min, v_min, u_max, v_max), centroid_px=(round(u_c, 1), round(v_c, 1)),
                pixel_area=area,
                camera_xyz=tuple(round(v, 4) for v in (xc, yc, zc)),
                world_xyz=tuple(round(v, 4) for v in world),
                depth_m=round(zc, 4), height_above_belt_m=round(world[2] - self.belt_top_z, 4),
                yaw_deg=round(yaw, 1), size_m=tuple(round(v, 3) for v in size),
                fully_visible=not touches_edge,
                occluded_by=occluded_by,
            ))
        return frame, rgb


# ---------------------------------------------------------------------------
# Drawing + live windows
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _font(size: int):
    from PIL import ImageFont

    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(rgb: np.ndarray, frame: DetectionFrame, size: tuple[int, int] | None = None) -> np.ndarray:
    """Draw boxes, labels and world positions on the camera image. Returns RGBA uint8.

    size: output (width, height); the image is resized first, so drawing a small preview is cheap.
    """
    from PIL import Image, ImageDraw

    h, w = rgb.shape[:2]
    sx = sy = 1.0
    if size and size != (w, h):
        sx, sy = size[0] / w, size[1] / h
        step = w // size[0]
        if w % size[0] == 0 and h % size[1] == 0 and h // size[1] == step:
            img = Image.fromarray(np.ascontiguousarray(rgb[::step, ::step, :3]).astype(np.uint8))  # fast exact downscale
        else:
            img = Image.fromarray(rgb[:, :, :3].astype(np.uint8)).resize(size)
    else:
        img = Image.fromarray(rgb[:, :, :3].astype(np.uint8))
    img = img.convert("RGBA")
    draw = ImageDraw.Draw(img)
    scale = img.width / 1920
    font, small = _font(max(11, int(30 * scale))), _font(max(10, int(24 * scale)))
    lw = max(2, int(4 * scale))
    for d in frame.detections:
        color = BOX_COLOR if d.pickable else PARTIAL_BOX_COLOR
        b = d.bbox_xyxy
        draw.rectangle((b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy), outline=color, width=lw)
        u, v = d.centroid_px[0] * sx, d.centroid_px[1] * sy
        r = max(4, int(8 * scale))
        draw.line([(u - 2 * r, v), (u + 2 * r, v)], fill=color, width=lw)
        draw.line([(u, v - 2 * r), (u, v + 2 * r)], fill=color, width=lw)
        x, y, z = d.world_xyz
        label = f"#{d.object_id} {d.name}"
        pos = f"x={x:.3f} y={y:+.3f} z={z:.3f}  yaw={d.yaw_deg:.0f}"
        tx, ty = b[0] * sx, max(0, b[1] * sy - int(64 * scale))
        draw.rectangle([tx, ty, tx + int(560 * scale), ty + int(62 * scale)], fill=(0, 0, 0, 170))
        draw.text((tx + 4, ty + 2), label, fill=color, font=font)
        draw.text((tx + 4, ty + int(34 * scale)), pos, fill=TEXT_COLOR, font=small)
    header = f"Camera {frame.camera}  t={frame.sim_time:.2f}s  objects={len(frame.detections)}  belt={frame.belt_speed:+.2f} m/s"
    draw.rectangle([0, 0, int(1100 * scale), int(44 * scale)], fill=(0, 0, 0, 190))
    draw.text((8, 4), header, fill=TEXT_COLOR, font=font)
    return np.asarray(img)


class DetectionWindow:
    """omni.ui window showing the annotated camera feed + a text list of detections."""

    def __init__(self, camera_no: int):
        import omni.ui as ui

        self.provider = ui.ByteImageProvider()
        self.window = ui.Window(f"Detections - Camera {camera_no}", width=DISPLAY_SIZE[0] + 20,
                                height=DISPLAY_SIZE[1] + 200)
        with self.window.frame:
            with ui.VStack(spacing=4):
                ui.ImageWithProvider(self.provider, width=DISPLAY_SIZE[0], height=DISPLAY_SIZE[1])
                with ui.ScrollingFrame(height=170):
                    self.text = ui.Label("waiting for frames...", word_wrap=True, alignment=ui.Alignment.LEFT_TOP)

    def show(self, annotated_small: np.ndarray, frame: DetectionFrame) -> None:
        """annotated_small: RGBA image already at DISPLAY_SIZE (see annotate(size=...))."""
        self.provider.set_data_array(np.ascontiguousarray(annotated_small), [DISPLAY_SIZE[0], DISPLAY_SIZE[1]])
        lines = [
            f"{d.instance}  #{d.object_id:<3} {d.name:<13} world=({d.world_xyz[0]:.3f}, {d.world_xyz[1]:+.3f}, "
            f"{d.world_xyz[2]:.3f})  cam=({d.camera_xyz[0]:+.3f}, {d.camera_xyz[1]:+.3f}, {d.camera_xyz[2]:.3f})  "
            f"yaw={d.yaw_deg:.0f}{'' if d.fully_visible else '  [partial]'}"
            f"{'  [under ' + ','.join(d.occluded_by) + ']' if d.occluded_by else ''}"
            for d in frame.detections
        ]
        self.text.text = "\n".join(lines) or "no objects in view"


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------
class PerceptionSystem:
    """Runs a detector per camera at DETECTION_HZ, stores results, updates the windows."""

    def __init__(self, stations: list[CameraStation], conveyor, show_windows: bool = SHOW_DETECTION_WINDOWS):
        self.conveyor = conveyor
        self.detectors = [GroundTruthDetector(s, conveyor.top_z) for s in stations]
        self.store = DetectionStore()
        self.windows = [DetectionWindow(d.camera_no) for d in self.detectors] if show_windows else []
        self.period = 1.0 / DETECTION_HZ
        self._next_time = 0.0
        self.cycles = 0
        self.compute_seconds = 0.0

    def update(self, sim_time: float) -> None:
        if sim_time < self._next_time:
            return
        self._next_time = sim_time + self.period
        t0 = time.perf_counter()
        speed = self.conveyor.get_speed()
        for i, det in enumerate(self.detectors):
            frame, rgb = det.detect(sim_time, speed)
            if rgb is None:
                continue
            self.store.add(frame)
            if self.windows:
                self.windows[i].show(annotate(rgb, frame, size=DISPLAY_SIZE), frame)
            if SAVE_ANNOTATED_EVERY and frame.frame % SAVE_ANNOTATED_EVERY == 0:
                from PIL import Image

                out = self.store.data_dir / "frames"
                out.mkdir(exist_ok=True)
                Image.fromarray(annotate(rgb, frame)).save(out / f"cam{frame.camera}_{frame.frame:05d}.png")
        self.cycles += 1
        self.compute_seconds += time.perf_counter() - t0

    def close(self) -> None:
        self.store.close()


if __name__ == "__main__":
    import sys

    headless = "--headless" in sys.argv
    if headless:
        sys.argv.remove("--headless")
    run_seconds = None
    for a in list(sys.argv):
        if a.startswith("--seconds="):
            run_seconds = float(a.split("=", 1)[1])
            sys.argv.remove(a)

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": headless})

    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
    from isaacsim.core.simulation_manager import SimulationManager

    import camera as camera_mod
    import spawner as spawner_mod
    from conveyor import build_conveyor, create_speed_window

    camera_mod.print_layout()
    stage_utils.create_new_stage()
    conveyor = build_conveyor()
    stations = camera_mod.build_camera_stations(show_viewports=False)

    control_window = None
    if not headless:
        control_window = create_speed_window(conveyor)
        mid = (camera_mod.CAMERA_XS[0] + camera_mod.CAMERA_XS[-1]) / 2
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[mid - 8.0, -7.0, 4.5], target=[mid, 0.0, 1.0])

    SimulationManager.set_physics_dt(spawner_mod.PHYSICS_DT)
    app_utils.play()
    simulation_app.update()

    spawner = spawner_mod.Spawner(conveyor)
    perception = PerceptionSystem(stations, conveyor, show_windows=SHOW_DETECTION_WINDOWS and not headless)
    last_t = SimulationManager.get_simulation_time()
    try:
        while simulation_app.is_running():
            SimulationManager.step()
            RenderingManager.render()
            simulation_app.update()
            t = SimulationManager.get_simulation_time()
            spawner.update(t, t - last_t)
            perception.update(t)
            last_t = t
            if run_seconds is not None and t >= run_seconds:
                break
    finally:
        spawner.close()
        perception.close()
    print(f"perception done: cycles={perception.cycles}, "
          f"avg {1000 * perception.compute_seconds / max(1, perception.cycles):.0f} ms per cycle (3 cameras)")
    simulation_app.close()
