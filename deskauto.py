"""DeskMate automatic pickup and encoder-based return."""
import contextlib
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from http.server import ThreadingHTTPServer

import numpy as np

from depth_view import Preview
from deskvision import detect, encode, rgbd_frames, vision_settings
from robot import (
    DemoError, FeedbackError, Grasp, Nano, Robot, check_feedback, check_voltage,
    encoder_counts, pi_voltage_alarm, read_calibration,
)

PAGE = b"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeskMate</title>
<style>
body{background:#161a1d;color:#f2f2ec;font:16px system-ui;margin:0 auto;padding:24px;max-width:1050px}
h1{margin:0 0 14px}h2{font-size:1.25rem;margin:0}
main{display:grid;grid-template-columns:2fr 1fr;gap:20px}img{width:100%;background:#252b2e;min-height:150px}
aside{padding:14px;background:#252b2e;border-top:3px solid #ff9a42}
p{margin:.65rem 0}ol{padding-left:1.5em;overflow-wrap:anywhere}li{padding:.25em}
@media(max-width:800px){main{grid-template-columns:1fr}}
</style>
<h1>DeskMate</h1>
<main><div><img id="camera" alt="Live D435 color preview"></div>
<aside><h2 id="stage">Waiting for DeskMate</h2><p id="detail"></p><p id="target"></p>
<p id="obstacle"></p><p id="pose"></p><p id="grip"></p><ol id="events" reversed></ol></aside></main>
<script>
const write = (id, value) => document.getElementById(id).textContent = value;
const metric = n => (n * 100).toFixed(1) + ' cm';
let live = false;
let busy = false;
let misses = 0;
async function refresh() {
  if (busy) return;
  busy = true;
  try {
    const response = await fetch('/status.json', {cache: 'no-store', signal: AbortSignal.timeout(6000)});
    if (!response.ok) throw Error();
    const s = await response.json();
    misses = 0;
    write('stage', s.stage.replaceAll('_', ' '));
    write('detail', s.detail);
    const t = s.target;
    write('target', s.camera !== 'live' ? 'Camera: ' + s.camera :
      t && t.xyz ? 'Target detected | Depth Z ' + metric(t.xyz[2]) +
      (t.body ? ' | Offset ' + metric(Math.abs(t.lateral_m)) +
        (t.lateral_m >= 0 ? ' left' : ' right') + ' | To grip ' + metric(t.to_grip_m) :
        ' | Camera offset ' + metric(Math.abs(t.xyz[0])) + (t.xyz[0] >= 0 ? ' right' : ' left')) :
      !t ? 'Target waiting for camera' : t.code === 'target_absent' ? 'Target not detected' :
      'Target unconfirmed | ' + t.code.replace(/^target_/, '').replaceAll('_', ' '));
    const o = s.obstacle;
    write('obstacle', s.camera === 'live' && o ?
      (o.xyz ? 'Obstacle: Z ' + metric(o.xyz[2]) + ' | X ' + (o.xyz[0] * 100 >= 0 ? '+' : '') + (o.xyz[0] * 100).toFixed(1) + ' cm' :
       o.code === 'target_absent' ? 'No orange obstacle detected' :
       'Obstacle unconfirmed | ' + o.code.replace(/^target_/, '').replaceAll('_', ' ')) : '');
    write('pose', s.pose ? 'From start: ' + metric(Math.hypot(s.pose[0], s.pose[1])) +
      ' | Heading: ' + (s.pose[2] * 180 / Math.PI).toFixed(1) + '\\u00b0' : '');
    write('grip', s.grip ? 'Gripper: ' + s.grip.event.replaceAll('_', ' ') +
      (s.grip.adc == null ? '' : ' | ADC ' + s.grip.adc) : '');
    // The Pi may have booted without an RTC or network. Anchor its monotonic
    // event times to the viewing device's clock, even over a direct cable.
    const bootMs = Date.now() - s.uptime_s * 1000;
    const items = s.events.slice(-8).reverse().map(e => {
      const li = document.createElement('li');
      const when = new Date(bootMs + e.at_s * 1000);
      li.textContent = when.toLocaleTimeString() + '  ' + e.detail;
      return li;
    });
    document.getElementById('events').replaceChildren(...items);
    if (!live && s.camera === 'live') document.getElementById('camera').src = '/color.mjpg?' + Date.now();
    live = s.camera === 'live';
  } catch {
    misses += 1;
    if (misses >= 3) {
      write('detail', 'Connection to DeskMate lost');
      live = false;
    }
  } finally {
    busy = false;
  }
}
refresh();
setInterval(refresh, 500);
</script>"""


@dataclass(frozen=True)
class Geometry:
    rotation: object
    translation: object
    grip_center: object
    surface_offset: float

    def cube_center(self, xyz):
        point = self.rotation @ np.asarray(xyz) + self.translation
        point[0] += self.surface_offset
        return point


def number(config, key, low, high):
    value = config.get(key)
    if type(value) not in (int, float) or not low <= value <= high:
        raise DemoError(f"Measure auto.{key} ({low}–{high}) before driving")
    return value


def array(config, key, shape):
    try:
        values = np.asarray(config.get(key), dtype=float)
    except (TypeError, ValueError) as error:
        raise DemoError(f"Invalid auto.{key}") from error
    if values.shape != shape or not np.isfinite(values).all():
        raise DemoError(f"Measure auto.{key} before driving")
    return values


def read_geometry(config):
    rotation = array(config, "camera_rotation", (3, 3))
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.01)
            or abs(np.linalg.det(rotation) - 1) > 0.01):
        raise DemoError("auto.camera_rotation must be a proper 3D rotation")
    return Geometry(rotation, array(config, "camera_translation_m", (3,)),
                    array(config, "cube_center_at_grasp_m", (3,)),
                    number(config, "cube_surface_to_center_x_m", -0.10, 0.10))


def check_auto(config):
    auto = config.get("auto")
    if not isinstance(auto, dict):
        raise DemoError("Missing auto calibration")
    required = (
        "camera_rotation", "camera_translation_m", "cube_center_at_grasp_m",
        "cube_surface_to_center_x_m", "handoff_min_m", "handoff_max_m",
        "lateral_tolerance_m", "height_tolerance_m", "max_nudge_m",
        "stop_margin_m", "step_m", "search_limit_deg", "search_step_deg",
        "max_outbound_m", "return_tolerance_m",
    )
    missing = [key for key in required if auto.get(key) is None]
    if missing:
        raise DemoError("Complete measured auto calibration: " + ", ".join(missing))
    if auto.get("arm_direction_verified") is not True:
        raise DemoError("Verify that positive counts advance toward the gripper and set auto.arm_direction_verified")
    geometry = read_geometry(auto)
    for key, low, high in (
        ("handoff_min_m", 0, 0.15), ("handoff_max_m", 0.005, 0.15),
        ("lateral_tolerance_m", 0.003, 0.06), ("height_tolerance_m", 0.005, 0.12),
        ("max_nudge_m", 0.01, 0.15), ("stop_margin_m", 0.001, 0.05),
        ("step_m", 0.01, 0.10), ("search_limit_deg", 5, 60),
        ("search_step_deg", 3, 20), ("max_outbound_m", 0.05, 1.50),
        ("return_tolerance_m", 0.015, 0.12),
    ):
        number(auto, key, low, high)
    if auto["handoff_min_m"] >= auto["handoff_max_m"]:
        raise DemoError("The handoff window must have positive width")
    if auto["handoff_max_m"] + auto["stop_margin_m"] > auto["max_nudge_m"]:
        raise DemoError("Handoff window plus stopping margin exceeds the blind travel cap")
    if auto["search_step_deg"] > auto["search_limit_deg"]:
        raise DemoError("Search step exceeds the measured sweep limit")
    turn_margin = math.degrees(2 * auto["stop_margin_m"] / (config["turn_track_mm"] / 1000))
    if turn_margin >= auto["search_limit_deg"] - 3:
        raise DemoError("Search limit leaves no room for its calibrated braking margin")
    if config["nudge_pwm"] > config["drive_pwm"]:
        raise DemoError("Final approach PWM must be at most drive PWM")
    resolution_m = 11 / encoder_counts(100, config["wheel_diameter_mm"])
    angle_resolution = math.degrees(2 * resolution_m / (config["turn_track_mm"] / 1000))
    if auto["step_m"] < resolution_m or auto["search_step_deg"] < angle_resolution:
        raise DemoError("Approach step or search turn is below Romi encoder resolution")
    if auto["handoff_max_m"] - auto["handoff_min_m"] < resolution_m:
        raise DemoError("Handoff window is narrower than Romi's movement resolution")
    return geometry, auto


class AutoPreview(Preview):
    def do_GET(self):
        route = self.path.partition("?")[0]
        if route == "/color.mjpg":
            self.path = "/depth.mjpg"
            super().do_GET()
            return
        if route == "/status.json":
            payload = json.dumps(self.server.view.snapshot(), allow_nan=False).encode()
            content_type = "application/json"
        elif route == "/":
            payload = PAGE
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        with contextlib.suppress(OSError):
            self.wfile.write(payload)


class View:
    def __init__(self, geometry=None):
        self.geometry = geometry
        self.ready = threading.Condition()
        self.frames = deque(maxlen=24)
        self.obstacles = deque(maxlen=24)
        self.events = deque(maxlen=60)
        self.stage = "Starting"
        self.detail = "Waiting for a synchronized RGB-D frame"
        self.pose = None
        self.grip = None
        self.error = None

    def report(self, stage, detail, **extra):
        entry = {"at_s": round(time.monotonic(), 3), "stage": stage, "detail": detail, **extra}
        with self.ready:
            self.stage, self.detail = stage, detail
            self.events.append(entry)
        print(json.dumps(entry, allow_nan=False), flush=True)

    def gripper(self, code, **values):
        with self.ready:
            grip = {"event": code, **values}
            if self.grip == grip:
                return
            self.grip = grip
            entry = {"at_s": round(time.monotonic(), 3), "stage": self.stage,
                     "detail": "Gripper: " + code.replace("_", " "), **self.grip}
            self.events.append(entry)
        print(json.dumps(entry, allow_nan=False), flush=True)

    def snapshot(self):
        with self.ready:
            target = None
            camera = self.error or "waiting for frames"
            if self.frames and self.error is None:
                stamp, observation = self.frames[-1]
                if time.monotonic() - stamp < 0.45:
                    camera = "live"
                    target = {"code": observation.code, "xyz": observation.xyz,
                              "depth_samples": observation.samples}
                    if self.geometry is not None and observation.xyz is not None:
                        body = self.geometry.cube_center(observation.xyz)
                        target["body"] = body.tolist()
                        target["lateral_m"] = float(body[1] - self.geometry.grip_center[1])
                        target["to_grip_m"] = float(body[0] - self.geometry.grip_center[0])
                else:
                    camera = "stale frames"
            obstacle = None
            if camera == "live" and self.obstacles:
                obs_stamp, obs_item = self.obstacles[-1]
                if time.monotonic() - obs_stamp < 0.45:
                    obstacle = {"code": obs_item.code, "xyz": obs_item.xyz,
                                "depth_samples": obs_item.samples}
            return {"stage": self.stage, "detail": self.detail, "camera": camera,
                    "uptime_s": round(time.monotonic(), 3),
                    "pose": self.pose, "grip": self.grip, "target": target,
                    "obstacle": obstacle, "events": list(self.events)}

    def current(self):
        with self.ready:
            if self.error:
                raise DemoError(self.error)
            if not self.frames or time.monotonic() - self.frames[-1][0] >= 0.40:
                raise DemoError("Camera is not producing fresh synchronized frames")
            return self.frames[-1]


def camera_worker(server, view, vision, stop, obstacle_vision=None):
    try:
        with contextlib.closing(rgbd_frames(vision, stop)) as frames:
            for stamp, color, depth, scale, project in frames:
                observation = detect(color, depth, scale, project, vision)
                obstacle = (detect(color, depth, scale, project, obstacle_vision)
                            if obstacle_vision is not None else None)
                jpeg = encode(color, observation, obstacle=obstacle)
                with view.ready:
                    view.frames.append((stamp, observation))
                    if obstacle is not None:
                        view.obstacles.append((stamp, obstacle))
                    view.ready.notify_all()
                with server.ready:
                    server.jpeg = jpeg
                    server.sequence += 1
                    server.ready.notify_all()
    except Exception as error:
        with view.ready:
            view.error = f"RGB-D camera: {error}"
            view.ready.notify_all()
        print(view.error, flush=True)


class _PreviewServer(ThreadingHTTPServer):
    allow_reuse_address = True


@contextlib.contextmanager
def preview(view, vision, host="127.0.0.1", port=8080, obstacle_vision=None):
    stop = threading.Event()
    with _PreviewServer((host, port), AutoPreview) as server:
        server.view = view
        server.ready = threading.Condition()
        server.sequence = 0
        server.jpeg = b""
        web = threading.Thread(target=server.serve_forever, daemon=True)
        camera = threading.Thread(target=camera_worker, args=(server, view, vision, stop, obstacle_vision), daemon=True)
        web.start()
        camera.start()
        shown_host = "127.0.0.1" if host == "127.0.0.1" else "<pi-ip>"
        print(f"RGB preview and task status: http://{shown_host}:{port}/ "
              f"(and http://127.0.0.1:{port}/ via SSH tunnel)", flush=True)
        try:
            yield
        finally:
            stop.set()
            server.shutdown()
            camera.join(timeout=2.5)
            web.join(timeout=1)


def angle(value):
    return math.atan2(math.sin(value), math.cos(value))


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def integrate(self, left_m, right_m, track_m):
        delta = (right_m - left_m) / track_m
        midpoint = self.yaw + delta / 2
        arc = (right_m + left_m) / 2
        chord = arc * math.sin(delta / 2) / (delta / 2) if delta else arc
        self.x += chord * math.cos(midpoint)
        self.y += chord * math.sin(midpoint)
        self.yaw = angle(self.yaw + delta)

    def world(self, point):
        x, y, z = point
        return (self.x + x * math.cos(self.yaw) - y * math.sin(self.yaw),
                self.y + x * math.sin(self.yaw) + y * math.cos(self.yaw), z)

    def body(self, point):
        x, y, z = point
        x, y = x - self.x, y - self.y
        return (x * math.cos(self.yaw) + y * math.sin(self.yaw),
                -x * math.sin(self.yaw) + y * math.cos(self.yaw), z)


class Pickup:
    def __init__(self, robot, nano, config, geometry, auto, view, voltage_alarm=None):
        self.robot = robot
        self.voltage_alarm = voltage_alarm
        self.nano = nano
        self.config = config
        self.geometry = geometry
        self.auto = auto
        self.view = view
        self.grasp = Grasp(robot, nano, config, notify=view.gripper, guard=self.guard)
        diameter = config["wheel_diameter_mm"]
        self.counts_per_m = (12 * 3952 / 33) * 1000 / (math.pi * diameter)
        self.track = config["turn_track_mm"] / 1000
        self.min_step = 11 / self.counts_per_m
        self.min_yaw = 2 * self.min_step / self.track
        self.pose = Pose()
        self.outbound = 0.0
        self.deadline = time.monotonic() + 100

    def guard(self):
        if time.monotonic() > self.deadline:
            raise DemoError("Automatic mission timed out")
        check_voltage(self.voltage_alarm)
        self.view.current()
        try:
            check_feedback(self.nano.latest())
        except FeedbackError:
            self.view.gripper("feedback_lost")
            raise

    def hold_guard(self):
        self.guard()
        self.grasp.watch(timeout=0)

    def settle(self, seconds, guard):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            guard()
            time.sleep(0.03)

    def stable(self, after, timeout=1.15, allow_absent=False):
        deadline = time.monotonic() + timeout
        last_stamp = after
        stable = deque(maxlen=5)
        reason = "target_absent"
        while time.monotonic() < deadline:
            self.guard()
            with self.view.ready:
                frames = [frame for frame in self.view.frames if frame[0] > last_stamp]
                if not frames:
                    self.view.ready.wait(timeout=0.04)
                    continue
            for stamp, observation in frames:
                last_stamp = stamp
                reason = observation.code
                if observation.xyz is None or time.monotonic() - stamp > 0.40:
                    stable.clear()
                    continue
                stable.append((stamp, self.geometry.cube_center(observation.xyz)))
                if len(stable) == 5:
                    coordinates = np.array([frame[1] for frame in stable])
                    allowed_spread = min(0.025, self.auto["lateral_tolerance_m"])
                    if np.max(np.ptp(coordinates, axis=0)) <= allowed_spread:
                        return stamp, np.median(coordinates, axis=0)
                reason = "unstable_target"
        if allow_absent:
            return None
        raise DemoError(f"Target lost or unreliable before handoff: {reason}")

    def drive(self, left_m, right_m, pwm, guard, progress=None):
        guard()
        left, right = round(left_m * self.counts_per_m), round(right_m * self.counts_per_m)
        actual_left, actual_right = self.robot.move(left, right, pwm, guard, progress=progress)
        self.pose.integrate(actual_left / self.counts_per_m, actual_right / self.counts_per_m, self.track)
        with self.view.ready:
            self.view.pose = (self.pose.x, self.pose.y, self.pose.yaw)
        return actual_left / self.counts_per_m, actual_right / self.counts_per_m

    def turn(self, radians, guard):
        if abs(radians) >= self.min_yaw:
            travel = radians * self.track / 2
            self.drive(-travel, travel, self.config["turn_pwm"], guard)

    def search(self):
        self.view.report("Searching", "Scanning for the orange cube")
        found = self.stable(time.monotonic(), allow_absent=True)
        if found is not None:
            return found
        limit = math.radians(self.auto["search_limit_deg"])
        step = math.radians(self.auto["search_step_deg"])
        sweep = limit - 2 * self.auto["stop_margin_m"] / self.track
        for goal in (sweep, -sweep):
            for _ in range(45):
                remaining = goal - self.pose.yaw
                if abs(remaining) < self.min_yaw:
                    break
                self.turn(math.copysign(min(step, abs(remaining)), remaining), self.guard)
                if abs(self.pose.yaw) > limit:
                    raise DemoError("Search reached the calibrated yaw limit")
                found = self.stable(time.monotonic(), timeout=0.55, allow_absent=True)
                if found is not None:
                    return found
            else:
                raise DemoError("Search turn did not settle at its planned angle")
        raise DemoError("Search ended: no stable orange cube inside the calibrated sweep")

    def approach(self, found):
        self.view.report("Aligning", "Using the orange cube and registered depth to approach")
        last_valid = found[0]

        def tracking_guard():
            nonlocal last_valid
            self.guard()
            stamp, sighting = self.view.current()
            if sighting.xyz is not None:
                last_valid = stamp
            elif time.monotonic() - last_valid > 0.30:
                raise DemoError(f"Target lost before handoff: {sighting.code}")

        for _ in range(80):
            stamp, point = found
            forward, lateral, height = point - self.geometry.grip_center
            if abs(height) > self.auto["height_tolerance_m"]:
                raise DemoError("Detected point is outside the calibrated tabletop height")
            if forward < self.auto["handoff_min_m"]:
                raise DemoError("Target is closer than the calibrated handoff window")
            bearing = math.atan2(lateral, max(point[0], 0.001))
            if abs(lateral) > self.auto["lateral_tolerance_m"]:
                if abs(bearing) < self.min_yaw:
                    bearing = math.copysign(self.min_yaw, bearing)
                self.turn(max(-0.18, min(0.18, bearing)), self.guard)
            elif forward <= self.auto["handoff_max_m"]:
                return stamp, self.pose.world(point)
            else:
                # Aim toward the middle of the handoff window. The final fix is
                # always reacquired after the wheels have settled.
                middle = (self.auto["handoff_min_m"] + self.auto["handoff_max_m"]) / 2
                step = min(self.auto["step_m"], max(self.min_step, forward - middle))
                if self.outbound + step + self.auto["stop_margin_m"] > self.auto["max_outbound_m"]:
                    raise DemoError("Outbound travel limit reached before handoff")
                travel = self.drive(step, step, self.config["drive_pwm"], tracking_guard)
                self.outbound += max(abs(travel[0]), abs(travel[1]))
            found = self.stable(time.monotonic())
            last_valid = found[0]
        raise DemoError("Could not align within the approach step limit")

    def nudge(self, target):
        point = np.array(self.pose.body(target))
        forward, lateral, height = point - self.geometry.grip_center
        cap, margin = self.auto["max_nudge_m"], self.auto["stop_margin_m"]
        if (not self.auto["handoff_min_m"] <= forward <= self.auto["handoff_max_m"]
                or abs(lateral) > self.auto["lateral_tolerance_m"]
                or abs(height) > self.auto["height_tolerance_m"]
                or forward + margin > cap):
            raise DemoError("Last stable target is outside the calibrated gripper corridor")
        if self.outbound + forward + margin > self.auto["max_outbound_m"]:
            raise DemoError("Final approach would exceed the outbound travel limit")
        self.view.report("Final_approach", f"Encoder nudge {forward * 100:.1f} cm",
                         planned_m=float(forward), cap_m=cap)
        if forward < self.min_step:
            if forward > margin:
                raise DemoError("Remaining travel is below encoder resolution")
            return

        def progress(left, right):
            left_m, right_m = left / self.counts_per_m, right / self.counts_per_m
            if max(abs(left_m), abs(right_m)) > cap - margin:
                raise DemoError("Final approach reached its braking limit")
            if abs(left_m - right_m) / self.track > 0.13:
                raise DemoError("Wheels diverged during the final approach")
            if min(left, right) < -10:
                raise DemoError("A wheel moved in reverse during the final approach")

        left, right = self.drive(forward, forward, self.config["nudge_pwm"], self.guard,
                                 progress=progress)
        self.view.report("Final_approach", f"Travelled {(left + right) * 50:.1f} cm",
                         actual_left_m=left, actual_right_m=right)
        if max(abs(left), abs(right)) > cap:
            raise DemoError("Measured final travel exceeded its cap")
        if abs(forward - (left + right) / 2) > max(margin, self.min_step):
            raise DemoError("Final approach did not reach the calibrated grasp point")

    def return_to_start(self):
        self.view.report("U_turn", "Turning 180 degrees with the cube held")
        self.turn(math.pi, self.hold_guard)
        self.view.report("Returning", "Driving toward the encoder origin")
        tolerance = self.auto["return_tolerance_m"]
        for _ in range(45):
            self.hold_guard()
            distance = math.hypot(self.pose.x, self.pose.y)
            if distance <= tolerance:
                self.settle(0.35, self.hold_guard)
                self.view.report("Complete", f"Stopped {distance * 100:.1f} cm from encoder origin",
                                 encoder_error_m=distance)
                return
            if distance > self.auto["max_outbound_m"] + 0.05:
                raise DemoError("Return pose is outside the calibrated travel limit")
            bearing = angle(math.atan2(-self.pose.y, -self.pose.x) - self.pose.yaw)
            if abs(bearing) > max(0.10, self.min_yaw):
                self.turn(bearing, self.hold_guard)
            else:
                step = min(distance, 0.15)
                self.drive(step, step, self.config["drive_pwm"], self.hold_guard)
        raise DemoError("Return step limit reached")

    def run(self):
        cfg = self.config
        self.view.report("Transport_pose", "Raising the arm and setting the approach pitch")
        self.robot.axis("lift", cfg["lift_up_us"], self.guard)
        self.settle(0.40, self.guard)
        self.robot.axis("pitch", cfg["pitch_pickup_us"], self.guard)
        self.settle(0.35, self.guard)
        stamp, target = self.approach(self.search())
        self.guard()
        if time.monotonic() - stamp > 0.40:
            raise DemoError("The last stable target expired before handoff")
        self.view.report("Handoff", "Stopped at the calibrated pickup window",
                         target_world_m=list(map(float, target)))
        self.view.report("Lowering_arm", "Lowering the lift for pickup")
        self.robot.axis("lift", cfg["lift_down_us"], self.guard)
        self.settle(0.40, self.guard)
        self.view.report("Opening_gripper", "Opening to the calibrated position")
        self.robot.axis("gripper", cfg["gripper_open_us"], self.guard)
        self.settle(0.35, self.guard)
        self.grasp.verify_open()
        self.nudge(target)
        self.view.report("Closing_gripper", "Checking the commanded and measured jaw positions")
        self.grasp.close()
        self.view.report("Tilting", "Tilting the held cube up slightly")
        self.robot.axis("pitch", cfg["pitch_up_us"], self.hold_guard)
        self.settle(0.40, self.hold_guard)
        self.view.report("Lifting", "Raising the held cube")
        self.robot.axis("lift", cfg["lift_up_us"], self.hold_guard)
        self.settle(0.40, self.hold_guard)
        self.return_to_start()


def wait_for_camera(view):
    end = time.monotonic() + 18
    with view.ready:
        while not view.frames and not view.error and time.monotonic() < end:
            view.ready.wait(timeout=0.25)
    view.current()


def run_auto(options):
    raw = {}
    if options.config.exists():
        raw = json.loads(options.config.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise DemoError("Calibration must be a JSON object")
    elif not options.preview_only:
        raise DemoError(f"Calibration file missing: {options.config}")
    vision = vision_settings(raw.get("vision", {}))
    try:
        geometry = read_geometry(raw.get("auto", {}))
    except (DemoError, AttributeError):
        geometry = None
    view = View(geometry)
    with preview(view, vision):
        exit_code = 0
        try:
            wait_for_camera(view)
            if options.preview_only:
                view.report("Preview", "Orange cube localization for static checks")
            else:
                voltage_alarm = pi_voltage_alarm()
                check_voltage(voltage_alarm)
                config = read_calibration(options.config, mode="auto")
                geometry, auto = check_auto(config)
                from serial import Serial
                from smbus2 import SMBus, i2c_msg
                with SMBus(1) as bus, Serial(options.nano, 115200, timeout=0, exclusive=True) as stream:
                    robot = Robot(bus, i2c_msg, require_auto=True)
                    nano = Nano(stream)
                    check_feedback(nano.latest(timeout=5))
                    view.report("Ready", "Clear the measured course and press Enter in the Pi terminal")
                    input("Enter to start one pickup, Ctrl+C to cancel: ")
                    view.current()
                    check_feedback(nano.refresh(timeout=1))
                    try:
                        Pickup(robot, nano, config, geometry, auto, view, voltage_alarm).run()
                    except (Exception, KeyboardInterrupt):
                        try:
                            robot.stop()
                        except (OSError, DemoError) as error:
                            print(f"STOP acknowledgement unavailable: {error}", flush=True)
                        raise
        except KeyboardInterrupt:
            view.report("Cancelled", "Cancelled from the Pi terminal")
            return 130
        except (DemoError, RuntimeError, OSError, ValueError, ImportError, EOFError) as error:
            view.report("Stopped", str(error))
            exit_code = 1
        if not options.preview_only or exit_code == 0:
            print("Ctrl+C closes the preview.", flush=True)
            with contextlib.suppress(KeyboardInterrupt):
                while True:
                    time.sleep(0.3)
        return exit_code
