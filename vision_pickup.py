#!/usr/bin/env python3
"""Visual 360-degree search, handoff alignment, and gyro-guided pickup."""
import argparse
import contextlib
import json
import math
import signal
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from deskauto import View, preview
from deskvision import vision_settings
from robot import (
    RELEASE_SIGNATURE, STEERING_SIGNATURES, DemoError, Nano, Robot,
    check_feedback, check_voltage, encoder_counts, pi_voltage_alarm,
)
from timed_pickup import (
    calibrated_yaw, check_start_power, clamp, close_gently, count_drive, ease_grip,
    pose_sample, record_button, restore_axis_adc, timed_drive, turn_to, wait_for_button,
)

DEFAULT_VISION_PICKUP = {
    "handoff_z_m": 0.255,
    "handoff_cam_x_m": 0.036,
    "lateral_tolerance_m": 0.015,
    "center_tolerance_m": 0.055,
    "final_approach_cm": 10.0,
    "final_approach_s": 0.5,
    "final_pwm": 80,
    "approach_step_cm": 10.0,
    "fast_step_cm": 20.0,
    "search_pwm": 56,
    "search_direction": -1,
    "max_outbound_cm": 120.0,
    "return_tolerance_cm": 3.0,
    "pwm": 100,
    "fast_pwm": 140,
    "fast_threshold_cm": 25.0,
    "decel_distance_cm": 18.0,
    "check_z_m": 0.29,
    "obstacle_center_x_m": None,
    "obstacle_lateral_margin_m": 0.15,
    "obstacle_min_z_m": 0.22,
    "obstacle_trigger_z_m": 0.34,
    "obstacle_max_z_m": 0.75,
    "obstacle_detour_deg": 45.0,
    "obstacle_detour_trim_cm": 0.0,
    "obstacle_max_leg_cm": 85.0,
    "strict_grasp_check": True,
}


def nearest_heading(current_deg, desired_deg):
    delta = (desired_deg - current_deg + 180) % 360 - 180
    return current_deg + delta


def vision_pickup_settings(raw):
    overrides = raw.get("vision_pickup") or {}
    if not isinstance(overrides, dict):
        raise DemoError("vision_pickup must be a JSON object")
    unknown = overrides.keys() - DEFAULT_VISION_PICKUP.keys()
    if unknown:
        raise DemoError("Unknown vision_pickup keys: " + ", ".join(sorted(unknown)))
    cfg = {**DEFAULT_VISION_PICKUP, **overrides}
    if not 0.08 <= cfg["handoff_z_m"] <= 0.80:
        raise DemoError("vision_pickup.handoff_z_m must be in 0.08–0.80 m")
    if not 0.003 <= cfg["lateral_tolerance_m"] <= cfg["center_tolerance_m"] <= 0.20:
        raise DemoError("vision_pickup tolerances are invalid")
    if not 1.0 <= cfg["final_approach_cm"] <= 30.0:
        raise DemoError("vision_pickup.final_approach_cm must be in 1–30 cm")
    if not 0.1 <= cfg["final_approach_s"] <= 2.5:
        raise DemoError("vision_pickup.final_approach_s must be in 0.1–2.5 s")
    if not 2.0 <= cfg["approach_step_cm"] <= cfg["fast_step_cm"] <= 35.0:
        raise DemoError("vision_pickup step lengths are invalid")
    if not 45 <= int(cfg["search_pwm"]) <= 100 or cfg["search_direction"] not in (-1, 1):
        raise DemoError("vision_pickup search settings are invalid")
    if not 20.0 <= cfg["max_outbound_cm"] <= 200.0:
        raise DemoError("vision_pickup.max_outbound_cm must be in 20–200 cm")
    if not 80 <= int(cfg["pwm"]) <= int(cfg["fast_pwm"]) <= 180:
        raise DemoError("vision_pickup PWM values must satisfy 80 <= pwm <= fast_pwm <= 180")
    if not 60 <= int(cfg["final_pwm"]) <= int(cfg["pwm"]):
        raise DemoError("vision_pickup.final_pwm must be in 60..pwm")
    if not 5.0 <= cfg["decel_distance_cm"] <= 60.0 or cfg["fast_threshold_cm"] < 5.0:
        raise DemoError("vision_pickup speed transition distances are invalid")
    if not cfg["handoff_z_m"] <= cfg["check_z_m"] <= 0.65:
        raise DemoError("vision_pickup.check_z_m must be >= handoff_z_m and <= 0.65 m")
    if not 0.0 <= cfg["obstacle_lateral_margin_m"] <= 0.50:
        raise DemoError("vision_pickup.obstacle_lateral_margin_m must be in 0–0.50 m")
    if cfg["obstacle_center_x_m"] is not None and not -0.30 <= cfg["obstacle_center_x_m"] <= 0.30:
        raise DemoError("vision_pickup.obstacle_center_x_m must be in -0.30–0.30 m")
    if not 0.12 <= cfg["obstacle_min_z_m"] <= cfg["obstacle_trigger_z_m"] <= cfg["obstacle_max_z_m"] <= 1.50:
        raise DemoError("vision_pickup obstacle Z range is invalid")
    if not 15.0 <= cfg["obstacle_detour_deg"] <= 75.0 or not 15.0 <= cfg["obstacle_max_leg_cm"] <= 120.0:
        raise DemoError("vision_pickup obstacle detour geometry is invalid")
    if not 0.0 <= cfg["obstacle_detour_trim_cm"] <= 40.0:
        raise DemoError("vision_pickup.obstacle_detour_trim_cm must be in 0–40 cm")
    if not isinstance(cfg["strict_grasp_check"], bool):
        raise DemoError("vision_pickup.strict_grasp_check must be a boolean")
    return cfg


def wait_fresh_camera(view, *, max_age=0.35, timeout=18.0):
    deadline = time.monotonic() + timeout
    with view.ready:
        while time.monotonic() < deadline:
            if view.error:
                raise DemoError(view.error)
            if view.frames and time.monotonic() - view.frames[-1][0] < max_age:
                return view.frames[-1]
            view.ready.wait(timeout=0.10)
    if view.error:
        raise DemoError(view.error)
    raise DemoError("Camera is not producing fresh synchronized frames")


class TargetWindow:
    """Four matching observations in the last five camera frames, including the newest."""

    def __init__(self, tolerances):
        self.tolerances = tolerances
        self.frames = deque(maxlen=5)
        self.support = 0

    def add(self, stamp, point):
        if self.frames and stamp <= self.frames[-1][0]:
            return []
        self.frames.append((stamp, point))
        self.support = 0
        if point is None:
            return []
        matches = [(t, p) for t, p in self.frames if stamp - t <= 0.40 and p is not None
                   and all(abs(a - b) <= tol for a, b, tol in zip(point, p, self.tolerances))]
        self.support = len(matches)
        if self.support < 4 or stamp - matches[0][0] < 0.15:
            return []
        return [p for _, p in matches]


def open_jaw(robot, nano, config, guard, view, *, stage):
    """Use the same settling rule under active PWM at startup and drop-off."""
    pulse = config["gripper_open_us"]
    readings = []
    try:
        robot.axis("gripper", pulse, guard)
        # Each sample is already a median of three Nano readings. Allow time
        # for travel before comparing, even when the jaw starts wide open.
        for settle in (0.25, 0.03, 0.03, 0.03):
            readings.append(nano.jaw_sample(settle, guard))
            if len(readings) >= 2 and abs(readings[-1] - readings[-2]) <= 3:
                view.report(stage, f"{pulse} us, stable jaw ADC {readings}")
                return
        raise DemoError(f"Jaw still moving at {pulse} us, ADC {readings}")
    finally:
        if robot.signature == RELEASE_SIGNATURE:
            robot.axis("gripper", 0)


class VisionPickup:
    def __init__(self, robot, nano, config, vp_cfg, view, yaw, feedback_guard):
        self.robot = robot
        self.nano = nano
        self.config = config
        self.vp = vp_cfg
        self.view = view
        self.yaw = yaw
        self.feedback_guard = feedback_guard
        self.diameter = config["wheel_diameter_mm"]
        self.counts_per_m = (12 * 3952 / 33) * 1000 / (math.pi * self.diameter)
        self.x_m = 0.0
        self.y_m = 0.0
        self.detour_waypoint = None
        self.scan_reference = None
        self.hold_range = None
        self.drift_started = None

    def guard(self):
        sample = self.feedback_guard()
        self.yaw.update()
        return sample

    def vision_guard(self):
        sample = self.guard()
        with self.view.ready:
            if self.view.error:
                raise DemoError(self.view.error)
            if not self.view.frames or time.monotonic() - self.view.frames[-1][0] >= 1.0:
                raise DemoError("Camera is not producing fresh synchronized frames")
        return sample

    def hold_guard(self):
        sample = self.guard()
        if self.hold_range[0] <= sample[2] <= self.hold_range[1]:
            self.drift_started = None
        elif self.drift_started is None:
            self.drift_started = time.monotonic()
        elif time.monotonic() - self.drift_started > 0.25:
            raise DemoError(f"Jaw position {sample[2]} ADC left the holding range {self.hold_range}")
        return sample

    def stage(self, label, detail):
        self.view.report(label, detail)

    def target_reference(self, xyz):
        """Express the cup in the gyro frame so a turn does not invalidate its track."""
        x, y, z = xyz
        dx = x - self.vp["handoff_cam_x_m"]
        return self.yaw.angle - math.degrees(math.atan2(dx, z)), y, math.hypot(dx, z)

    def acquire_target(self, after, *, timeout, reference=None):
        deadline = time.monotonic() + timeout
        window = TargetWindow((0.03, 0.03, 0.03))
        recent = deque(maxlen=3)
        peak = 0
        reason = "no new frames"
        while time.monotonic() < deadline:
            self.vision_guard()
            with self.view.ready:
                frames = [frame for frame in self.view.frames if frame[0] > after]
                if not frames:
                    self.view.ready.wait(timeout=0.04)
                    continue
            for stamp, obs in frames:
                after = stamp
                point = obs.xyz if obs.code == "target" and time.monotonic() - stamp <= 0.40 else None
                reason = obs.code
                if reference is None:
                    matches = window.add(stamp, point)
                    if matches:
                        return tuple(float(v) for v in np.median(matches, axis=0))
                    continue
                # A 4/5 track already exists. Reconfirm it with two distinct
                # stationary frames, never by driving on the old sighting.
                if point is not None:
                    current = self.target_reference(point)
                    if any(abs(a - b) > tol for a, b, tol in zip(current, reference, (12.0, 0.05, 0.08))):
                        point = None
                        reason = "different bearing or range"
                recent.append((stamp, point))
                peak = max(peak, sum(p is not None for _, p in recent))
                if point is not None:
                    for t, prior in list(recent)[:-1]:
                        if (prior is not None and 0.04 <= stamp - t <= 0.22
                                and all(abs(a-b) <= 0.03 for a, b in zip(point, prior))):
                            return tuple((a+b) / 2 for a, b in zip(point, prior))
        if reference is not None:
            self.stage("Confirming", f"Cup not confirmed after turn, peak={peak}/3, last={reason}")
        return None

    def turn_by(self, delta_deg, guard):
        if abs(delta_deg) < 1.5:
            return self.yaw.angle
        limit = encoder_counts(max(12.0, abs(delta_deg) / 180.0 * 44.0 + 12.0), self.diameter)
        return turn_to(self.robot, self.yaw, self.yaw.angle + delta_deg, limit, guard,
                       tol_deg=1.4, min_pwm=50)

    def drive_cm(self, cm, heading_deg, guard, *, check_pose=None, fast_pwm=None, brake_s=0.20,
                 tail_s=0.0, tail_pwm=None, on_tail=None):
        target = encoder_counts(cm, self.diameter)
        if target == 0 and tail_s <= 0:
            return (0, 0)
        yaw_before = self.yaw.angle

        def drive_guard():
            sample = guard()
            if check_pose is not None:
                check_pose(sample)
            return sample

        decel_counts = encoder_counts(self.vp["decel_distance_cm"], self.diameter)
        counts = count_drive(self.robot, self.yaw, heading_deg, target,
                             int(self.vp["pwm"]), drive_guard,
                             fast_pwm=int(fast_pwm) if fast_pwm is not None else None,
                             decel_counts=decel_counts, brake_s=brake_s,
                             tail_s=tail_s, tail_pwm=tail_pwm, on_tail=on_tail)
        yaw_mid = math.radians((yaw_before + self.yaw.angle) / 2)
        ds_m = ((counts[0] + counts[1]) / 2) / self.counts_per_m
        self.x_m += ds_m * math.cos(yaw_mid)
        self.y_m += ds_m * math.sin(yaw_mid)
        with self.view.ready:
            self.view.pose = (self.x_m, self.y_m, math.radians(self.yaw.angle))
        return counts

    def _latest_target_obs(self, max_age=0.25):
        with self.view.ready:
            if not self.view.frames:
                return None
            stamp, obs = self.view.frames[-1]
        if time.monotonic() - stamp > max_age or obs.code != "target" or obs.xyz is None:
            return None
        return stamp, obs

    def _sample_obstacle(self, max_age=0.45, recent_n=3):
        cutoff = time.monotonic() - max_age
        with self.view.ready:
            pts = [obs.xyz for stamp, obs in self.view.obstacles
                   if stamp >= cutoff and obs.code == "target" and obs.xyz is not None]
        if not pts:
            return None
        recent = np.asarray(pts[-recent_n:], dtype=float)
        return tuple(float(v) for v in np.median(recent, axis=0))

    def _blocking_obstacle(self, cup_z, recent_n=3):
        margin = float(self.vp["obstacle_lateral_margin_m"])
        if margin <= 0.0:
            return None
        obs_xyz = self._sample_obstacle(0.45, recent_n=recent_n)
        if obs_xyz is None:
            return None
        obs_x, _, obs_z = obs_xyz
        center_x = (float(self.vp["handoff_cam_x_m"]) if self.vp["obstacle_center_x_m"] is None
                    else float(self.vp["obstacle_center_x_m"]))
        obs_grip_x = obs_x - center_x
        z_limit = min(cup_z - 0.04, float(self.vp["obstacle_trigger_z_m"]), float(self.vp["obstacle_max_z_m"]))
        if not (0.08 < obs_z <= z_limit and abs(obs_grip_x) <= margin):
            return None
        if obs_z < float(self.vp["obstacle_min_z_m"]):
            raise DemoError(f"Obstacle too close to detour: Z={obs_z*100:.1f} cm")
        return obs_xyz, obs_grip_x

    def _execute_detour(self, blocked, check_pose):
        obs_xyz, obs_grip_x = blocked
        obs_z = obs_xyz[2]
        detour_deg = float(self.vp["obstacle_detour_deg"])
        turn_deg = detour_deg if obs_grip_x > 0 else -detour_deg
        line_m = math.hypot(obs_grip_x, obs_z)
        raw_leg_cm = math.sqrt(2.0) * line_m * 100.0
        trim_cm = float(self.vp["obstacle_detour_trim_cm"])
        if trim_cm > 0.0:
            raw_leg_cm = max(min(raw_leg_cm, 32.0), raw_leg_cm - trim_cm)
        leg_cm = min(float(self.vp["obstacle_max_leg_cm"]), raw_leg_cm)
        if math.hypot(self.x_m, self.y_m) + leg_cm / 100.0 > self.vp["max_outbound_cm"] / 100.0:
            raise DemoError("Detour leg would exceed outbound travel limit")
        side = "LEFT" if turn_deg > 0 else "RIGHT"
        self.stage("Detour_turn",
                   f"Obstacle at X={obs_grip_x*100:+.1f} cm, Z={obs_z*100:.1f} cm; turning {side} {abs(turn_deg):.0f} deg")
        detour_heading = self.turn_by(turn_deg, self.vision_guard)
        self.stage("Detour_drive", f"Driving {leg_cm:.1f} cm past obstacle")
        counts = self.drive_cm(leg_cm, detour_heading, self.guard, check_pose=check_pose, brake_s=0.10)
        self.detour_waypoint = (self.x_m, self.y_m)
        opposite_dir = 1 if turn_deg < 0 else -1
        scan_side = "LEFT" if opposite_dir > 0 else "RIGHT"
        self.stage("Reacquiring", f"Scanning {scan_side} after {side} detour, STOP confirmed, "
                   f"wheel counts {counts}")
        return self.search_360(check_pose, scan_dir=opposite_dir)

    def _drive_to_point(self, target_x_m, target_y_m, label):
        dx = target_x_m - self.x_m
        dy = target_y_m - self.y_m
        dist_m = math.hypot(dx, dy)
        if dist_m * 100.0 <= self.vp["return_tolerance_cm"]:
            return self.yaw.angle
        desired_return = math.degrees(math.atan2(dy, dx))
        return_heading = nearest_heading(self.yaw.angle, desired_return)
        active_hold_guard = self.hold_guard if self.vp["strict_grasp_check"] else self.guard
        self.stage("U_turn", f"Turning to {return_heading:.1f} deg for {dist_m*100:.1f} cm {label}")
        turn_to(self.robot, self.yaw, return_heading,
                encoder_counts(44, self.diameter), active_hold_guard)
        self.stage("Returning", f"Returning {dist_m*100:.1f} cm to {label}")
        return_fast = self.vp["fast_pwm"] if dist_m * 100.0 > self.vp["fast_threshold_cm"] else None
        self.drive_cm(dist_m * 100.0, return_heading, active_hold_guard,
                      fast_pwm=return_fast, brake_s=0.10)
        return return_heading

    def smooth_scan(self, check_pose, scan_dir=None, *, limit_deg=365.0, skip_deg=0.0):
        """One uninterrupted, one-direction sweep, ending on a confirmed cup or a full lap."""
        direction = int(self.vp["search_direction"] if scan_dir is None else scan_dir)
        power = int(self.vp["search_pwm"])
        handoff_x = self.vp["handoff_cam_x_m"]
        max_counts = encoder_counts(100, self.diameter)
        self.yaw.reset_update_timing()
        start_yaw = self.yaw.angle
        last_time = last_progress = 0.0
        # Gyro bearing (degrees), vertical coordinate and radial distance (meters).
        window = TargetWindow((7.0, 0.05, 0.08))
        self.scan_reference = None
        votes = peak = seen = frames = 0
        rejected = Counter()
        last_stamp = slow_until = -1.0
        stop_at = None

        def scan_guard():
            check_pose(self.vision_guard())

        def steer(elapsed, counts):
            nonlocal power, last_time, last_progress, votes, peak, seen, frames
            nonlocal last_stamp, slow_until, stop_at
            self.yaw.check_update_timing()
            progress = direction * (self.yaw.angle - start_yaw)
            if max(map(abs, counts)) > max_counts or progress < -5.0:
                raise DemoError(f"360-degree scan outside travel limit: {progress:.1f} deg, {counts}")
            if progress >= limit_deg:
                return None
            if elapsed >= 11.0:
                raise DemoError(f"360-degree scan too slow: {progress:.1f} deg in {elapsed:.2f} s, PWM {power}")

            # Reaching four votes and passing the center need not occur on
            # the same frame. Carry the confirmed bearing across brief dropouts.
            if stop_at is not None and progress >= stop_at:
                return None
            if progress >= skip_deg:
                with self.view.ready:
                    stamp, obs = self.view.frames[-1]
                if stamp > last_stamp and stamp >= started:
                    last_stamp = stamp
                    frames += 1
                    point = None
                    age = max(0.0, time.monotonic() - stamp)
                    if age <= 0.18 and obs.code == "target" and obs.xyz is not None:
                        seen += 1
                        x, y, z = obs.xyz
                        ahead = -direction * math.degrees(math.atan2(x - handoff_x, max(z, 0.05)))
                        # The robot kept rotating while the frame was processed.
                        bearing = progress - direction * self.yaw.velocity * age + ahead
                        point = (bearing, y, math.hypot(x - handoff_x, z))
                    else:
                        rejected["stale" if age > 0.18 else obs.code] += 1
                    matches = window.add(stamp, point)
                    peak = max(peak, window.support)
                    if window.support >= 2:
                        slow_until = elapsed + 0.30
                    if matches and stop_at is None:
                        # A late 4/5 match can already be past the center.
                        # Stop and verify it instead of discarding the track.
                        target, height, radius = map(float, np.median(matches, axis=0))
                        self.scan_reference = (start_yaw + direction * target, height, radius)
                        votes = len(matches)
                        stop_at = target - 5.0
                        if progress >= stop_at:
                            return None

            # Trim at 10 Hz. The old PWM floor of 56 still produced 68 deg/s
            # on a fresh battery. Increase power again if traction is poor.
            dt = elapsed - last_time
            if dt >= 0.10:
                speed = (progress - last_progress) / dt
                desired = 32.0 if elapsed < slow_until or stop_at is not None else 42.0
                # Keep enough time for a full lap even with repeated glimpses.
                required = (limit_deg - progress) / max(10.0 - elapsed, 0.1)
                desired = max(desired, min(50.0, required))
                step = clamp(round((desired - speed) / 5.0), -3, 3)
                power = clamp(power + step, 36, 100)
                last_time, last_progress = elapsed, progress
            return -power * direction, power * direction

        started = time.monotonic()
        self.robot.steer(steer, scan_guard)
        self.stage("Scan_end", f"{self.yaw.angle - start_yaw:+.1f} deg in "
                   f"{time.monotonic() - started:.2f} s, PWM {power}, locked={bool(votes)}, "
                   f"votes={votes}/5, peak={peak}/5, valid={seen}/{frames} frames, "
                   f"rejected={dict(rejected)}")
        return bool(votes)

    def search_360(self, check_pose, scan_dir=None):
        direction = int(self.vp["search_direction"] if scan_dir is None else scan_dir)
        side = "LEFT" if direction > 0 else "RIGHT"
        self.stage("Searching", f"Searching {side} for the cup")
        check_pose(self.vision_guard())
        # After a detour, start the prescribed sweep immediately. Only an
        # initial Button A search may turn straight to a stationary sighting.
        xyz = None
        if scan_dir is None:
            xyz = self.acquire_target(time.monotonic() - 0.15, timeout=0.55)
        remaining = 365.0
        handoff_x = self.vp["handoff_cam_x_m"]
        tolerance = self.vp["center_tolerance_m"]

        def center(point):
            reference = self.target_reference(point)
            delta = reference[0] - self.yaw.angle
            if abs(delta) <= 3.0 and abs(point[0] - handoff_x) <= tolerance:
                return point
            turn_side = "LEFT" if delta > 0 else "RIGHT"
            self.stage("Centering", f"Turning {turn_side} {abs(delta):.1f} deg to center target")
            self.turn_by(delta, self.vision_guard)
            return self.acquire_target(time.monotonic(), timeout=0.9, reference=reference)

        # Only a full miss ends the sweep. At the edge of a lap there may
        # be too few moving frames for four votes, so check again at rest.
        saw_cup = xyz is not None
        for attempt in range(4):
            if xyz is not None:
                confirmed = center(xyz)
                xyz = None
            else:
                before = self.yaw.angle
                skip = 8.0 if attempt and remaining > 25.0 else 0.0
                locked = self.smooth_scan(check_pose, scan_dir=direction,
                                          limit_deg=remaining, skip_deg=skip)
                remaining = max(0.0, remaining - direction * (self.yaw.angle - before)) if locked else 0.0
                saw_cup |= locked
                if not locked:
                    self.stage("Confirming", "Checking fresh frames at the end of the sweep")
                confirmed = self.acquire_target(time.monotonic(), timeout=0.9,
                                                reference=self.scan_reference if locked else None)

            if confirmed is not None and abs(confirmed[0] - handoff_x) > tolerance:
                saw_cup = True
                confirmed = center(confirmed)
            if confirmed is not None and abs(confirmed[0] - handoff_x) <= tolerance:
                self.stage("Target_locked",
                           f"Unique target centered at Z={confirmed[2]*100:.1f} cm, "
                           f"offset={confirmed[0]*100:+.1f} cm")
                return confirmed
            check_pose(self.vision_guard())
            if remaining < 1.0:
                break
            if attempt < 3:
                self.stage("Reacquiring", f"Lost visual confirmation, continuing {side}, "
                           f"{remaining:.0f} deg left")
        if saw_cup:
            raise DemoError("No stable centered target after detection during 360-degree scan")
        raise DemoError("No target confirmed during 360-degree scan")

    def continuous_approach(self, xyz, check_pose, check_obstacle=False):
        """Drive at 50 Hz with gyro hold, check below check_z_m, then blind slow grasp finish."""
        handoff_z = self.vp["handoff_z_m"]
        check_z = self.vp["check_z_m"]
        handoff_x = self.vp["handoff_cam_x_m"]
        lat_tol = self.vp["lateral_tolerance_m"]
        final_s = float(self.vp["final_approach_s"])
        final_pwm = int(self.vp["final_pwm"])
        max_outbound_m = self.vp["max_outbound_cm"] / 100.0
        cam_x, _, cam_z = xyz
        if cam_z < handoff_z - 0.08:
            raise DemoError(f"Target too close for blind handoff: Z={cam_z*100:.1f} cm")

        z_rem_cm = max(0.0, (cam_z - handoff_z) * 100.0)
        if math.hypot(self.x_m, self.y_m) + z_rem_cm / 100.0 > max_outbound_m:
            raise DemoError("Outbound travel limit reached before handoff")

        goal_counts = encoder_counts(z_rem_cm, self.diameter)
        max_counts = encoder_counts(
            max(0.0, (max_outbound_m - math.hypot(self.x_m, self.y_m)) * 100.0),
            self.diameter,
        )
        decel_counts = encoder_counts(self.vp["decel_distance_cm"], self.diameter)
        fast_pwm = int(self.vp["fast_pwm"]) if z_rem_cm > self.vp["fast_threshold_cm"] else None
        lat_err = cam_x - handoff_x
        init_turn = clamp(-math.degrees(math.atan2(lat_err, max(cam_z, 0.12))), -10.0, 10.0)
        heading = self.yaw.angle + (init_turn if abs(lat_err) > lat_tol else 0.0)

        self.stage("Aligning", "Continuous 50 Hz gyro approach with live camera trim")
        prev_counts = (0, 0)
        prev_yaw = self.yaw.angle
        last_stamp = 0.0
        last_trim_at = -1.0
        handoff_done = cam_z <= check_z
        need_stop_turn_deg = 0.0
        remaining_after_turn_cm = 0.0
        tail_started = False
        detour_blocked = None
        last_cup_z = cam_z
        last_cup_progress = 0.0

        def drive_guard():
            sample = self.feedback_guard()
            self.yaw.update()
            check_pose(sample)
            return sample

        def on_tick(elapsed, counts, cur_goal, cur_heading):
            nonlocal prev_counts, prev_yaw, last_stamp, last_trim_at
            nonlocal handoff_done, need_stop_turn_deg, remaining_after_turn_cm
            nonlocal detour_blocked, last_cup_z, last_cup_progress
            ds_m = (((counts[0] - prev_counts[0]) + (counts[1] - prev_counts[1])) / 2) / self.counts_per_m
            yaw_mid = math.radians((prev_yaw + self.yaw.angle) / 2)
            self.x_m += ds_m * math.cos(yaw_mid)
            self.y_m += ds_m * math.sin(yaw_mid)
            prev_counts = counts
            prev_yaw = self.yaw.angle
            progress = (counts[0] + counts[1]) / 2

            if handoff_done:
                return cur_goal, cur_heading

            latest = self._latest_target_obs(0.25)
            new_goal, new_heading = cur_goal, cur_heading
            if latest is not None and latest[0] > last_stamp:
                last_stamp, obs = latest
                obs_x, obs_y, obs_z = obs.xyz
                # A newly visible green object must agree with the locked cup
                # and encoder travel before it can steer or end the approach.
                expected_z = last_cup_z - (progress - last_cup_progress) / self.counts_per_m
                if (abs(obs_z - expected_z) > 0.09 or abs(obs_x - handoff_x) > 0.10
                        or abs(obs_y - xyz[1]) > 0.12):
                    latest = None
            else:
                latest = None
            if latest is not None:
                last_cup_z, last_cup_progress = obs_z, progress
                obs_rem_cm = max(0.0, (obs_z - handoff_z) * 100.0)
                obs_err = obs_x - handoff_x
                turn_deg = -math.degrees(math.atan2(obs_err, max(obs_z, 0.12)))

                if check_obstacle:
                    blocked = self._blocking_obstacle(obs_z, recent_n=1)
                    if blocked is not None:
                        detour_blocked = blocked
                        return round(progress), self.yaw.angle

                if obs_z <= check_z:
                    handoff_done = True
                    new_goal = min(max_counts, round(progress + encoder_counts(obs_rem_cm, self.diameter)))
                    if abs(obs_err) > 0.032:
                        need_stop_turn_deg = clamp(turn_deg, -20.0, 20.0)
                        remaining_after_turn_cm = obs_rem_cm
                        self.stage("Handoff",
                                   f"At Z={obs_z*100:.1f} cm, offset={obs_x*100:+.1f} cm; pausing to correct")
                        return round(progress), self.yaw.angle
                    if abs(obs_err) > lat_tol:
                        new_heading = self.yaw.angle + clamp(turn_deg * 0.8, -6.0, 6.0)
                    self.stage("Handoff",
                               f"Check at Z={obs_z*100:.1f} cm, offset={obs_x*100:+.1f} cm; rolling to slow grasp")
                    return new_goal, new_heading

                est_goal = round(progress + encoder_counts(max(1.0, obs_rem_cm), self.diameter))
                new_goal = min(max_counts, max(round(progress + 5), est_goal))
                if abs(obs_err) > lat_tol and elapsed - last_trim_at >= 0.22:
                    new_heading = self.yaw.angle + clamp(turn_deg * 0.65, -5.0, 5.0)
                    last_trim_at = elapsed
            elif check_obstacle:
                est_cup_z = max(handoff_z, handoff_z + max(0.0, cur_goal - progress) / self.counts_per_m)
                blocked = self._blocking_obstacle(max(est_cup_z, last_cup_z - (progress - last_cup_progress) / self.counts_per_m), recent_n=1)
                if blocked is not None:
                    detour_blocked = blocked
                    return round(progress), self.yaw.angle
            return new_goal, new_heading

        def on_tail():
            nonlocal tail_started, handoff_done
            if detour_blocked is not None or abs(need_stop_turn_deg) >= 1.5:
                return False
            if not handoff_done:
                handoff_done = True
                self.stage("Handoff", "Reached approach distance; ignoring camera")
            tail_started = True
            self.stage("Final_approach", f"Slow blind gyro advance {final_s:.1f} s at PWM {final_pwm}")
            return True

        final_counts = count_drive(
            self.robot, self.yaw, heading, goal_counts, int(self.vp["pwm"]),
            drive_guard, fast_pwm=fast_pwm, decel_counts=decel_counts,
            brake_s=0.05, on_tick=on_tick,
            tail_s=final_s, tail_pwm=final_pwm, on_tail=on_tail,
        )
        ds_m = (((final_counts[0] - prev_counts[0]) + (final_counts[1] - prev_counts[1])) / 2) / self.counts_per_m
        yaw_mid = math.radians((prev_yaw + self.yaw.angle) / 2)
        self.x_m += ds_m * math.cos(yaw_mid)
        self.y_m += ds_m * math.sin(yaw_mid)
        with self.view.ready:
            self.view.pose = (self.x_m, self.y_m, math.radians(self.yaw.angle))

        if detour_blocked is not None:
            return self.yaw.angle, detour_blocked

        if abs(need_stop_turn_deg) >= 1.5:
            turn_heading = self.turn_by(need_stop_turn_deg, self.vision_guard)
            self.stage("Final_approach", f"Slow blind gyro advance {final_s:.1f} s at PWM {final_pwm}")
            self.drive_cm(remaining_after_turn_cm, turn_heading, self.guard,
                          check_pose=check_pose, brake_s=0.05,
                          tail_s=final_s, tail_pwm=final_pwm)
        elif not tail_started:
            self.stage("Final_approach", f"Slow blind gyro advance {final_s:.1f} s at PWM {final_pwm}")
        return self.yaw.angle, None

    def run_from_open(self):
        cfg = self.config
        open_us = cfg["gripper_open_us"]
        open_adc = cfg["gripper_open_adc"]
        close_limit = cfg.get("gripper_close_limit_us") or 1008

        # Button A accepts the staged arm pose. Sample after releasing jaw PWM
        # so passive jaw positions do not look like a change during the sweep.
        initial = pose_sample(self.guard)
        self.stage("Initial", f"pitch/lift/jaw ADC = {initial}")

        def preserve_start(sample):
            if (abs(initial[0] - sample[0]) > 35 or abs(initial[1] - sample[1]) > 35
                    or abs(initial[2] - sample[2]) > 45):
                raise DemoError(f"Starting pose drifted before pickup: {initial} to {sample}")

        found = self.search_360(preserve_start)
        blocked = self._blocking_obstacle(found[2])
        if blocked is not None:
            found = self._execute_detour(blocked, preserve_start)
        _, interrupted = self.continuous_approach(
            found, preserve_start, check_obstacle=(self.detour_waypoint is None)
        )
        if interrupted is not None:
            found = self._execute_detour(interrupted, preserve_start)
            self.continuous_approach(found, preserve_start, check_obstacle=False)

        strict_grasp = bool(self.vp["strict_grasp_check"])
        closing_started = time.monotonic()
        pulse, contact = close_gently(
            self.robot, self.nano, open_us, open_adc, close_limit,
            self.guard()[2], self.guard, cfg.get("contact_gap_adc") or 35,
            require_plateau=strict_grasp,
        )
        self.stage("Contact", f"Jaw closure in {time.monotonic() - closing_started:.2f} s, "
                   f"{pulse} us, {contact} ADC")
        backoff_us = cfg.get("hold_backoff_us")
        backoff = (backoff_us, backoff_us + 12, backoff_us + 24) if backoff_us is not None else (38, 50, 62)
        relaxed_jaw = ease_grip(
            self.robot, self.nano, open_us, open_adc, pulse, contact, contact,
            self.guard, lambda _k, msg: self.stage("Hold_eased", msg), backoff=backoff
        )

        self.robot.axis("pitch", cfg["pitch_up_us"], self.guard)
        pose_sample(self.guard, 0.16)
        wrist, _, tilted_jaw = pose_sample(self.guard, 0.14)
        jaw_low = max(open_adc + 30, min(contact, relaxed_jaw) - 35)
        jaw_high = max(contact, relaxed_jaw) + 30
        min_rise = 12 if strict_grasp or initial[0] <= 460 else (-5 if initial[0] >= 485 else 4)
        if wrist < initial[0] + min_rise or (strict_grasp and not jaw_low <= tilted_jaw <= jaw_high):
            raise DemoError(f"Wrist or jaw did not settle after tilt: {wrist}, {tilted_jaw}")
        self.stage("Wrist_up", f"{cfg['pitch_up_us']} us, pitch ADC {wrist}")

        active_hold_guard = self.hold_guard if strict_grasp else self.guard
        self.hold_range = (
            max(open_adc + 30, min(contact, tilted_jaw, relaxed_jaw) - 15),
            max(contact, tilted_jaw, relaxed_jaw) + 15,
        )
        self.robot.axis("lift", cfg["lift_up_us"], active_hold_guard)
        lift_deadline = time.monotonic() + 1.4
        while True:
            carried = pose_sample(active_hold_guard, 0.10)
            if carried[1] >= initial[1] + 15:
                break
            if time.monotonic() >= lift_deadline:
                raise DemoError(f"Lift did not rise to carry position: {carried}")
        self.stage("Lift_up", f"{cfg['lift_up_us']} us, ADC {carried}")

        if self.robot.signature == RELEASE_SIGNATURE:
            self.robot.axis("gripper", 0, self.guard)
            passive_jaw = round(self.nano.jaw_sample(0.15, self.guard))
            if strict_grasp and (passive_jaw < open_adc + 30 or abs(passive_jaw - carried[2]) > 35):
                raise DemoError(f"Jaw slipped after PWM release: {carried[2]} to {passive_jaw} ADC")
            self.hold_range = (max(open_adc + 30, passive_jaw - 25), passive_jaw + 25)
            pose_sample(active_hold_guard, 0.08)
            self.stage("Hold_released", f"Gripper PWM disabled, jaw ADC {passive_jaw}")

        if self.detour_waypoint is not None:
            self._drive_to_point(*self.detour_waypoint, "detour waypoint")
        return_heading = self._drive_to_point(0.0, 0.0, "origin")

        start_lift = cfg["lift_down_us"]
        lift_guess = int(clamp(start_lift + 3 * (initial[1] - 423), start_lift - 90, start_lift + 110))
        pulse, actual = restore_axis_adc(
            self.robot, "lift", 1, initial[1], lift_guess,
            start_lift - 90, start_lift + 110, active_hold_guard
        )
        self.stage("Lift_restored", f"{pulse} us, lift ADC {actual}, initial {initial[1]}")
        start_pitch = cfg["pitch_pickup_us"]
        pitch_max = max(start_pitch + 110, min(cfg["pitch_up_us"], start_pitch + 200))
        pitch_guess = int(clamp(
            start_pitch + 3 * (initial[0] - 427),
            start_pitch - 90, pitch_max,
        ))
        pulse, actual = restore_axis_adc(
            self.robot, "pitch", 0, initial[0], pitch_guess,
            start_pitch - 90, pitch_max, active_hold_guard
        )
        self.stage("Wrist_restored", f"{pulse} us, pitch ADC {actual}, initial {initial[0]}")
        open_jaw(self.robot, self.nano, cfg, self.guard, self.view, stage="Jaw_open")
        reverse_limit = encoder_counts(30, self.diameter)
        timed_drive(self.robot, self.yaw, return_heading, 1, -reverse_limit,
                    int(self.vp["pwm"]), self.guard)
        self.stage("Complete", "Returned to origin, released target, and stopped")


def run_vision_cycle(args, raw_config, vp_cfg, view, *, wait_enter=False):
    from serial import Serial
    from smbus2 import SMBus, i2c_msg

    wait_fresh_camera(view)
    check_start_power()
    alarm = pi_voltage_alarm()
    with SMBus(1) as bus, Serial(args.nano, 115200, timeout=0, exclusive=True) as stream:
        robot = Robot(bus, i2c_msg, require_auto=True)
        if robot.signature not in STEERING_SIGNATURES:
            raise DemoError("Visual pickup requires Romi firmware D6 or later")
        nano = Nano(stream)

        def feedback_guard():
            check_voltage(alarm)
            sample = nano.latest(timeout=0.12)
            check_feedback(sample)
            return sample

        check_voltage(alarm)
        view.report("Preparing", "Button accepted, waiting for fresh arm feedback" if
                    getattr(args, "wait_button", False) else "Waiting for fresh arm feedback")
        check_feedback(nano.wait_for_stream(5))
        if wait_enter:
            view.report("Ready", "Clear path around robot; press Enter to start 360 scan")
            input("Press Enter to start 360-degree visual pickup, Ctrl+C to abort: ")
            wait_fresh_camera(view)
            check_feedback(nano.refresh(5))
        def on_retry():
            view.report("Calibrating", "Motion detected, retrying gyro calibration. Keep robot still")

        open_jaw(robot, nano, raw_config, feedback_guard, view, stage="Startup_open")
        view.report("Calibrating", "Keep robot still while the gyro is zeroed")
        with calibrated_yaw(bus, feedback_guard, on_retry=on_retry) as yaw:
            try:
                VisionPickup(robot, nano, raw_config, vp_cfg, view, yaw, feedback_guard).run_from_open()
            except (Exception, KeyboardInterrupt):
                with contextlib.suppress(DemoError, OSError):
                    robot.stop()
                    if robot.signature == RELEASE_SIGNATURE:
                        robot.axis("gripper", 0)
                raise


def execute_vision_pickup(args, raw_config):
    import fcntl

    vision = vision_settings({"single_target": True, **(raw_config.get("vision") or {})})
    obstacle_raw = raw_config.get("obstacle")
    obstacle_vision = (vision_settings({"single_target": True, **obstacle_raw})
                       if obstacle_raw else None)
    vp_cfg = vision_pickup_settings(raw_config)
    if args.pwm is not None:
        vp_cfg["pwm"] = args.pwm
    view = View()
    host = getattr(args, "host", "0.0.0.0")
    lock_path = Path(__file__).resolve().with_name(".timed_pickup.lock")
    with preview(view, vision, host=host, obstacle_vision=obstacle_vision), lock_path.open("a") as lock:
        wait_fresh_camera(view)
        if getattr(args, "wait_button", False):
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()

            def on_state(stage, detail):
                if stage == "Start":
                    with view.ready:
                        view.pose = None
                        view.grip = None
                view.report(stage, detail)
                # Flush once after motion, never inside the steering loop.
                if stage in ("Stopped", "Complete"):
                    with view.ready:
                        trace = []
                        for event in reversed(view.events):
                            trace.append(event)
                            if event["stage"] == "Start":
                                break
                    record_button("TRACE", json.dumps(trace[::-1]), boot_id)

            def idle_poll():
                with view.ready:
                    if view.error:
                        raise DemoError(view.error)

            wait_for_button(
                args, raw_config, lock,
                run_once=lambda: run_vision_cycle(args, raw_config, vp_cfg, view, wait_enter=False),
                on_state=on_state, label="vision pickup", idle_poll=idle_poll,
            )
            return
        deadline = time.monotonic() + 0.25
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise DemoError("A pickup run is already active") from None
                time.sleep(0.02)
        try:
            run_vision_cycle(args, raw_config, vp_cfg, view, wait_enter=not args.no_prompt)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("calibration.json"))
    parser.add_argument("--nano", default="/dev/ttyUSB0")
    parser.add_argument("--pwm", type=int, default=None, help="Override cruise PWM (80-180)")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Bind address for live preview server (default: 0.0.0.0)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-prompt", action="store_true",
                      help="Start immediately without waiting for Enter")
    mode.add_argument("--wait-button", action="store_true",
                      help="Wait for Romi Button A and run once per press while serving live preview")
    args = parser.parse_args()
    if args.pwm is not None and not 80 <= args.pwm <= 180:
        parser.error("PWM must be 80–180")

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGHUP, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    raw_config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    try:
        execute_vision_pickup(args, raw_config)
    except KeyboardInterrupt:
        return 130
    except (DemoError, OSError, ValueError, ImportError) as error:
        parser.exit(1, f"STOP: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
