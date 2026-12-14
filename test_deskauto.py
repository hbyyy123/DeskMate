"""Focused regressions for DeskMate's vision handoff and motion sequence."""
import contextlib
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import robot as protocol

from deskauto import Geometry, Pickup, Pose, View, check_feedback, check_voltage
from deskvision import Observation, detect, encode, fit_camera_to_body, vision_settings
import timed_pickup
import vision_pickup
from robot import (
    BUTTON_SIGNATURE, DemoError, FeedbackError, Grasp, RELEASE_SIGNATURE, Robot,
    button_presses, encoder_counts, read_calibration, run_straight_demo,
)


CALIBRATION = {
    "wheel_diameter_mm": 70, "turn_track_mm": 140,
    "drive_pwm": 180, "nudge_pwm": 140, "turn_pwm": 160,
    "gripper_open_us": 1700, "gripper_empty_closed_us": 1100,
    "gripper_open_adc": 800, "gripper_empty_closed_adc": 350,
    "lift_up_us": 1200, "lift_down_us": 1600,
    "pitch_pickup_us": 1450, "pitch_up_us": 1520,
    "contact_gap_adc": 12, "hold_extra_us": 35,
}
AUTO = {
    "handoff_min_m": 0.02, "handoff_max_m": 0.05, "step_m": 0.045,
    "lateral_tolerance_m": 0.02, "height_tolerance_m": 0.025,
    "max_nudge_m": 0.075, "stop_margin_m": 0.005,
    "search_limit_deg": 30, "search_step_deg": 10, "max_outbound_m": 0.7,
    "return_tolerance_m": 0.04,
}


class VisionPickupTest(unittest.TestCase):
    def _make_harness(self, target_world_xy, *, ambiguous_when_centered=False, no_target=False,
                      obstacle_world_xy=None, vp_overrides=None):
        config = {
            "wheel_diameter_mm": 70,
            "lift_down_us": 1680,
            "lift_up_us": 1850,
            "pitch_pickup_us": 1700,
            "pitch_up_us": 1900,
            "gripper_open_us": 550,
            "gripper_open_adc": 102,
            "gripper_close_limit_us": 1300,
        }
        vp_cfg = vision_pickup.vision_pickup_settings(
            {"vision_pickup": vp_overrides} if vp_overrides else {}
        )
        view = View()

        class SimState:
            now = 10.0
            x = 0.0
            y = 0.0
            yaw_deg = 0.0
            lift_pwm = 1680
            pitch_pwm = 1700
            jaw_pwm = 0
            grasped = False
            events = []

        sim = SimState()

        class FakeYaw:
            velocity = 0.0

            @property
            def angle(self):
                return sim.yaw_deg

            @angle.setter
            def angle(self, value):
                sim.yaw_deg = value

            def update(self):
                pass

            def check_update_timing(self):
                pass

            def reset_update_timing(self):
                pass

        class FakeRobot:
            signature = RELEASE_SIGNATURE
            seq = 0

            def axis(self, name, pulse, guard=None):
                if guard:
                    guard()
                sim.events.append((name, pulse))
                if name == "lift":
                    sim.lift_pwm = pulse
                elif name == "pitch":
                    sim.pitch_pwm = pulse
                elif name == "gripper":
                    sim.jaw_pwm = pulse

            def steer(self, control, guard):
                elapsed = 0.0
                counts = [0, 0]
                for _ in range(180):
                    push_frames()
                    guard()
                    out = control(elapsed, tuple(counts))
                    if out is None:
                        return tuple(counts)
                    left_p, right_p = out
                    if left_p == 0 and right_p == 0:
                        FakeYaw.velocity = 0.0
                    else:
                        step = (right_p - left_p) * 0.4 / 15
                        sim.yaw_deg += step
                        FakeYaw.velocity = step * 15
                        counts[0] += round(left_p / 3)
                        counts[1] += round(right_p / 3)
                    elapsed += 1 / 15
                return tuple(counts)

        class FakeNano:
            def latest(self, timeout=0):
                lift = 480 if sim.lift_pwm == 1850 else 434
                pitch = 480 if sim.pitch_pwm == 1900 else 444
                if sim.jaw_pwm >= 1100:
                    sim.grasped = True
                if sim.jaw_pwm == 550:
                    sim.grasped = False
                    jaw = 102
                elif sim.jaw_pwm == 0:
                    jaw = 225 if sim.grasped else 80
                elif sim.jaw_pwm >= 1100:
                    jaw = 230
                else:
                    jaw = min(230, round(102 + (sim.jaw_pwm - 550) * 0.2))
                return (pitch, lift, jaw)

            def jaw_sample(self, seconds, guard=None):
                if guard:
                    guard()
                return self.latest()[2]

        def _project_point(wx, wy):
            dx, dy = wx - sim.x, wy - sim.y
            th = math.radians(sim.yaw_deg)
            fwd = dx * math.cos(th) + dy * math.sin(th)
            left = -dx * math.sin(th) + dy * math.cos(th)
            # Camera sits ~3.6 cm left of gripper; object right is -left.
            return -left + 0.036, fwd

        def observe():
            if no_target:
                return Observation("target_absent")
            cam_x, cam_z = _project_point(*target_world_xy)
            if cam_z <= 0.10 or abs(math.atan2(cam_x, cam_z)) > math.radians(30):
                return Observation("target_absent")
            if ambiguous_when_centered and abs(cam_x - 0.036) < 0.08:
                return Observation("ambiguous_target")
            return Observation("target", (cam_x, 0.05, cam_z), (100, 100, 20, 30), (110, 115), 200)

        def observe_obstacle():
            if obstacle_world_xy is None:
                return None
            ox, oz = _project_point(*obstacle_world_xy)
            if oz <= 0.08 or abs(math.atan2(ox, oz)) > math.radians(30):
                return Observation("target_absent")
            return Observation("target", (ox, 0.05, oz), (90, 90, 15, 15), (97, 97), 120)

        def push_frames(_t=None):
            # Distinct camera frames must advance even on coarse host clocks.
            sim.now += _t if _t else 1 / 15
            with view.ready:
                view.frames.append((sim.now, observe()))
                obs_item = observe_obstacle()
                if obs_item is not None:
                    view.obstacles.append((sim.now, obs_item))
                view.ready.notify_all()

        view.ready.wait = lambda timeout=None: (push_frames(), True)[1]

        def fake_turn(_robot, _yaw, target, _limit, guard, **_kw):
            sim.yaw_deg = target
            sim.events.append(("turn", round(target, 1)))
            push_frames()
            guard()
            return target

        def fake_count_drive(_robot, _yaw, heading, counts, _pwm, guard, *,
                             fast_pwm=None, decel_counts=0, brake_s=0.20, on_tick=None,
                             tail_s=0.0, tail_pwm=None, on_tail=None):
            cpm = 12 * 3952 / 33 * 1000 / (math.pi * 70)
            goal = abs(counts)
            done = 0
            cur_heading = heading
            steps = 4 if on_tick is not None else 1
            for s in range(1, steps + 1):
                target_done = goal if s == steps else round(goal * s / steps)
                step_counts = max(0, target_done - done)
                done = target_done
                sim.yaw_deg = cur_heading
                ds_m = step_counts / cpm
                th = math.radians(cur_heading)
                sim.x += ds_m * math.cos(th)
                sim.y += ds_m * math.sin(th)
                push_frames()
                guard()
                if on_tick is not None:
                    updated = on_tick(0.1 * s, (done, done), goal, cur_heading)
                    if updated is not None:
                        goal, cur_heading = updated
                        if done >= goal:
                            break
            if tail_s > 0 and (on_tail is None or on_tail() is not False):
                tail_counts = round(tail_s * 0.13 * cpm)
                done += tail_counts
                ds_m = tail_counts / cpm
                th = math.radians(cur_heading)
                sim.x += ds_m * math.cos(th)
                sim.y += ds_m * math.sin(th)
                push_frames()
                guard()
            sim.events.append(("drive_counts", counts, fast_pwm, tail_s, tail_pwm))
            return (done, done)

        def fake_timed_drive(_robot, _yaw, heading, duration, limit, _pwm, guard):
            sim.events.append(("timed_drive", duration, limit))
            guard()
            return (-500, -500)

        robot = FakeRobot()
        nano = FakeNano()
        yaw = FakeYaw()
        runner = vision_pickup.VisionPickup(robot, nano, config, vp_cfg, view, yaw, nano.latest)

        def run():
            push_frames()
            with patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now), \
                 patch("timed_pickup.time.sleep", side_effect=push_frames), \
                 patch("vision_pickup.turn_to", side_effect=fake_turn), \
                 patch("vision_pickup.count_drive", side_effect=fake_count_drive), \
                 patch("vision_pickup.timed_drive", side_effect=fake_timed_drive):
                vision_pickup.open_jaw(robot, nano, config, runner.feedback_guard, view, stage="Startup_open")
                runner.run_from_open()

        return runner, sim, view, run

    def test_360_scan_centers_approaches_blind_grasps_and_returns_to_origin(self):
        # Target at 60 deg, ~0.55 m away -> invisible at 0 and 25 deg, seen off-center at 50 deg.
        tx = 0.55 * math.cos(math.radians(60))
        ty = 0.55 * math.sin(math.radians(60))
        runner, sim, view, run = self._make_harness((tx, ty))
        run()
        stages = [e["stage"] for e in view.events]
        for expected in ("Searching", "Target_locked", "Aligning",
                         "Handoff", "Final_approach", "Contact", "Lift_up",
                         "Hold_released", "U_turn", "Returning", "Jaw_open", "Complete"):
            self.assertIn(expected, stages)
        self.assertLess(math.hypot(runner.x_m, runner.y_m), 0.02)
        self.assertIn(("gripper", 0), sim.events)
        self.assertEqual(("gripper", 550), [e for e in sim.events if e[0] == "gripper"][-2])
        self.assertEqual(("gripper", 0), [e for e in sim.events if e[0] == "gripper"][-1])
        drives = [e for e in sim.events if e[0] == "drive_counts"]
        self.assertEqual(2, len(drives))  # Single seamless outbound drive + return (no stop-and-go)
        self.assertEqual(140, drives[0][2])  # Far approach accelerates to fast_pwm and rolls through
        self.assertAlmostEqual(0.5, drives[0][3])  # Slow 0.5 s blind tail finish
        self.assertEqual(80, drives[0][4])
        self.assertEqual(140, drives[1][2])  # Long return uses accel/decel fast_pwm

    def test_count_drive_transitions_smoothly_to_slow_tail_without_stopping(self):
        outputs = []

        class FakeRobot:
            def steer(self, control, _guard):
                for elapsed, counts in ((0.0, (0, 0)), (0.2, (100, 100)),
                                        (0.3, (100, 100)), (0.99, (500, 500)),
                                        (1.06, (500, 500))):
                    out = control(elapsed, counts)
                    if out is not None:
                        outputs.append(out)
                return (500, 500)

        class FakeYaw:
            angle = 0.0
            def check_update_timing(self): pass
            def reset_update_timing(self): pass
            def feedback_rate(self): return 50.0

        tail_events = []
        timed_pickup.count_drive(
            FakeRobot(), FakeYaw(), 0.0, 100, 100, lambda: None,
            brake_s=0.05, tail_s=0.7, tail_pwm=80, on_tail=lambda: tail_events.append("tail") or True,
        )
        self.assertEqual(["tail"], tail_events)
        self.assertEqual([(100, 100), (80, 80), (80, 80), (0, 0)], outputs)

    def test_single_target_allows_bottom_clipped_close_cup(self):
        color = np.zeros((120, 160, 3), np.uint8)
        depth = np.full((120, 160), 900, np.uint16)
        color[85:120, 60:100] = (0, 125, 255)
        depth[85:120, 60:100] = 270
        single_cfg = vision_settings({"single_target": True})
        res = detect(color, depth, 0.001,
                     lambda pixel, z: ((pixel[0] - 80) * z / 100, 0, z), single_cfg)
        self.assertEqual("target", res.code)
        self.assertAlmostEqual(0.27, res.xyz[2])

    def test_ease_grip_backs_off_stall_pressure_without_reopening(self):
        events = []

        class FakeGripRobot:
            def axis(self, name, pulse, _guard):
                events.append((name, pulse))

        class FakeGripNano:
            def __init__(self):
                self.readings = iter([228])

            def jaw_sample(self, _seconds, _guard):
                return next(self.readings)

        relaxed = timed_pickup.ease_grip(
            FakeGripRobot(), FakeGripNano(), 550, 102, 1162, 230, 230, lambda: None
        )
        self.assertEqual(228, relaxed)
        self.assertEqual([("gripper", 1124)], events)

    def test_ease_grip_allows_post_contact_tightening_settle(self):
        events = []

        class FakeGripRobot:
            def axis(self, name, pulse, _guard):
                events.append((name, pulse))

        class FakeGripNano:
            def __init__(self):
                self.readings = iter([317, 315, 294])

            def jaw_sample(self, _seconds, _guard):
                return next(self.readings)

        relaxed = timed_pickup.ease_grip(
            FakeGripRobot(), FakeGripNano(), 550, 114, 1520, 296, 296, lambda: None,
            backoff=(28, 40, 52),
        )
        self.assertEqual(294, relaxed)
        self.assertEqual([("gripper", 1492), ("gripper", 1480), ("gripper", 1468)], events)

    def test_count_drive_accel_and_decel_profile(self):
        outputs = []

        class FakeRobot:
            def steer(self, control, _guard):
                for elapsed, counts in ((0.0, (0, 0)), (0.35, (400, 400)),
                                        (0.60, (1500, 1500)), (0.90, (2000, 2000)),
                                        (1.15, (2000, 2000))):
                    out = control(elapsed, counts)
                    if out is not None:
                        outputs.append(out)
                return (2000, 2000)

        class FakeYaw:
            angle = 0.0
            def check_update_timing(self): pass
            def reset_update_timing(self): pass
            def feedback_rate(self): return 50.0

        timed_pickup.count_drive(FakeRobot(), FakeYaw(), 0.0, 2000, 100, lambda: None,
                                 fast_pwm=140, decel_counts=1000)
        self.assertEqual([(100, 100), (140, 140), (120, 120), (0, 0)], outputs)

    def test_turn_to_fine_tolerance_actuates_sub_2_deg_trim(self):
        outputs = []

        class FakeRobot:
            def steer(self, control, _guard):
                out = control(0.0, (0, 0))
                outputs.append(out)
                yaw.angle = 1.7
                outputs.append(control(0.05, (-10, 10)))
                return (-10, 10)

        class FakeYaw:
            angle = 0.0
            velocity = 0.0
            def check_update_timing(self): pass
            def reset_update_timing(self): pass
            def feedback_rate(self): return 50.0

        yaw = FakeYaw()
        timed_pickup.turn_to(FakeRobot(), yaw, 1.7, 500, lambda: None, tol_deg=1.4, min_pwm=50)
        self.assertEqual([(-50, 50), (0, 0)], outputs)

    def test_single_target_mode_picks_dominant_candidate(self):
        color = np.zeros((120, 160, 3), np.uint8)
        depth = np.full((120, 160), 900, np.uint16)
        color[49:79, 25:55] = (0, 125, 255)
        depth[49:79, 25:55] = 425
        color[55:75, 95:115] = (0, 125, 255)
        depth[55:75, 95:115] = 520
        single_cfg = vision_settings({"single_target": True})
        res = detect(color, depth, 0.001,
                     lambda pixel, z: ((pixel[0] - 80) * z / 100, 0, z), single_cfg)
        self.assertEqual("target", res.code)
        self.assertAlmostEqual(0.425, res.xyz[2])

    def test_wait_for_button_supports_custom_runner_and_state_callback(self):
        states = []
        calls = []
        counters = iter([2, 3])
        args = type("Args", (), {"nano": __file__})()

        class FakeLock:
            pass

        class StopLoop(BaseException):
            pass

        def run_once():
            calls.append("run")

        def on_state(stage, detail):
            states.append((stage, detail))
            if stage == "Complete":
                raise StopLoop()

        fake_smbus = type("SmbusMod", (), {
            "SMBus": staticmethod(lambda _bus: contextlib.nullcontext()),
            "i2c_msg": object(),
        })
        fake_fcntl = type("FcntlMod", (), {
            "LOCK_EX": 2, "LOCK_NB": 4, "LOCK_UN": 8,
            "flock": staticmethod(lambda *_a: None),
        })
        import sys
        with patch.dict(sys.modules, {"fcntl": fake_fcntl, "smbus2": fake_smbus}), \
             patch("timed_pickup.Path.read_text", return_value="boot-test\n"), \
             patch("timed_pickup.button_presses", side_effect=lambda *_a: next(counters)), \
             patch("timed_pickup.record_button"), \
             patch("timed_pickup.time.sleep"):
            with self.assertRaises(StopLoop):
                timed_pickup.wait_for_button(
                    args, {}, FakeLock(),
                    run_once=run_once, on_state=on_state, label="vision pickup",
                )
        self.assertEqual(["run"], calls)
        self.assertEqual(["Ready", "Start", "Complete"], [s[0] for s in states])

    def test_wait_for_button_runs_once_per_press_until_next_press(self):
        calls = []
        # Anomalous I2C jump (255) must not poison previous or ghost-start on counter 1;
        # only a real increment (1 -> 2) triggers the second run.
        counters = iter([0, 1, 1, 255, 1, 2])
        args = type("Args", (), {"nano": __file__})()

        class FakeLock:
            pass

        class StopLoop(BaseException):
            pass

        def run_once():
            calls.append(len(calls) + 1)
            if len(calls) == 2:
                raise StopLoop()

        fake_smbus = type("SmbusMod", (), {
            "SMBus": staticmethod(lambda _bus: contextlib.nullcontext()),
            "i2c_msg": object(),
        })
        fake_fcntl = type("FcntlMod", (), {
            "LOCK_EX": 2, "LOCK_NB": 4, "LOCK_UN": 8,
            "flock": staticmethod(lambda *_a: None),
        })
        import sys
        with patch.dict(sys.modules, {"fcntl": fake_fcntl, "smbus2": fake_smbus}), \
             patch("timed_pickup.Path.read_text", return_value="boot-test\n"), \
             patch("timed_pickup.button_presses", side_effect=lambda *_a: next(counters)), \
             patch("timed_pickup.record_button"), \
             patch("timed_pickup.time.sleep"):
            with self.assertRaises(StopLoop):
                timed_pickup.wait_for_button(args, {}, FakeLock(), run_once=run_once, label="vision pickup")
        self.assertEqual([1, 2], calls)

    def test_aborts_when_360_scan_finds_no_target(self):
        _runner, sim, _view, run = self._make_harness((0.5, 0.0), no_target=True)
        with self.assertRaisesRegex(DemoError, "360-degree scan"):
            run()
        self.assertFalse(any(e[0] == "drive_counts" for e in sim.events))

    def test_turns_right_immediately_without_full_360_when_target_on_right(self):
        # Target at -15 deg (to the right of start heading), ~0.45 m away.
        tx = 0.45 * math.cos(math.radians(-15))
        ty = 0.45 * math.sin(math.radians(-15))
        _runner, sim, view, run = self._make_harness((tx, ty))
        run()
        turns = [e[1] for e in sim.events if e[0] == "turn"]
        self.assertLess(turns[0], 0.0)  # First turn goes right (negative yaw) immediately
        self.assertTrue(any("RIGHT" in e["detail"] for e in view.events))

    def test_confidence_window_rejects_brief_stale_and_inconsistent_targets(self):
        point = (0.04, 0.0, 0.64)
        for outlier in (None, (0.3, 0.0, 0.64), (0.04, 0.3, 0.64), (0.04, 0.0, 0.29)):
            window = vision_pickup.TargetWindow((0.03, 0.03, 0.03))
            for i, sample in enumerate((point, point, outlier, outlier, point, point, point)):
                self.assertFalse(window.add(i / 15, sample))
            self.assertFalse(window.add(6 / 15, point))  # duplicate
            self.assertEqual(4, len(window.add(7 / 15, point)))
            self.assertFalse(window.add(1.1, point))  # previous track has expired

    def test_three_frame_green_flash_does_not_interrupt_sweep(self):
        runner, sim, view, _ = self._make_harness((0.5, 0.0))
        def steer(control, guard):
            for i in range(76):
                sim.now += 1 / 15
                sim.yaw_deg = -5 * i
                obs = (Observation("target", (0.036, 0.05, 0.6)) if i % 10 < 3
                       else Observation("target_absent"))
                view.frames.append((sim.now, obs))
                guard()
                out = control(i / 15, (i * 30, -i * 30))
                if out is None:
                    self.assertGreaterEqual(-sim.yaw_deg, 365)
                    return
                self.assertGreater(out[0], 0)
                self.assertLess(out[1], 0)
            self.fail("Sweep failed to stop")
        runner.robot.steer = steer
        with patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now):
            self.assertFalse(runner.smooth_scan(lambda _s: None))

    def test_scan_ignores_repeated_frame_glimpses_misses_and_depth_jumps(self):
        runner, sim, view, _ = self._make_harness((0.5, 0.0))
        outputs = []
        def steer(control, guard):
            # One isolated glimpse, a repeated frame, then unrelated depths.
            for tick, z in enumerate((0.5, None, None, 0, 0.3, 0.7, 0.7, 0, 0.7, 0.7)):
                sim.now += 1 / 15
                sim.yaw_deg = -tick
                if z is not None:
                    obs = (Observation("target", (0.036, 0.05, z)) if z
                           else Observation("target_absent"))
                    view.frames.append((sim.now, obs))
                guard()
                outputs.append(control(tick / 15, (tick, -tick)))
                if outputs[-1] is None:
                    break

        runner.robot.steer = steer
        with patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now):
            self.assertTrue(runner.smooth_scan(lambda _s: None))
        self.assertEqual(10, len(outputs))
        self.assertIsNone(outputs[-1])
        self.assertTrue(all(left > 0 > right for left, right in outputs[:-1]))

    def test_detour_starts_opposite_sweep_before_stationary_centering(self):
        for obstacle_x, expected_turn, expected_scan in ((-0.03, -45, 1), (0.03, 45, -1)):
            with self.subTest(obstacle_x=obstacle_x):
                runner, sim, view, _ = self._make_harness(
                    (0.8, 0), vp_overrides={"search_direction": -expected_scan})
                # Even a convincing object at the wrong edge must not pick the scan direction.
                wrong = (0.036 + expected_scan * 0.17, 0.0, 0.5)
                view.frames.append((time.monotonic(), Observation("target", wrong)))
                order = []
                def miss(*args, **kwargs):
                    order.append("scan")
                    return False
                with patch.object(runner, "turn_by", return_value=expected_turn) as turn, \
                     patch.object(runner, "drive_cm"), \
                     patch.object(runner, "acquire_target", side_effect=lambda *a, **k: order.append("check")), \
                     patch.object(runner, "smooth_scan", side_effect=miss) as scan:
                    with self.assertRaisesRegex(DemoError, "No target"):
                        runner._execute_detour(((0.0, 0.0, 0.33), obstacle_x), lambda _: None)
                turn.assert_called_once_with(expected_turn, runner.vision_guard)
                self.assertEqual(["scan", "check"], order)
                scan.assert_called_once()
                self.assertEqual(expected_scan, scan.call_args.kwargs["scan_dir"])

    def test_detour_stop_handshake_gates_left_rescan_without_replaying_drive(self):
        # Replay a right detour with real drive control, steering and STOP polling.
        for dropped in (1, 99):
            with self.subTest(dropped=dropped):
                runner, sim, view, _ = self._make_harness(
                    (0.816, 0.0), vp_overrides={"obstacle_detour_trim_cm": 22.0})
                sim.yaw_deg = -45
                writes = []
                robot = Robot.__new__(Robot)
                robot.seq = 5
                robot.signature = RELEASE_SIGNATURE
                def send(op):
                    writes.append(op)
                    robot.seq = 255 if op == 0 else 6
                    return robot.seq

                def status():
                    if not writes:
                        return (5, 2, 0, 0, 0)
                    if writes.count(0) > dropped:
                        return (255, 2, 0, 2092, 2092)
                    return (6, 1, 0, 2092, 2092)

                robot.send = send
                robot.status = status
                robot.message = type("Msg", (), {"write": staticmethod(lambda addr, data: data)})
                robot.bus = type("Bus", (), {"i2c_rdwr": staticmethod(lambda packet: None)})
                runner.robot = robot
                runner.yaw.feedback_rate = lambda: 50
                view.frames.append((sim.now, Observation("target_absent")))
                blocked = ((0.0, 0.05, 0.328), -0.037)
                with patch("robot.time.monotonic", side_effect=lambda: sim.now), \
                     patch("robot.time.sleep", side_effect=lambda t: setattr(sim, "now", sim.now+t)), \
                     patch.object(runner, "turn_by", return_value=-45), \
                     patch.object(runner, "search_360", return_value=(0.036, 0, 0.45)) as search:
                    if dropped == 1:
                        runner._execute_detour(blocked, lambda _: None)
                        search.assert_called_once()
                        self.assertEqual(1, search.call_args.kwargs["scan_dir"])
                        self.assertAlmostEqual(0.32, math.hypot(*runner.detour_waypoint), delta=0.01)
                        self.assertIn("STOP confirmed", view.detail)
                        self.assertEqual([3, 0, 0], writes)
                    else:
                        with self.assertRaisesRegex(DemoError, "acknowledged STOP"):
                            runner._execute_detour(blocked, lambda _: None)
                        self.assertIsNone(runner.detour_waypoint)
                        search.assert_not_called()
                        self.assertEqual([3, 0, 0, 0, 0], writes)

    def test_detour_loses_confirmation_at_29_degrees_then_finishes_pickup(self):
        runner, sim, view, run = self._make_harness(
            (0.80, 0.0), obstacle_world_xy=(0.33, 0.02),
            vp_overrides={"obstacle_detour_trim_cm": 22.0},
        )
        real_scan = runner.smooth_scan
        scans = []

        def scan(check_pose, *, scan_dir, limit_deg, skip_deg):
            scans.append((scan_dir, limit_deg, skip_deg))
            if len(scans) == 1:
                sim.yaw_deg += 29.3
                return True
            return real_scan(check_pose, scan_dir, limit_deg=limit_deg, skip_deg=skip_deg)

        with patch.object(runner, "smooth_scan", side_effect=scan):
            run()
        self.assertEqual([(1, 365.0, 0.0), (1, 335.7, 8.0)], scans)
        self.assertEqual("Complete", view.stage)
        self.assertEqual(2, sum(e["stage"] == "Returning" for e in view.events))

    def test_startup_lost_after_turn_or_refinement_resumes_search(self):
        for first, second in (((0.18, 0, 0.6), None), ((0.15, 0, 0.6), (0.2, 0, 0.6))):
            runner, sim, view, _ = self._make_harness((0.6, 0))
            view.frames.append((time.monotonic(), Observation("target_absent")))
            centered = (0.036, 0.0, 0.6)
            frames = [first, second] + ([None] if second else []) + [centered]
            with patch.object(runner, "acquire_target", side_effect=frames) as acquire, \
                 patch.object(runner, "turn_by"), patch.object(runner, "smooth_scan", return_value=True) as scan:
                self.assertEqual(centered, runner.search_360(lambda _sample: None))
            self.assertEqual(len(frames), acquire.call_count)
            scan.assert_called_once()
            self.assertEqual(-1, scan.call_args.kwargs["scan_dir"])

    def test_already_centered_stationary_lock_is_used_without_second_vote_window(self):
        runner, _, view, _ = self._make_harness((0.72, 0))
        centered = (0.04, -0.10, 0.72)
        view.frames.append((time.monotonic(), Observation("target", centered)))
        with patch.object(runner, "acquire_target", return_value=centered) as acquire, \
             patch.object(runner, "smooth_scan") as scan:
            self.assertEqual(centered, runner.search_360(lambda _s: None))
        acquire.assert_called_once()
        scan.assert_not_called()

    def test_late_four_votes_past_center_stop_and_preserve_bearing(self):
        runner, sim, view, _ = self._make_harness((0.72, 0))
        def steer(control, guard):
            for i in range(6):
                sim.now += 1 / 15
                sim.yaw_deg = -i * 3.0
                angle = math.radians(9 - sim.yaw_deg)
                xyz = (0.036 - 0.72 * math.sin(angle), -0.10, 0.72 * math.cos(angle))
                view.frames.append((sim.now, Observation("target", xyz)))
                guard()
                if control(i / 15, (0, 0)) is None:
                    return
            self.fail("A confirmed cup past center was ignored")

        runner.robot.steer = steer
        with patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now):
            self.assertTrue(runner.smooth_scan(lambda _s: None))
        self.assertAlmostEqual(9.0, runner.scan_reference[0])
        self.assertAlmostEqual(0.72, runner.scan_reference[2])

    def test_last_eleven_degrees_get_fresh_stationary_check(self):
        runner, sim, view, _ = self._make_harness((0.72, 0))
        view.frames.append((time.monotonic(), Observation("target_absent")))
        scans = []
        def scan(check_pose, *, scan_dir, limit_deg, skip_deg):
            scans.append((limit_deg, skip_deg))
            sim.yaw_deg -= 354 if len(scans) == 1 else 11
            return len(scans) == 1

        centered = (0.041, -0.10, 0.72)
        with patch.object(runner, "smooth_scan", side_effect=scan), \
             patch.object(runner, "acquire_target", side_effect=[None, None, centered]):
            self.assertEqual(centered, runner.search_360(lambda _s: None))
        self.assertEqual([(365, 0), (11, 0)], scans)
        self.assertEqual("Target_locked", view.stage)

    def test_reconfirm_requires_two_fresh_frames_matching_previous_cup(self):
        centered = (0.036, -0.10, 0.72)
        for candidate in (centered, (0.24, -0.10, 0.72), (0.036, -0.10, 0.39), None):
            runner, sim, view, _ = self._make_harness((0.72, 0))
            for i, xyz in enumerate((centered, None, candidate)):
                obs = Observation("target", xyz) if xyz else Observation("target_absent")
                view.frames.append((sim.now - (2-i)/15, obs))
            view.ready.wait = lambda timeout: setattr(sim, "now", sim.now + timeout)
            with patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now):
                result = runner.acquire_target(sim.now-0.2, timeout=0.1,
                                               reference=runner.target_reference(centered))
            self.assertEqual(centered if candidate == centered else None, result)

    def test_four_votes_for_different_object_cannot_replace_confirmed_cup(self):
        runner, sim, view, _ = self._make_harness((0.72, 0))
        ref = runner.target_reference((0.036, -0.10, 0.72))
        for i in range(5):
            view.frames.append((sim.now - (4-i)/15, Observation("target", (0.24, -0.10, 0.72))))
        view.ready.wait = lambda timeout: setattr(sim, "now", sim.now + timeout)
        with patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now):
            self.assertIsNone(runner.acquire_target(sim.now-0.3, timeout=0.1, reference=ref))

    def test_failed_confirmations_are_bounded_and_camera_errors_still_abort(self):
        runner, sim, view, _ = self._make_harness((0.6, 0))
        view.frames.append((time.monotonic(), Observation("target_clipped")))
        with patch.object(runner, "acquire_target", return_value=None), \
             patch.object(runner, "smooth_scan", return_value=True) as scan:
            with self.assertRaisesRegex(DemoError, "No stable"):
                runner.search_360(lambda _sample: None)
            self.assertEqual(4, scan.call_count)
        with patch.object(runner, "acquire_target", side_effect=DemoError("camera disconnected")), \
             patch.object(runner, "smooth_scan") as scan:
            with self.assertRaisesRegex(DemoError, "camera disconnected"):
                runner.search_360(lambda _sample: None)
            scan.assert_not_called()

    def test_gyro_retries_motion_but_rejects_persistent_motion_or_faults(self):
        retries = []
        retry = lambda: retries.append(True)
        with patch("timed_pickup.time.sleep"), patch.object(
                timed_pickup.Yaw, "rate", side_effect=[-8, 8]*120 + [0.4]*241):
            yaw = timed_pickup.Yaw(None, lambda: None, on_retry=retry)
        self.assertAlmostEqual(0.4, yaw.bias)
        self.assertEqual(1, len(retries))
        with patch("timed_pickup.time.sleep"), patch.object(timed_pickup.Yaw, "rate", return_value=25):
            with self.assertRaisesRegex(DemoError, "Keep the robot still"):
                timed_pickup.Yaw(None, lambda: None, on_retry=retry)
        self.assertEqual(3, len(retries))
        with patch.object(timed_pickup.Yaw, "rate", side_effect=DemoError("I2C")):
            with self.assertRaisesRegex(DemoError, "I2C"):
                timed_pickup.Yaw(None, lambda: None, on_retry=retry)
        self.assertEqual(3, len(retries))

    def test_blocking_obstacle_triggers_45deg_sqrt2_detour_and_two_segment_return(self):
        # Cup straight ahead at (0.75, 0.0), obstacle blocking slightly right at trigger zone (0.33, -0.02).
        runner, sim, view, run = self._make_harness(
            (0.75, 0.0),
            obstacle_world_xy=(0.33, -0.02),
            vp_overrides={"obstacle_lateral_margin_m": 0.15, "obstacle_detour_deg": 45.0},
        )
        run()
        stages = [e["stage"] for e in view.events]
        self.assertIn("Detour_turn", stages)
        self.assertIn("Detour_drive", stages)
        self.assertIn("Reacquiring", stages)
        self.assertIn("Complete", stages)
        # Obstacle was slightly right (+x_grip), so detour turns LEFT (+45 deg).
        self.assertIsNotNone(runner.detour_waypoint)
        wx, wy = runner.detour_waypoint
        self.assertAlmostEqual(0.33, wx, delta=0.05)
        self.assertGreater(wy, 0.30)
        # Return trip visits detour waypoint then returns to (0, 0).
        returns = [e["detail"] for e in view.events if e["stage"] == "Returning"]
        self.assertEqual(2, len(returns))
        self.assertIn("detour waypoint", returns[0])
        self.assertIn("origin", returns[1])
        self.assertLess(math.hypot(runner.x_m, runner.y_m), 0.02)

    def test_side_obstacle_outside_lateral_margin_takes_direct_path(self):
        runner, _sim, view, run = self._make_harness(
            (0.65, 0.0),
            obstacle_world_xy=(0.35, 0.25),
            vp_overrides={"obstacle_center_x_m": 0.025, "obstacle_lateral_margin_m": 0.145},
        )
        run()
        stages = [e["stage"] for e in view.events]
        self.assertNotIn("Detour_turn", stages)
        self.assertIsNone(runner.detour_waypoint)
        self.assertIn("Complete", stages)

        # Left boundary (-11 cm with 1 cm margin -> -12 cm) triggers detour, while -14 cm is clear.
        _r2, _s2, view_left, run_left = self._make_harness(
            (0.70, 0.0),
            obstacle_world_xy=(0.33, 0.146),  # cam_x = -0.146 + 0.036 = -0.110 m (-11.0 cm)
            vp_overrides={"obstacle_center_x_m": 0.025, "obstacle_lateral_margin_m": 0.145},
        )
        run_left()
        self.assertIn("Detour_turn", [e["stage"] for e in view_left.events])

    def test_too_close_obstacle_aborts_before_detour_turn(self):
        _runner, sim, _view, run = self._make_harness(
            (0.60, 0.0),
            obstacle_world_xy=(0.18, 0.0),
            vp_overrides={"obstacle_lateral_margin_m": 0.15, "obstacle_min_z_m": 0.22},
        )
        with self.assertRaisesRegex(DemoError, "too close to detour"):
            run()
        self.assertFalse(any(e[0] == "drive_counts" for e in sim.events))

    def test_non_strict_grasp_continues_without_plateau_or_slip_abort(self):
        runner, sim, view, run = self._make_harness(
            (0.55, 0.0),
            vp_overrides={"strict_grasp_check": False},
        )
        orig_latest = runner.nano.latest
        cnt = {"n": 0}

        def noisy_latest(timeout=0):
            pitch, lift, jaw = orig_latest(timeout)
            if sim.jaw_pwm >= 1100:
                cnt["n"] += 1
                jaw = 230 + (12 if cnt["n"] % 2 else 0)
            elif sim.jaw_pwm == 0:
                jaw = 80
            return (pitch, lift, jaw)

        def noisy_sample(_seconds, guard=None):
            if guard:
                guard()
            return noisy_latest()[2]

        runner.nano.latest = noisy_latest
        runner.nano.jaw_sample = noisy_sample
        runner.read_pot = noisy_latest
        run()
        stages = [e["stage"] for e in view.events]
        self.assertIn("Contact", stages)
        self.assertIn("Hold_released", stages)
        self.assertIn("Complete", stages)
        self.assertGreater(cnt["n"], 0)

    def test_detour_trim_shortens_first_leg(self):
        runner, _sim, view, run = self._make_harness(
            (0.80, 0.0),
            obstacle_world_xy=(0.34, 0.0),
            vp_overrides={
                "obstacle_center_x_m": 0.025,
                "obstacle_lateral_margin_m": 0.145,
                "obstacle_trigger_z_m": 0.34,
                "obstacle_detour_trim_cm": 22.0,
            },
        )
        run()
        stages = [e["stage"] for e in view.events]
        self.assertIn("Detour_drive", stages)
        self.assertIn("Complete", stages)
        self.assertIsNotNone(runner.detour_waypoint)
        # Un-trimmed ~48.1 cm minus 22 cm trim hits 32.0 cm floor.
        self.assertLess(math.hypot(*runner.detour_waypoint), 0.36)
        self.assertGreater(math.hypot(*runner.detour_waypoint), 0.28)

    def test_direct_approach_runs_until_obstacle_reaches_trigger_zone(self):
        runner, _sim, view, run = self._make_harness(
            (0.95, 0.0),
            obstacle_world_xy=(0.48, 0.0),
            vp_overrides={
                "obstacle_center_x_m": 0.025,
                "obstacle_lateral_margin_m": 0.145,
                "obstacle_trigger_z_m": 0.34,
                "obstacle_detour_trim_cm": 0.0,
            },
        )
        run()
        stages = [e["stage"] for e in view.events]
        self.assertIn("Aligning", stages)
        self.assertIn("Detour_turn", stages)
        self.assertLess(stages.index("Aligning"), stages.index("Detour_turn"))
        self.assertIn("Complete", stages)
        self.assertIsNotNone(runner.detour_waypoint)
        self.assertAlmostEqual(0.48, runner.detour_waypoint[0], delta=0.06)
        self.assertGreater(runner.detour_waypoint[1], 0.24)
        self.assertLess(math.hypot(runner.x_m, runner.y_m), 0.02)

    def test_dropoff_accepts_small_settled_lift_offset_and_opens_after_pitch(self):
        runner, sim, view, run = self._make_harness(
            (0.55, 0.0), vp_overrides={"strict_grasp_check": False})
        original = runner.nano.latest
        def measured(timeout=0):
            pitch, lift, jaw = original(timeout)
            if sim.lift_pwm == 1680:
                lift = 382
            elif sim.lift_pwm == 1590:
                lift = 388
            return pitch, lift, jaw

        runner.nano.latest = runner.feedback_guard = measured
        run()
        stages = [e["stage"] for e in view.events]
        self.assertEqual(["Lift_restored", "Wrist_restored", "Jaw_open", "Complete"], stages[-4:])
        self.assertIn("388, initial 382", view.events[-4]["detail"])
        self.assertEqual([("lift", 1590), ("pitch", 1751), ("gripper", 550), ("gripper", 0)],
                         sim.events[-5:-1])
        self.assertEqual("timed_drive", sim.events[-1][0])
        self.assertLess(sim.events[-1][2], 0)

    def test_small_pitch_offset_rechecked_but_large_or_growing_error_rejected(self):
        runner, sim, _, _ = self._make_harness((0.55, 0.0))
        with patch("timed_pickup.pose_sample", side_effect=[(445, 0, 0), (446, 0, 0)]) as sample:
            self.assertEqual((1900, 446), timed_pickup.restore_axis_adc(
                runner.robot, "pitch", 0, 464, 1900, 1610, 1900, runner.guard))
            self.assertEqual(2, sample.call_count)
        for readings in ([(431, 0, 0)], [(453, 0, 0), (441, 0, 0)]):
            with patch("timed_pickup.pose_sample", side_effect=readings):
                with self.assertRaisesRegex(DemoError, "Could not restore original pitch"):
                    timed_pickup.restore_axis_adc(
                        runner.robot, "pitch", 0, 464, 1900, 1610, 1900, runner.guard)

    def test_loaded_lift_can_finish_with_offset_but_stalled_lift_cannot(self):
        runner, sim, view, _ = self._make_harness((0.55, 0.0))
        with patch("timed_pickup.pose_sample", side_effect=[(435, 401, 290), (435, 402, 290)]):
            self.assertEqual((1590, 402), timed_pickup.restore_axis_adc(
                runner.robot, "lift", 1, 382, 1590, 1590, 1790, lambda: (435, 452, 290)))
        with patch("timed_pickup.pose_sample", return_value=(435, 450, 290)):
            with self.assertRaisesRegex(DemoError, "Could not restore original lift"):
                timed_pickup.restore_axis_adc(
                    runner.robot, "lift", 1, 434, 1590, 1590, 1790, lambda: (435, 450, 290))

    def test_open_jaw_tolerates_small_offset_after_settling(self):
        runner, sim, view, _ = self._make_harness((0.55, 0.0))
        with patch.object(runner.nano, "jaw_sample", side_effect=[158, 121, 120]):
            vision_pickup.open_jaw(runner.robot, runner.nano, runner.config, runner.guard, view, stage="Jaw_open")
        self.assertEqual("Jaw_open", view.stage)
        self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events)

    def test_dropoff_at_90_adc_releases_pwm_then_reverses_once(self):
        runner, sim, view, run = self._make_harness((0.55, 0.0))
        runner.config["gripper_open_adc"] = 114
        original = runner.nano.jaw_sample
        opening = iter([90, 87, 92, 90])

        def sample(seconds, guard):
            if sim.jaw_pwm == 550:
                return next(opening)
            return original(seconds, guard)

        with patch.object(runner.nano, "jaw_sample", side_effect=sample):
            run()
        self.assertEqual("Complete", view.stage)
        self.assertEqual("Jaw_open", view.events[-2]["stage"])
        self.assertIn("[92, 90]", view.events[-2]["detail"])
        self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events[-3:-1])
        self.assertEqual(1, sum(e[0] == "timed_drive" for e in sim.events))
        self.assertEqual(("timed_drive", 1), sim.events[-1][:2])
        self.assertLess(sim.events[-1][2], 0)

    def test_restore_failure_does_not_open_or_reverse_even_with_non_strict_grasp(self):
        runner, sim, view, run = self._make_harness(
            (0.55, 0.0), vp_overrides={"strict_grasp_check": False})
        original = vision_pickup.restore_axis_adc
        def fail_pitch(robot, axis, *args):
            if axis == "pitch":
                raise DemoError("Nano feedback disconnected")
            return original(robot, axis, *args)

        with patch("vision_pickup.restore_axis_adc", side_effect=fail_pitch):
            with self.assertRaisesRegex(DemoError, "Nano feedback disconnected"):
                run()
        self.assertEqual("Lift_restored", view.stage)
        self.assertEqual(1, sim.events.count(("gripper", 550)))  # startup only
        self.assertFalse(any(e[0] == "timed_drive" for e in sim.events))

    def test_jaw_closure_replays_recorded_feedback_without_extra_median_waits(self):
        # Measured D8 feedback from Button A run 5 (550 -> 1478 us).
        readings = iter([107, 130, 141, 150, 177, 177, 186, 203, 211, 229, 233,
                         241, 251, 255, 264, 271, 276, 290, 292])
        runner, sim, _, _ = self._make_harness((0.55, 0.0))
        with patch.object(runner.robot, "axis") as axis, \
             patch.object(runner.nano, "jaw_sample", return_value=292) as median, \
             patch("timed_pickup.time.sleep") as sleep:
            guard = lambda: (435, 382, next(readings))
            result = timed_pickup.close_gently(runner.robot, runner.nano, 550, 114, 1560,
                                                104, guard, minimum_gap_adc=80)
        self.assertEqual((1478, 292), result)
        median.assert_called_once_with(0.030, guard)
        self.assertTrue(all(c.args[1] <= 1560 for c in axis.call_args_list))
        self.assertTrue(all(c.args[0] <= 0.055 for c in sleep.call_args_list))

    def test_scan_one_continuous_lap_at_different_battery_speeds(self):
        for direction, gain in ((-1, 0.4), (1, 0.8), (-1, 1.1), (-1, 1.2)):
            with self.subTest(direction=direction, gain=gain):
                runner, sim, view, _ = self._make_harness((0.5, 0.0))
                outputs = []
                sim.yaw_deg = 85.0
                def steer(control, guard):
                    for tick in range(575):  # Host hard deadline at 11.5 s.
                        sim.now += 0.02
                        view.frames.append((sim.now, Observation("target_absent")))
                        guard()
                        out = control(tick * 0.02, (-direction*tick*6, direction*tick*6))
                        if out is None:
                            return
                        left, right = out
                        self.assertEqual(-left, right)
                        self.assertGreater(direction * right, 0)
                        self.assertLessEqual(abs(right), 100)
                        if outputs:
                            self.assertLessEqual(abs(outputs[-1] - right), 3)
                        outputs.append(right)
                        sim.yaw_deg += right * gain * 0.02
                    self.fail("Exceeded host steering deadline")

                with patch.object(runner.robot, "steer", side_effect=steer) as motor, \
                     patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now):
                    self.assertFalse(runner.smooth_scan(lambda _s: None, scan_dir=direction))
                motor.assert_called_once()
                self.assertTrue(365 <= direction * (sim.yaw_deg - 85) < 367)
                self.assertLess(len(outputs)*0.02, 11.0)
                if gain == 1.2:  # Measured fast battery: PWM 56 gave about 67 deg/s.
                    self.assertGreater(len(outputs) * 0.02, 7.5)
                    self.assertLess(len(outputs) * 0.02, 9.5)
                    self.assertLess(abs(outputs[-1]), 56)

    def test_confirmed_cup_survives_dropout_before_center_without_reversing(self):
        runner, sim, view, _ = self._make_harness((0.5, 0.0))
        def steer(control, guard):
            # A real cup at -60 deg. Four good frames only, then a dropout
            # while crossing center. Stopping still requires stationary recheck.
            for tick in range(120):
                sim.now += 1 / 15
                sim.yaw_deg = -3.0 * tick
                runner.yaw.velocity = -45.0
                obs = Observation("target_absent")
                if 11 <= tick <= 14:
                    offset = math.radians(60.0 + sim.yaw_deg)
                    obs = Observation("target", (0.036 + 0.5 * math.sin(offset), 0, 0.5 * math.cos(offset)))
                view.frames.append((sim.now, obs))
                guard()
                result = control(tick / 15, (20*tick, -20*tick))
                if result is None:
                    self.assertEqual("target_absent", obs.code)
                    return
                self.assertGreater(result[0], 0)
                self.assertLess(result[1], 0)
            self.fail("Passed the confirmed bearing")

        runner.robot.steer = steer
        with patch("vision_pickup.time.monotonic", side_effect=lambda: sim.now):
            self.assertTrue(runner.smooth_scan(lambda _: None))
        self.assertTrue(-58 <= sim.yaw_deg <= -55)
        self.assertIn("peak=4/5, valid=4/", view.detail)

    def test_stalled_scan_stops_before_host_timeout_without_restart(self):
        runner, sim, view, _ = self._make_harness((0.5, 0.0))
        def steer(control, guard):
            view.frames.append((time.monotonic(), Observation("target_absent")))
            guard()
            control(11.0, (0, 0))

        with patch.object(runner.robot, "steer", side_effect=steer) as motor:
            with self.assertRaisesRegex(DemoError, "scan too slow"):
                runner.smooth_scan(lambda _s: None)
            motor.assert_called_once()

    def test_startup_always_opens_even_if_already_open_and_releases_pwm(self):
        runner, sim, view, run = self._make_harness((0.5, 0.0), no_target=True)
        with self.assertRaisesRegex(DemoError, "No target"):
            run()
        self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events)

    def test_startup_uses_stability_under_pwm_instead_of_absolute_adc(self):
        for adc in (78, 80, 86, 114, 150):
            with self.subTest(adc=adc):
                runner, sim, view, run = self._make_harness((0.5, 0.0))
                runner.config["gripper_open_adc"] = 114
                sample = runner.nano.jaw_sample
                def measured(seconds, guard):
                    if sim.events == [("gripper", 550)]:
                        self.assertEqual(550, sim.jaw_pwm)
                        return adc
                    return sample(seconds, guard)
                with patch.object(runner.nano, "jaw_sample", side_effect=measured):
                    run()
                self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events[:2])
                self.assertIn(f"[{adc}, {adc}]", view.events[0]["detail"])
                self.assertEqual("Complete", view.stage)

    def test_slow_open_waits_for_stability_and_releases_on_error(self):
        runner, sim, view, run = self._make_harness((0.5, 0.0))
        with patch.object(runner.nano, "jaw_sample", side_effect=[246, 155, 104, 101]):
            vision_pickup.open_jaw(runner.robot, runner.nano, runner.config, runner.guard, view, stage="Startup_open")
        self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events)
        sim.events.clear()
        with patch.object(runner.nano, "jaw_sample", side_effect=[220, 180, 135, 102]):
            with self.assertRaisesRegex(DemoError, "still moving"):
                run()
        self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events)
        sim.events.clear()
        with patch.object(runner.nano, "jaw_sample", side_effect=FeedbackError("lost Nano")):
            with self.assertRaisesRegex(FeedbackError, "lost Nano"):
                run()
        self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events)

    def test_startup_preserves_current_pitch_angle_without_lowering(self):
        runner, sim, view, run = self._make_harness(
            (0.55, 0.0),
            vp_overrides={"strict_grasp_check": False},
        )
        orig_latest = runner.nano.latest

        def high_pitch_latest(timeout=0):
            pitch, lift, jaw = orig_latest(timeout)
            if sim.pitch_pwm in (1700, 1844):
                pitch = 475
            return (pitch, lift, jaw)

        runner.nano.latest = high_pitch_latest
        runner.feedback_guard = high_pitch_latest
        run()
        stages = [e["stage"] for e in view.events]
        self.assertNotIn("Startup_reset", stages)
        self.assertTrue(any("475," in e["detail"] for e in view.events if e["stage"] == "Initial"))
        self.assertEqual([("gripper", 550), ("gripper", 0)], sim.events[:2])
        self.assertIn("Complete", stages)
        pitch_events = [e for e in sim.events if e[0] == "pitch"]
        self.assertEqual([("pitch", 1900)], pitch_events[:1])


class VisionTest(unittest.TestCase):
    def setUp(self):
        self.color = np.zeros((120, 160, 3), np.uint8)
        self.depth = np.full((120, 160), 900, np.uint16)
        self.cfg = vision_settings({})
        # Orange cube on the left. The background and other areas have a
        # valid but different depth.
        self.color[49:79, 25:55] = (0, 125, 255)
        self.depth[49:79, 25:55] = 425
        self.depth[49:79, 25:28] = 900

    def detect(self):
        return detect(self.color, self.depth, 0.001,
                      lambda pixel, z: ((pixel[0] - 80) * z / 100, 0, z), self.cfg)

    def test_measure_inside_orange_mask(self):
        result = self.detect()
        self.assertEqual("target", result.code)
        self.assertAlmostEqual(0.425, result.xyz[2])
        self.assertLess(result.xyz[0], 0)
        self.assertGreater(result.samples, 100)
        self.color[:] = 0
        self.assertEqual("target_absent", self.detect().code)

    def test_missing_depth_and_ambiguous_colour(self):
        self.depth[49:79, 25:55] = 0
        self.assertEqual("invalid_target_depth", self.detect().code)
        self.depth[49:79, 25:55] = 425
        self.color[49:79, 85:115] = (0, 125, 255)
        self.depth[49:79, 85:115] = 2500
        self.assertEqual("target", self.detect().code)
        self.depth[49:79, 85:115] = 900
        self.assertEqual("ambiguous_target", self.detect().code)

    def test_single_target_rejects_clipped_dark_and_bad_depth_before_ranking(self):
        self.cfg.update(single_target=True, min_core_chroma=16,
                        hsv_lower=[40, 55, 16], hsv_upper=[84, 255, 255])
        self.color[:] = 0
        green = (45, 145, 20)
        self.color[50:72, 67:83] = green
        self.color[40:80, :40] = green  # touches image edge
        self.color[40:80, 111:151] = (16, 24, 15)  # dark equipment
        self.color[82:112, 48:98] = green
        self.depth[82:112, 48:73] = 400  # inconsistent foreground/background
        result = self.detect()
        self.assertEqual("target", result.code)
        self.assertEqual((67, 50, 16, 22), result.box)
        self.color[:, :105] = 0
        self.assertEqual("weak_target_color", self.detect().code)

    def test_clipped_and_misaligned(self):
        self.color[:] = 0
        self.color[49:79, :30] = (0, 125, 255)
        self.assertEqual("target_clipped", self.detect().code)
        self.assertEqual("incomplete_rgbd",
                         detect(self.color, self.depth[:, :120], 0.001, None, self.cfg).code)

    def test_small_cup_straddling_old_roi_boundary(self):
        cfg = vision_settings(json.loads(Path(__file__).with_name("calibration.example.json").read_text())["vision"])
        color = np.zeros((240, 424, 3), np.uint8)
        color[56:62, 165:179] = (45, 145, 20)
        color[62:76, 167:177] = (45, 145, 20)
        depth = np.full((240, 424), 720, np.uint16)
        obs = detect(color, depth, 0.001, lambda pixel, z: (-0.094, -0.11, z), cfg)
        self.assertEqual("target", obs.code)
        self.assertAlmostEqual(0.72, obs.xyz[2], places=3)

    def test_green_t_cup_shape_filter_accepts_flanged_cup_and_rejects_distractors(self):
        green_cfg = vision_settings({
            "hsv_lower": [45, 95, 25], "hsv_upper": [92, 255, 255],
            "roi": [0.0, 0.25, 1.0, 1.0],
            "min_fill": 0.45, "max_aspect": 2.4, "min_aspect_hw": 0.75,
            "min_solidity": 0.72, "min_top_fraction": 0.49,
            "min_top_to_bottom_width": 1.12, "single_target": True,
        })
        green_bgr = (45, 145, 20)
        deproject = lambda pixel, z: ((pixel[0] - 80) * z / 100, 0, z)

        # Uniform square, horizontal strip, and upside-down T should all be rejected.
        for draw_bad in (
            lambda img: img.__setitem__((slice(45, 85), slice(60, 100)), green_bgr),
            lambda img: img.__setitem__((slice(65, 85), slice(40, 110)), green_bgr),
            lambda img: (
                img.__setitem__((slice(45, 70), slice(72, 88)), green_bgr),
                img.__setitem__((slice(70, 88), slice(58, 102)), green_bgr),
            ),
        ):
            color = np.zeros((120, 160, 3), np.uint8)
            depth = np.full((120, 160), 450, np.uint16)
            draw_bad(color)
            self.assertEqual("target_absent", detect(color, depth, 0.001, deproject, green_cfg).code)

        # Upright T-cup wins over a larger plain green rectangle distractor.
        color = np.zeros((120, 160, 3), np.uint8)
        depth = np.full((120, 160), 900, np.uint16)
        color[40:88, 20:68] = green_bgr  # Large plain square distractor
        depth[40:88, 20:68] = 500
        color[42:54, 96:130] = green_bgr  # T-cup top flange (34 px wide)
        color[54:86, 104:122] = green_bgr  # T-cup narrower stem (18 px wide)
        depth[42:86, 96:130] = 380
        res = detect(color, depth, 0.001, deproject, green_cfg)
        self.assertEqual("target", res.code)
        self.assertAlmostEqual(0.38, res.xyz[2])
        self.assertGreater(res.xyz[0], 0)

        # Bottom-edge clipped T-cup at close range remains valid in single_target mode.
        close_color = np.zeros((120, 160, 3), np.uint8)
        close_depth = np.full((120, 160), 260, np.uint16)
        close_color[78:94, 60:104] = green_bgr
        close_color[94:120, 70:94] = green_bgr
        close_res = detect(close_color, close_depth, 0.001, deproject, green_cfg)
        self.assertEqual("target", close_res.code)
        self.assertAlmostEqual(0.26, close_res.xyz[2])

        # With soft T-shape ranking (min_top_to_bottom_width=0.0), a smaller T-cup still
        # beats a larger plain green block while glare-affected frames remain detectable.
        soft_cfg = vision_settings({
            "hsv_lower": [40, 55, 16], "hsv_upper": [84, 255, 255],
            "roi": [0.0, 0.25, 1.0, 1.0],
            "min_fill": 0.35, "max_aspect": 2.5, "min_aspect_hw": 0.55,
            "min_solidity": 0.62, "min_top_fraction": 0.45,
            "min_top_to_bottom_width": 0.0, "max_depth_spread_m": 0.085,
            "single_target": True,
        })
        soft_res = detect(color, depth, 0.001, deproject, soft_cfg)
        self.assertEqual("target", soft_res.code)
        self.assertAlmostEqual(0.38, soft_res.xyz[2])

        jpg = encode(color, soft_res, obstacle=Observation("target", (0.02, 0.04, 0.32), (20, 60, 20, 20), (30, 70), 80))
        self.assertTrue(jpg.startswith(b"\xff\xd8"))

    def test_calibration_fit(self):
        camera = np.array([[0.1, 0, 0.4], [-0.1, 0, 0.3], [0.1, 0.06, 0.3],
                           [-0.16, 0.06, 0.42], [0.06, 0.1, 0.3], [-0.1, 0.1, 0.45]])
        rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        translation = [0.1, -0.05, 0.3]
        body = camera @ rotation.T + translation
        fitted, offset, errors = fit_camera_to_body(camera, body)
        np.testing.assert_allclose(rotation, fitted, atol=1e-10)
        np.testing.assert_allclose(translation, offset, atol=1e-10)
        self.assertLess(max(errors), 1e-10)


class FakeRobot:
    def __init__(self):
        self.events = []
        self.jaw = CALIBRATION["gripper_open_us"]
        self.blind = False
        self.excess = False

    def axis(self, name, pulse, guard=None):
        if guard:
            guard()
        self.events.append((name, pulse))
        if name == "gripper":
            self.jaw = pulse
        if name == "lift":
            self.blind = pulse == CALIBRATION["lift_down_us"]

    def move(self, left, right, pwm, guard, *, progress=None):
        guard()
        self.events.append(("move", left, right, pwm))
        if progress:
            progress(left * 3 if self.excess else left, right)
        return left, right


class FakeNano:
    def __init__(self, robot, blocked=True):
        self.robot = robot
        self.blocked = blocked
        self.disconnected = False

    def latest(self, timeout=0):
        if self.disconnected:
            raise FeedbackError("Fresh Nano feedback is missing")
        actual = min(800, max(350, 800 + (self.robot.jaw - 1700) * 0.75))
        return (400, 400, max(actual, 620) if self.blocked else actual)

    def refresh(self, timeout):
        return self.latest(timeout)

    def jaw_sample(self, seconds, guard=None):
        if guard:
            guard()
        return self.latest()[2]


class Scene(View):
    def __init__(self, robot):
        super().__init__()
        self.robot = robot

    def current(self):
        stamp = time.monotonic()
        return stamp, (Observation("target_absent") if self.robot.blind
                       else Observation("target", (0.06, 0.0, 0.50)))

    def report(self, stage, detail, **extra):
        self.stage = stage
        self.events.append({"stage": stage, "detail": detail, **extra})

    def gripper(self, code, **values):
        self.grip = {"event": code, **values}
        self.events.append(self.grip)


class SimulatedPickup(Pickup):
    def __init__(self, robot, nano):
        geometry = Geometry(np.eye(3), np.zeros(3), np.array([0.21, 0.0, 0.025]), 0)
        super().__init__(robot, nano, CALIBRATION, geometry, AUTO, Scene(robot))
        self.world_cube = (0.52, 0.065, 0.025)
        self.measurements = 0
        self.lost_after = None

    def stable(self, after, timeout=1.15, allow_absent=False):
        self.measurements += 1
        if self.measurements == 1:
            return None  # Find it on the first search turn.
        if self.lost_after is not None and self.measurements > self.lost_after:
            raise DemoError("Target lost or unreliable before handoff: target_absent")
        return time.monotonic(), np.asarray(self.pose.body(self.world_cube))

    def settle(self, seconds, guard):
        guard()


class ProtocolTest(unittest.TestCase):
    def test_lift_after_return_retries_identical_d8_packet_until_ack(self):
        for dropped in range(4):
            robot = Robot.__new__(Robot)
            robot.seq, robot.require_auto, robot.signature = 255, True, RELEASE_SIGNATURE
            clock, writes, checks = [0.0], [], []
            active = [0]
            def status():
                if len(writes) <= dropped:
                    return 255, 2, 0, 9000, 9000
                active[0] += 1
                return 2, (1 if active[0] < 6 else 2), 0, 9000, 9000

            robot.status = status
            robot._write_command = lambda *packet: writes.append(packet)
            with patch("robot.time.monotonic", side_effect=lambda: clock[0]), \
                 patch("robot.time.sleep", side_effect=lambda t: clock.__setitem__(0, clock[0]+t)):
                robot.axis("lift", 1725, lambda: checks.append(clock[0]))
            self.assertEqual([(2, 2, 1, 1725, 0)] * (1 + dropped), writes)
            self.assertEqual(2, robot.seq)
            self.assertGreater(len(checks), len(writes))

    def test_no_replay_for_drive_reset_fault_or_other_command_and_bounded_servo_retry(self):
        for op, status, count in (
                (1, (255, 2, 0), 1), (2, (0, 0, 0), 1), (2, (255, 3, 5), 1),
                (2, (7, 2, 0), 1), (2, (255, 2, 0), 4), (2, (255, 1, 0), 1)):
            robot = Robot.__new__(Robot)
            robot.seq, robot.require_auto, robot.signature = 255, True, RELEASE_SIGNATURE
            clock, writes = [0.0], []
            robot.status = lambda: (*status, 0, 0) if writes else (255, 2, 0, 0, 0)
            robot._write_command = lambda *packet: writes.append(packet)
            with patch("robot.time.monotonic", side_effect=lambda: clock[0]), \
                 patch("robot.time.sleep", side_effect=lambda t: clock.__setitem__(0, clock[0]+t)):
                with self.assertRaises(DemoError):
                    robot.motion(op, 1, 1725)
            self.assertEqual(count, len(writes))
            self.assertLess(clock[0], 0.46)

    def test_nano_waits_out_pre_reset_line_before_startup(self):
        clock = [1.0]
        class Stream:
            def reset_input_buffer(self):
                pass
            def read_all(self):
                if clock[0] == 1.0:
                    return b"410,400,80\n"
                return b"441,438,94\n" if clock[0] >= 2.4 else b""
        with patch("robot.time.monotonic", side_effect=lambda: clock[0]), \
             patch("robot.time.sleep", side_effect=lambda t: clock.__setitem__(0, clock[0]+t)):
            self.assertEqual((441, 438, 94), protocol.Nano(Stream()).wait_for_stream(5))
            self.assertGreaterEqual(clock[0], 2.5)
            clock[0] = 1.0
            with self.assertRaises(FeedbackError):
                protocol.Nano(Stream()).wait_for_stream(0.5)

    def test_stop_retries_only_stop_and_keeps_feedback_live(self):
        for dropped in (0, 1, 2, 3):
            with self.subTest(dropped=dropped):
                robot = Robot.__new__(Robot)
                robot.seq = 15
                now = [0.0]
                checks, writes = [], []
                def send(op):
                    writes.append((op, now[0]))
                    robot.seq = 255
                    return 255

                robot.send = send
                robot.status = lambda: ((15, 1, 0, 2080, 2100) if len(writes) <= dropped
                                        else (255, 2, 0, 2080, 2100))
                with patch("robot.time.monotonic", side_effect=lambda: now[0]), \
                     patch("robot.time.sleep", side_effect=lambda t: now.__setitem__(0, now[0]+t)):
                    robot.stop(guard=lambda: checks.append(now[0]))
                self.assertEqual([0] * (dropped + 1), [op for op, _ in writes])
                self.assertLess(now[0], 0.15)
                if dropped:
                    self.assertTrue(checks)
                    self.assertLessEqual(now[0] - checks[-1], 0.02)

    def test_unconfirmed_stop_reset_or_fault_never_allows_new_motion(self):
        for status in ((15, 1, 0, 0, 0), (0, 0, 0, 0, 0), (15, 3, 7, 0, 0),
                       (255, 2, 7, 0, 0), (16, 1, 0, 0, 0)):
            with self.subTest(status=status):
                robot = Robot.__new__(Robot)
                robot.seq = 15
                robot.status = lambda: status
                now = [0.0]
                with patch.object(robot, "send", return_value=255) as send, \
                     patch("robot.time.monotonic", side_effect=lambda: now[0]), \
                     patch("robot.time.sleep", side_effect=lambda t: now.__setitem__(0, now[0]+t)):
                    with self.assertRaisesRegex(DemoError, "STOP"):
                        robot.stop(guard=lambda: None)
                self.assertEqual(4 if status[:3] == (15, 1, 0) else 1, send.call_count)
                self.assertTrue(all(call.args == (0,) for call in send.call_args_list))
                self.assertLess(now[0], 0.37)

    def test_external_stop_is_not_a_motion_acknowledgement(self):
        robot = Robot.__new__(Robot)
        robot.seq = 67
        robot.require_auto = True
        statuses = iter([(67, 2, 0, 0, 0), (255, 2, 0, 0, 0)])
        robot.status = lambda: next(statuses)
        robot.send = lambda *_: 68
        with self.assertRaisesRegex(DemoError, "interrupted"):
            robot.motion(1, 40, 40, 160)

    def test_zero_pulse_requires_d8_and_button_presses_accepts_d7_d8(self):
        robot = Robot.__new__(Robot)
        robot.signature = BUTTON_SIGNATURE
        with self.assertRaisesRegex(DemoError, "D8"):
            robot.axis("gripper", 0)
        calls = []
        robot.signature = RELEASE_SIGNATURE
        robot.motion = lambda op, idx, pulse, guard=None: calls.append((op, idx, pulse))
        robot.axis("gripper", 0)
        robot.axis("pitch", 2200)
        self.assertEqual([(2, 2, 0), (2, 0, 2200)], calls)

        class FakeMsg:
            @staticmethod
            def read(_addr, length):
                return bytearray([RELEASE_SIGNATURE] + [0] * (length - 2) + [7])

        class FakeBus:
            @staticmethod
            def i2c_rdwr(_req):
                pass

        self.assertEqual(7, button_presses(FakeBus(), FakeMsg()))


class TimedPickupReleaseTest(unittest.TestCase):
    def _run_timed(self, passive_jaw_after_release, initial_adc=(444, 434, 80), close_limit=None):
        config = {
            "wheel_diameter_mm": 70,
            "lift_down_us": 1680,
            "lift_up_us": 1850,
            "pitch_pickup_us": 1700,
            "pitch_up_us": 1900,
            "gripper_open_us": 550,
            "gripper_open_adc": 102,
        }
        if close_limit is not None:
            config["gripper_close_limit_us"] = close_limit

        class FakeTimedRobot:
            def __init__(self):
                self.signature = RELEASE_SIGNATURE
                self.seq = 0
                self.events = []
                self.lift_pwm = 0
                self.pitch_pwm = 0
                self.jaw_pwm = 0

            def axis(self, name, pulse, guard=None):
                if guard:
                    guard()
                self.events.append((name, pulse))
                if name == "lift":
                    self.lift_pwm = pulse
                elif name == "pitch":
                    self.pitch_pwm = pulse
                elif name == "gripper":
                    self.jaw_pwm = pulse

            def steer(self, control, guard):
                guard()
                self.events.append(("steer", yaw.angle))
                return (1000, 1000)

        class FakeYaw:
            def __init__(self):
                self.angle = 0.0
                self.velocity = 0.0

            def check_update_timing(self):
                pass

            def reset_update_timing(self):
                pass

            def feedback_rate(self):
                return 50.0

        class FakeTimedNano:
            def __init__(self, robot):
                self.robot = robot
                self.grasped = False

            def current(self):
                if self.robot.lift_pwm == 0:
                    lift = initial_adc[1]
                elif self.robot.lift_pwm == 1850:
                    lift = 480
                else:
                    lift = 434
                if self.robot.pitch_pwm == 0:
                    pitch = initial_adc[0]
                elif self.robot.pitch_pwm == 1900:
                    pitch = 480
                else:
                    pitch = 444
                if self.robot.jaw_pwm >= 890:
                    self.grasped = True
                if self.robot.jaw_pwm == 550:
                    self.grasped = False
                    jaw = 102
                elif self.robot.jaw_pwm == 0:
                    jaw = passive_jaw_after_release if self.grasped else initial_adc[2]
                elif self.robot.jaw_pwm >= 890:
                    jaw = 195
                else:
                    jaw = min(195, round(102 + (self.robot.jaw_pwm - 550) * 0.25))
                return (pitch, lift, jaw)

            def jaw_sample(self, seconds, guard=None):
                if guard:
                    guard()
                return self.current()[2]

        robot = FakeTimedRobot()
        nano = FakeTimedNano(robot)
        yaw = FakeYaw()

        def guard():
            return nano.current()

        with patch("timed_pickup.time.sleep"), \
             patch("timed_pickup.timed_drive", side_effect=lambda _r, _y, h, _d, cnt, _p, g: (g(), (1000 if cnt > 0 else -500, 1000 if cnt > 0 else -500))[1]), \
             patch("timed_pickup.turn_to", return_value=180.0):
            timed_pickup.pickup_with_heading(robot, nano, config, 100, yaw, guard, None, None, False)
        return robot.events

    def test_releases_gripper_pwm_after_lift_and_reopens_on_unload(self):
        events = self._run_timed(passive_jaw_after_release=182)
        lift_idx = events.index(("lift", 1850))
        open_idx = len(events) - 1 - events[::-1].index(("gripper", 550))
        carry_release_idx = events.index(("gripper", 0), lift_idx)
        self.assertGreater(carry_release_idx, lift_idx)
        self.assertGreater(open_idx, carry_release_idx)
        self.assertEqual(["lift", "pitch", "gripper"], [e[0] for e in events[open_idx-2:open_idx+1]])
        jaw_events = [e for e in events if e[0] == "gripper"]
        self.assertEqual([("gripper", 550), ("gripper", 0)], jaw_events[-2:])

    def test_stops_if_jaw_slips_open_on_pwm_release(self):
        with self.assertRaisesRegex(DemoError, "slipped"):
            self._run_timed(passive_jaw_after_release=115)

    def test_auto_homes_sagged_arm_and_closed_jaw_at_startup(self):
        events = self._run_timed(passive_jaw_after_release=182, initial_adc=(475, 353, 155))
        self.assertEqual(events[:3], [("pitch", 1700), ("lift", 1680), ("gripper", 550)])

    def test_respects_configured_close_limit(self):
        with self.assertRaisesRegex(DemoError, "closure range"):
            self._run_timed(passive_jaw_after_release=182, close_limit=720)


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.nano = FakeNano(self.robot)
        self.pickup = SimulatedPickup(self.robot, self.nano)

    def test_all_steps_when_the_arm_occludes_the_cube(self):
        self.pickup.run()
        states = [e.get("stage") for e in self.pickup.view.events]
        expected = iter(states)
        for stage in ("Searching", "Aligning", "Handoff", "Lowering_arm", "Opening_gripper",
                      "Final_approach", "Closing_gripper", "Tilting", "Lifting", "U_turn",
                      "Returning", "Complete"):
            self.assertIn(stage, expected)
        self.assertTrue(any(e.get("event") == "suspected_contact" for e in self.pickup.view.events))
        self.assertLess(math.hypot(self.pickup.pose.x, self.pickup.pose.y), AUTO["return_tolerance_m"])
        nudges = [e for e in self.robot.events if e[0] == "move" and e[-1] == CALIBRATION["nudge_pwm"]]
        self.assertEqual(1, len(nudges))

    def test_early_target_loss_stops_before_arm_lowering(self):
        self.pickup.lost_after = 3
        with self.assertRaisesRegex(DemoError, "lost or unreliable"):
            self.pickup.run()
        self.assertNotIn(("lift", CALIBRATION["lift_down_us"]), self.robot.events)
        self.assertFalse(any(e[0] == "move" and e[-1] == CALIBRATION["nudge_pwm"]
                             for e in self.robot.events))

    def test_excess_travel_stops_before_closing(self):
        self.robot.excess = True
        with self.assertRaisesRegex(DemoError, "braking limit"):
            self.pickup.run()
        self.assertNotEqual("Closing_gripper", self.pickup.view.stage)

    def test_fails_before_nudging_if_jaws_cannot_open(self):
        original = self.nano.jaw_sample

        def jammed(seconds, guard=None):
            if self.robot.blind:
                return 700
            return original(seconds, guard)

        self.nano.jaw_sample = jammed
        with self.assertRaisesRegex(DemoError, "calibrated open position"):
            self.pickup.run()
        self.assertEqual("open_position_mismatch", self.pickup.view.grip["event"])
        self.assertFalse(any(e[0] == "move" and e[-1] == CALIBRATION["nudge_pwm"]
                             for e in self.robot.events))

    def test_grasp_empty_and_feedback_loss_are_distinct(self):
        self.nano.blocked = False
        grasp = Grasp(self.robot, self.nano, CALIBRATION, notify=self.pickup.view.gripper)
        with self.assertRaisesRegex(DemoError, "empty close"):
            grasp.close()
        self.assertEqual("empty_grasp", self.pickup.view.grip["event"])
        self.nano.disconnected = True
        with self.assertRaises(FeedbackError):
            grasp.close()
        self.assertEqual("feedback_lost", self.pickup.view.grip["event"])

    def test_saturated_feedback_is_rejected_before_motion(self):
        with self.assertRaisesRegex(FeedbackError, "pitch, gripper"):
            check_feedback((0, 543, 1023))
        check_feedback((240, 543, 932))

    def test_undervoltage_prevents_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            alarm = Path(directory) / "in0_lcrit_alarm"
            alarm.write_text("1\n")
            self.pickup.voltage_alarm = alarm
            with self.assertRaisesRegex(DemoError, "undervoltage"):
                self.pickup.run()
            self.assertEqual([], self.robot.events)
            alarm.write_text("0\n")
            check_voltage(alarm)

    def test_encoder_pose(self):
        pose = Pose()
        pose.integrate(0.3, 0.3, 0.14)
        pose.integrate(-math.pi * 0.07, math.pi * 0.07, 0.14)
        pose.integrate(0.3, 0.3, 0.14)
        self.assertAlmostEqual(0.0, pose.x)
        self.assertAlmostEqual(0.0, pose.y)



class StraightDemoTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.nano = FakeNano(self.robot)
        self.config = dict(CALIBRATION, approach_cm=20, retreat_cm=4)

    @patch("builtins.input", return_value="")
    @patch("robot.time.sleep")
    def test_pickup_return_and_release_order(self, _sleep, _start):
        move = self.robot.move

        def encoder_feedback(left, right, pwm, guard, *, progress=None):
            counts = move(left, right, pwm, guard, progress=progress)
            return (left + 5, right + 8) if left > 0 else counts

        with patch.object(self.robot, "move", side_effect=encoder_feedback):
            run_straight_demo(self.robot, self.nano, self.config, voltage_alarm=None)
        tilt = self.robot.events.index(("pitch", self.config["pitch_up_us"]))
        lift = self.robot.events.index(("lift", self.config["lift_up_us"]))
        self.assertEqual(lift, tilt + 2)
        self.assertEqual("gripper", self.robot.events[tilt + 1][0])
        open_pulse = self.config["gripper_open_us"]
        initial_pressure = abs(self.robot.events[tilt - 1][1] - open_pulse)
        hold_pressure = abs(self.robot.events[tilt + 1][1] - open_pulse)
        self.assertLessEqual(hold_pressure, initial_pressure)
        stages = [e for e in self.robot.events if e[0] != "gripper" or e[1] == open_pulse]
        forward = encoder_counts(20)
        retreat = encoder_counts(4)
        self.assertEqual(stages, [
            ("pitch", self.config["pitch_pickup_us"]),
            ("lift", self.config["lift_down_us"]),
            ("gripper", open_pulse),
            ("move", forward, forward, 180),
            ("pitch", self.config["pitch_up_us"]),
            ("lift", self.config["lift_up_us"]),
            ("move", -forward - 5, -forward - 8, 180),
            ("lift", self.config["lift_down_us"]),
            ("pitch", self.config["pitch_pickup_us"]),
            ("gripper", open_pulse),
            ("move", -retreat, -retreat, 180),
        ])

    @patch("builtins.input", return_value="")
    @patch("robot.time.sleep")
    def test_confirms_contact_at_same_pulse_then_relaxes_using_tilted_position(self, _sleep, _start):
        self.config["hold_extra_us"] = 10
        readings = []
        read_jaw = self.nano.jaw_sample

        def sample(seconds, guard):
            pitch = self.robot.events[-1][0] == "pitch"
            adc = read_jaw(seconds, guard)
            if pitch:
                adc += 8  # In this fixture a larger ADC means the jaws opened.
            readings.append((len(self.robot.events), self.robot.jaw, adc, seconds))
            return adc

        with patch.object(self.nano, "jaw_sample", side_effect=sample):
            run_straight_demo(self.robot, self.nano, self.config, voltage_alarm=None)

        tilt = self.robot.events.index(("pitch", self.config["pitch_up_us"]))
        closing_samples = [sample for sample in readings if sample[0] == tilt]
        self.assertEqual(2, len(closing_samples))
        self.assertEqual(closing_samples[0], closing_samples[1])
        self.assertEqual(0.05, closing_samples[0][3])
        self.assertGreater(abs(self.robot.events[tilt - 1][1] - self.robot.events[tilt - 2][1]), 25)

        (_, _, tilted_adc, _) = next(sample for sample in readings if sample[0] == tilt + 1)
        self.assertEqual(628, tilted_adc)
        self.assertEqual(("gripper", 1461), self.robot.events[tilt + 1])

    @patch("builtins.input", return_value="")
    @patch("robot.time.sleep")
    def test_empty_grasp_aborts_before_pitch_or_return(self, _sleep, _start):
        self.nano.blocked = False
        with self.assertRaisesRegex(DemoError, "empty close"):
            run_straight_demo(self.robot, self.nano, self.config, voltage_alarm=None)
        self.assertNotIn(("pitch", self.config["pitch_up_us"]), self.robot.events)
        self.assertEqual(1, sum(e[0] == "move" for e in self.robot.events))

    @patch("builtins.input", return_value="")
    @patch("robot.time.sleep")
    def test_closure_limit_reopens_when_contact_is_unconfirmed(self, _sleep, _start):
        self.nano.blocked = False
        self.config["gripper_close_limit_us"] = 1450
        with self.assertRaisesRegex(DemoError, "configured closure limit"):
            run_straight_demo(self.robot, self.nano, self.config, voltage_alarm=None)
        jaw_commands = [pulse for name, pulse, *args in self.robot.events if name == "gripper"]
        self.assertEqual(1450, min(jaw_commands))
        self.assertEqual(self.config["gripper_open_us"], jaw_commands[-1])
        self.assertNotIn(("pitch", self.config["pitch_up_us"]), self.robot.events)

    def test_undervoltage_stops_before_enter_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            alarm = Path(directory) / "in0_lcrit_alarm"
            alarm.write_text("1\n", encoding="utf-8")
            with patch("builtins.input") as start:
                with self.assertRaisesRegex(DemoError, "undervoltage"):
                    run_straight_demo(self.robot, self.nano, self.config, alarm)
            start.assert_not_called()
        self.assertEqual(self.robot.events, [])

    def test_straight_calibration_uses_measured_directions_and_path_settings(self):
        self.config.update(lift_down_us=1750, lift_up_us=1850,
                           pitch_pickup_us=1650, pitch_up_us=1450)
        for key in ("turn_track_mm", "turn_pwm", "nudge_pwm"):
            self.config.pop(key)
        with tempfile.TemporaryDirectory() as directory:
            calibration = Path(directory) / "calibration.json"
            calibration.write_text(json.dumps(self.config), encoding="utf-8")
            self.assertEqual(4, read_calibration(calibration, mode="straight")["retreat_cm"])
            self.config.pop("retreat_cm")
            calibration.write_text(json.dumps(self.config), encoding="utf-8")
            with self.assertRaisesRegex(DemoError, "retreat_cm"):
                read_calibration(calibration, mode="straight")


if __name__ == "__main__":
    unittest.main()
