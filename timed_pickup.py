#!/usr/bin/env python3
"""Run the timed DeskMate pickup from the pose in which the robot is staged."""
import argparse
import contextlib
import json
import math
import os
import signal
import shutil
import statistics
import struct
import subprocess
import time
from datetime import datetime
from pathlib import Path

from robot import (RELEASE_SIGNATURE, STEERING_SIGNATURES, DemoError, Nano, Robot,
                   button_presses, check_feedback, check_voltage, encoder_counts, i2c_retry,
                   pi_voltage_alarm)


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


class Yaw:
    address = 0x6B

    def __init__(self, bus, watch, *, on_retry=None):
        self.bus = bus
        # A button press can disturb the first window. Only retry motion,
        # never I2C, voltage or arm feedback failures.
        for attempt in range(3):
            readings = []
            for _ in range(240):
                watch()
                readings.append(self.rate())
                time.sleep(0.005)
            self.bias = statistics.mean(readings)
            if statistics.pstdev(readings) <= 1.2 and abs(self.bias) <= 15:
                break
            if on_retry is None or attempt == 2:
                raise DemoError("Keep the robot still while the gyroscope is zeroed")
            on_retry()
        self.angle = 0.0
        self.timestamp = time.monotonic()
        self.velocity = self.rate() - self.bias
        self.longest_interval = 0.0

    def rate(self):
        data = i2c_retry(lambda: self.bus.read_i2c_block_data(self.address, 0x26, 2),
                         "Read Romi gyroscope")
        return struct.unpack("<h", bytes(data))[0] * 0.035

    def update(self):
        velocity = self.rate() - self.bias
        now = time.monotonic()
        interval = now - self.timestamp
        if interval > 0.20 or abs(velocity) >= 960:
            raise DemoError("Gyroscope sample gap or saturation")
        self.angle += (self.velocity + velocity) / 2 * interval
        self.timestamp = now
        self.velocity = velocity
        self.longest_interval = max(self.longest_interval, interval)

    def reset_update_timing(self):
        self.update()
        self.longest_interval = 0.0

    def check_update_timing(self):
        if self.longest_interval > 0.075:
            raise DemoError("Gyroscope feedback fell below the steering update rate")

    def feedback_rate(self):
        return 1 / max(self.longest_interval, 0.001)


@contextlib.contextmanager
def calibrated_yaw(bus, watch, *, on_retry=None):
    address = Yaw.address
    if bus.read_byte_data(address, 0x0F) != 0x69:
        raise DemoError("Romi LSM6DS33 gyroscope did not identify itself")
    gyro_register, common_register = 0x11, 0x12
    gyro, common = (bus.read_byte_data(address, r) for r in (gyro_register, common_register))
    try:
        bus.write_byte_data(address, common_register, common | 0x44)
        bus.write_byte_data(address, gyro_register, 0x88)  # 1.66 kHz, +/-1000 degrees/sec.
        time.sleep(0.15)
        yield Yaw(bus, watch, on_retry=on_retry)
    finally:
        bus.write_byte_data(address, gyro_register, gyro)
        bus.write_byte_data(address, common_register, common)


def count_drive(robot, yaw, heading, target_counts, pwm, guard, *,
                fast_pwm=None, decel_counts=0, timeout_s=8.0,
                brake_s=0.20, on_tick=None, tail_s=0.0, tail_pwm=None, on_tail=None):
    """Drive a target encoder count along a fixed gyro heading with accel/decel profile."""
    if target_counts == 0 and tail_s <= 0:
        return (0, 0)
    direction = 1 if target_counts >= 0 else -1
    goal = abs(target_counts)
    tail_pad = round(max(0.0, tail_s) * 1800)
    peak_error = 0.0
    braking_at = None
    tail_started = None

    def steer(elapsed, counts):
        nonlocal goal, heading, peak_error, braking_at, tail_started
        yaw.check_update_timing()
        progress = (counts[0] + counts[1]) * direction / 2
        if on_tick is not None and braking_at is None and tail_started is None:
            updated = on_tick(elapsed, counts, goal, heading)
            if updated is not None:
                goal, heading = updated
        count_limit = max(goal + 250 + tail_pad, round((goal + tail_pad) * 1.4))
        if max(map(abs, counts)) > count_limit:
            raise DemoError(f"Straight travel limit reached: {counts}")
        error = (heading - yaw.angle + 180) % 360 - 180
        peak_error = max(peak_error, abs(error))
        if abs(error) > 20:
            raise DemoError(f"Straight drive lost its heading by {error:.1f} degrees")
        if braking_at is not None:
            if elapsed >= braking_at + brake_s:
                return None
            return 0, 0
        if tail_started is not None:
            if elapsed >= tail_started + tail_s:
                braking_at = elapsed
                return 0, 0
            drive_pwm = pwm if tail_pwm is None else tail_pwm
            correction = clamp(round(3.0 * error), -60, 60)
            return direction * drive_pwm - correction, direction * drive_pwm + correction
        if progress >= goal:
            if tail_s > 0 and (on_tail is None or on_tail() is not False):
                tail_started = elapsed
                drive_pwm = pwm if tail_pwm is None else tail_pwm
                correction = clamp(round(3.0 * error), -60, 60)
                return direction * drive_pwm - correction, direction * drive_pwm + correction
            braking_at = elapsed
            return 0, 0
        if elapsed >= timeout_s + max(0.0, tail_s):
            raise DemoError(f"Straight drive timed out after {elapsed:.1f} s ({counts})")
        drive_pwm = pwm
        if fast_pwm is not None and fast_pwm > pwm and goal > decel_counts:
            remaining = max(0.0, goal - progress)
            accel_frac = min(1.0, elapsed / 0.30)
            decel_frac = min(1.0, remaining / decel_counts) if decel_counts > 0 else 1.0
            drive_pwm = round(pwm + (fast_pwm - pwm) * min(accel_frac, decel_frac))
        correction = clamp(round(3.0 * error), -60, 60)
        return direction * drive_pwm - correction, direction * drive_pwm + correction

    yaw.reset_update_timing()
    counts = robot.steer(steer, guard)
    if goal >= 20 and min(count * direction for count in counts) < 5:
        raise DemoError(f"Expected both wheels to move: {counts}")
    error = (heading - yaw.angle + 180) % 360 - 180
    print(f"HEADING target {heading:.1f}, final {yaw.angle:.1f}, peak error {peak_error:.1f} degrees, "
          f"slowest feedback interval {1000 / yaw.feedback_rate():.1f} ms", flush=True)
    if abs(error) > 5:
        raise DemoError(f"Straight drive ended {error:.1f} degrees off heading")
    return counts


def pose_sample(watch, seconds=0.26):
    samples = []
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        samples.append(watch())
        time.sleep(0.025)
    return tuple(round(statistics.median(values)) for values in zip(*samples))


def restore_axis_adc(robot, axis, index, target, pulse, minimum, maximum, watch):
    pulse = clamp(pulse, minimum, maximum)
    before = watch()[index]
    # A tolerance wider than the lift stroke must not accept a stalled arm.
    # For a raised arm require at least half the measured travel back down.
    max_lift = target + max(8, (before - target) // 2)

    def settled(value, tolerance):
        return (abs(target - value) <= tolerance
                and (axis != "lift" or value <= max_lift))

    for attempt in range(4):
        robot.axis(axis, pulse, watch)
        actual = pose_sample(watch, 0.40)[index]
        if settled(actual, 8):
            return pulse, actual
        next_pulse = clamp(pulse + round((target - actual) * 3), minimum, maximum)
        if next_pulse == pulse or attempt == 3:
            # Do not push past calibrated endpoints for a small loaded offset.
            if settled(actual, 20):
                actual = pose_sample(watch, 0.20)[index]
                if settled(actual, 20):
                    return pulse, actual
            break
        pulse = next_pulse
    raise DemoError(f"Could not restore original {axis}: target {target}, measured {actual} ADC")


def close_gently(robot, nano, open_us, open_adc, close_limit, initial_adc, guard,
                 minimum_gap_adc=35, require_plateau=True):
    minimum_contact_adc = max(initial_adc, open_adc) + minimum_gap_adc
    previous = initial_adc
    pulse = open_us
    while pulse < close_limit:
        step = 68 if previous < minimum_contact_adc - 20 else 42
        pulse = min(pulse + step, close_limit)
        robot.axis("gripper", pulse, guard)
        # The Nano reports every ~40 ms. Sample the moving jaw once per
        # step, reserving the slower three-reading median for suspected contact.
        time.sleep(0.025 if previous < minimum_contact_adc - 15 else 0.055)
        actual = guard()[2]
        print(f"JAW {pulse} us: {previous} -> {actual} ADC", flush=True)
        if actual >= minimum_contact_adc and abs(actual - previous) <= 3:
            confirmed = nano.jaw_sample(0.030, guard)
            if abs(confirmed - previous) <= 3 and confirmed >= previous - 2:
                return pulse, confirmed
            actual = confirmed
        previous = actual
    if not require_plateau and close_limit > open_us:
        settled = round(nano.jaw_sample(0.030, guard))
        print(f"JAW closure limit {close_limit} us reached at {settled} ADC; continuing", flush=True)
        return close_limit, settled
    robot.axis("gripper", open_us, guard)
    raise DemoError("No repeatable contact plateau within the previously tested closure range")


def ease_grip(robot, nano, open_us, open_adc, pulse, contact, observed, guard, notify=print,
              backoff=(38, 50, 62)):
    lower = max(open_adc + 30, min(contact, observed) - 35)
    upper = max(contact, observed) + 40
    for step in backoff:
        hold_us = max(open_us, pulse - step)
        robot.axis("gripper", hold_us, guard)
        relaxed = nano.jaw_sample(0.10, guard)
        if not lower <= relaxed <= upper:
            raise DemoError(f"Jaw did not settle after easing: {observed} to {relaxed} ADC")
        notify("hold eased", f"{pulse} to {hold_us} us, jaw ADC {observed} to {relaxed}")
        if relaxed <= observed - 2 or hold_us == open_us:
            break
    else:
        print("JAW feedback showed no measurable reopening; keeping the last eased pulse",
              flush=True)
    return relaxed


def timed_drive(robot, yaw, heading, duration, count_limit, pwm, guard):
    direction = 1 if count_limit > 0 else -1
    peak_error = 0.0

    def steer(elapsed, counts):
        nonlocal peak_error
        yaw.check_update_timing()
        if max(map(abs, counts)) > abs(count_limit):
            raise DemoError(f"Straight travel limit reached: {counts}")
        error = (heading - yaw.angle + 180) % 360 - 180
        peak_error = max(peak_error, abs(error))
        if abs(error) > 20:
            raise DemoError(f"Straight drive lost its heading by {error:.1f} degrees")
        if elapsed >= duration + 0.25:
            return None
        if elapsed >= duration:
            return 0, 0
        correction = clamp(round(3.0 * error), -60, 60)
        return direction * pwm - correction, direction * pwm + correction

    yaw.reset_update_timing()
    counts = robot.steer(steer, guard)
    if min(count * direction for count in counts) < 10:
        raise DemoError(f"Expected both wheels to move: {counts}")
    error = (heading - yaw.angle + 180) % 360 - 180
    print(f"HEADING target {heading:.1f}, final {yaw.angle:.1f}, peak error {peak_error:.1f} degrees, "
          f"slowest feedback interval {1000 / yaw.feedback_rate():.1f} ms", flush=True)
    if abs(error) > 5:
        raise DemoError(f"Straight drive ended {error:.1f} degrees off heading")
    return counts


def turn_to(robot, yaw, target, wheel_limit, guard, *, tol_deg=2.0, min_pwm=45):
    stable_since = None

    def steer(elapsed, counts):
        nonlocal stable_since
        yaw.check_update_timing()
        if elapsed >= 8 or max(map(abs, counts)) > wheel_limit:
            raise DemoError(f"U-turn did not settle: {yaw.angle:.1f} degrees, wheel counts {counts}")
        error = target - yaw.angle
        if abs(error) <= tol_deg:
            if abs(yaw.velocity) > 8:
                stable_since = None
            elif stable_since is None:
                stable_since = elapsed
            elif elapsed - stable_since >= 0.15:
                return None
            return 0, 0
        stable_since = None
        power = clamp(round(1.5 * abs(error)), min_pwm, 100)
        direction = 1 if error > 0 else -1
        return -power * direction, power * direction

    yaw.reset_update_timing()
    try:
        robot.steer(steer, guard)
    except (DemoError, OSError):
        # The final measured angle helps recover from a non-drive fault during a turn.
        with contextlib.suppress(DemoError, OSError):
            robot.stop()
            end = time.monotonic() + 0.20
            while time.monotonic() < end:
                yaw.update()
                time.sleep(0.02)
        print(f"TURN interrupted at {yaw.angle:.1f} degrees on the outbound reference",
              flush=True)
        raise
    print(f"TURN final {yaw.angle:.1f} degrees, "
          f"slowest feedback interval {1000 / yaw.feedback_rate():.1f} ms", flush=True)
    return yaw.angle


def run_pickup(robot, nano, config, alarm, pwm, initial_pose=None, resume_lift=None,
               carry_ready=False):
    if robot.signature not in STEERING_SIGNATURES:
        raise DemoError("The timed pickup requires Romi firmware D6 or later")

    def feedback_guard():
        check_voltage(alarm)
        sample = nano.latest()
        check_feedback(sample)
        return sample

    check_voltage(alarm)
    check_feedback(nano.refresh(5))
    with calibrated_yaw(robot.bus, feedback_guard) as yaw:
        def guard():
            sample = feedback_guard()
            yaw.update()
            return sample

        if resume_lift is not None:
            yaw.angle = resume_lift[2]
        pickup_with_heading(robot, nano, config, pwm, yaw, guard, initial_pose, resume_lift,
                            carry_ready)


def pickup_with_heading(robot, nano, config, pwm, yaw, guard, initial_pose, resume_lift,
                        carry_ready):
    open_us = config["gripper_open_us"]
    close_limit = config.get("gripper_close_limit_us") or 1008
    hold_range = None
    drift_started = None

    def hold_guard():
        nonlocal drift_started
        sample = guard()
        if hold_range[0] <= sample[2] <= hold_range[1]:
            drift_started = None
        elif drift_started is None:
            drift_started = time.monotonic()
        elif time.monotonic() - drift_started > 0.25:
            raise DemoError(f"Jaw position {sample[2]} ADC left the holding range {hold_range}")
        return sample

    def pose(watch, seconds=0.26):
        return pose_sample(watch, seconds)

    def stage(label, detail):
        print(f"STAGE {label}: {detail}", flush=True)

    def restore_axis(axis, index, target, pulse, minimum, maximum, watch):
        return restore_axis_adc(robot, axis, index, target, pulse, minimum, maximum, watch)

    def close_jaw(initial_adc):
        return close_gently(robot, nano, open_us, config["gripper_open_adc"], close_limit,
                            initial_adc, guard, config.get("contact_gap_adc") or 35)

    def relax_grip(pulse, contact, observed):
        return ease_grip(robot, nano, open_us, open_adc, pulse, contact, observed, guard, stage)

    current_pose = pose(guard)
    initial = current_pose if initial_pose is None else tuple(initial_pose)
    # With no PWM yet, a manually opened jaw can rest beyond the calibrated PWM position.
    open_adc = config["gripper_open_adc"]
    lift_reset = False
    pitch_reset = False
    if initial_pose is None:
        if not 405 <= initial[0] <= 460:
            robot.axis("pitch", config["pitch_pickup_us"], guard)
            pitch_reset = True
        if not 400 <= initial[1] <= 455:
            robot.axis("lift", config["lift_down_us"], guard)
            lift_reset = True
        if pitch_reset or lift_reset:
            pose(guard, 0.45)
            settled = pose(guard, 0.25)
            stage("startup pose reset", f"{initial} to {settled} ADC")
            initial = settled
        if initial[2] < open_adc - 8:
            stage("initial jaw open", f"already wider than the calibrated {open_us} us pose: {initial[2]} ADC")
        else:
            robot.axis("gripper", open_us, guard)
            opened = nano.jaw_sample(0.25, guard)
            if abs(opened - open_adc) > 15:
                raise DemoError(f"Could not verify the calibrated open jaw: {opened} ADC")
            stage("initial jaw open", f"{open_us} us, passive {initial[2]} to {opened} ADC")
            initial = initial[:2] + (opened,)
    else:
        if not open_adc - 35 <= initial[2] <= open_adc + 15:
            raise DemoError(f"Stage with the jaw open first: {initial}")
        if not (405 <= initial[0] <= 460 and 400 <= initial[1] <= 455):
            raise DemoError(f"Starting pose outside the calibrated pickup region: {initial}")
    diameter = config["wheel_diameter_mm"]
    forward_limit = encoder_counts(75, diameter)
    reverse_limit = encoder_counts(30, diameter)
    stage("initial", f"pitch/lift/jaw ADC = {initial}")

    def preserve_start():
        current = guard()
        if any(abs(before - after) > 25 for before, after in zip(initial, current)):
            raise DemoError(f"Starting pose drifted before pickup: {initial} to {current}")
        return current

    if carry_ready:
        pitch, lift, jaw = current_pose
        if pitch < initial[0] + 12 or lift < initial[1] + 15 or jaw < open_adc + 35:
            raise DemoError(f"Expected a raised, already-supported object: {current_pose}")
        hold_range = (max(open_adc + 30, jaw - 25), jaw + 25)
        pose(hold_guard, 0.25)
        stage("carry ready", f"jaw command retained; pitch/lift/jaw ADC {current_pose}")
    else:
        if resume_lift is None:
            if initial_pose is None:
                counts = timed_drive(robot, yaw, 0, 3, forward_limit, pwm, preserve_start)
                pose(preserve_start, 0.20)
                stage("approach", f"3 s forward, wheel counts {counts}, STOP acknowledged")
            else:
                pose(preserve_start, 0.20)
                stage("resume at grasp", f"approach already complete, current ADC = {current_pose}")
            pulse, contact = close_jaw(pose(guard)[2])
            stage("contact", f"repeatable jaw plateau at {pulse} us and {contact} ADC")
            relaxed_jaw = relax_grip(pulse, contact, contact)

            robot.axis("pitch", config["pitch_up_us"], guard)
            wrist, _, tilted_jaw = pose(guard, 0.35)
            if wrist < initial[0] + 12 or abs(tilted_jaw - relaxed_jaw) > 20:
                raise DemoError(f"Wrist or jaw did not settle after tilt: {wrist}, {tilted_jaw}")
            stage("wrist up", f"{config['pitch_up_us']} us, pitch ADC {wrist}")

            hold_range = (max(open_adc + 30, min(contact, tilted_jaw, relaxed_jaw) - 15),
                          max(contact, tilted_jaw, relaxed_jaw) + 15)
            robot.axis("lift", config["lift_up_us"], hold_guard)
        else:
            pulse, contact, _ = resume_lift
            if robot.seq != 255 or current_pose[0] < initial[0] + 12:
                raise DemoError(f"Expected the stopped raised carry pose: {current_pose}")
            if not 584 <= pulse <= close_limit or abs(current_pose[2] - contact) > 15:
                raise DemoError(f"Carry grip no longer matches the contact reading: {current_pose}")
            stage("resume lift", f"existing carry pose {current_pose}, heading reference {yaw.angle:.1f}")
            relaxed_jaw = relax_grip(pulse, contact, current_pose[2])
            hold_range = (max(open_adc + 30, min(contact, relaxed_jaw, current_pose[2]) - 15),
                          max(contact, relaxed_jaw, current_pose[2]) + 15)

        lift_deadline = time.monotonic() + 1.4
        while True:
            carried = pose(hold_guard, 0.10)
            if carried[1] >= initial[1] + 15:
                break
            if time.monotonic() >= lift_deadline:
                raise DemoError(f"Lift did not rise to the carry position: {carried}")
        stage("lift up", f"{config['lift_up_us']} us, pitch/lift/jaw ADC {carried}")
        if robot.signature == RELEASE_SIGNATURE:
            robot.axis("gripper", 0, guard)
            passive_jaw = round(nano.jaw_sample(0.25, guard))
            if passive_jaw < open_adc + 30 or abs(passive_jaw - carried[2]) > 35:
                raise DemoError(f"Jaw slipped after PWM release: {carried[2]} to {passive_jaw} ADC")
            hold_range = (max(open_adc + 30, passive_jaw - 25), passive_jaw + 25)
            pose(hold_guard, 0.15)
            stage("hold released", f"gripper PWM disabled, jaw ADC {passive_jaw}")

    angle = turn_to(robot, yaw, 180, encoder_counts(44, diameter), hold_guard)
    stage("U-turn", f"180 degree target, gyroscope measured {angle:.1f} degrees")
    counts = timed_drive(robot, yaw, 180, 3, forward_limit, pwm, hold_guard)
    pose(hold_guard, 0.20)
    stage("return", f"3 s forward, wheel counts {counts}, STOP acknowledged")

    start_lift = config["lift_down_us"]
    lift_guess = start_lift if lift_reset else start_lift + 3 * (initial[1] - 423)
    pulse, actual = restore_axis("lift", 1, initial[1], lift_guess,
                                 start_lift - 90, start_lift + 110, hold_guard)
    stage("lift restored", f"{pulse} us, lift ADC {actual}, initial {initial[1]}")
    start_pitch = config["pitch_pickup_us"]
    pitch_guess = start_pitch if pitch_reset else start_pitch + 3 * (initial[0] - 427)
    pulse, actual = restore_axis("pitch", 0, initial[0], pitch_guess,
                                 start_pitch - 90, start_pitch + 110, hold_guard)
    stage("wrist restored", f"{pulse} us, pitch ADC {actual}, initial {initial[0]}")
    robot.axis("gripper", open_us, guard)
    opened = nano.jaw_sample(0.30, guard)
    if abs(opened - config["gripper_open_adc"]) > 15:
        raise DemoError(f"Jaw did not reach the calibrated fully open position: {opened}")
    if robot.signature == RELEASE_SIGNATURE:
        robot.axis("gripper", 0, guard)
    stage("jaw open", f"{open_us} us, jaw ADC {opened}")
    counts = timed_drive(robot, yaw, 180, 1, -reverse_limit, pwm, guard)
    stage("complete", f"1 s reverse, wheel counts {counts}, STOP acknowledged")


def check_start_power():
    check_voltage(pi_voltage_alarm())
    command = shutil.which("vcgencmd")
    if command is None:
        return
    try:
        result = subprocess.run([command, "get_throttled"], capture_output=True, text=True,
                                timeout=1, check=True)
        flags = int(result.stdout.strip().removeprefix("throttled="), 16)
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    if flags & 1:
        raise DemoError("Pi supply voltage is currently too low to start the pickup")


def execute_pickup(args, config, initial_pose=None, resume_lift=None):
    from serial import Serial
    from smbus2 import SMBus, i2c_msg

    check_start_power()
    with SMBus(1) as bus, Serial(args.nano, 115200, timeout=0, exclusive=True) as stream:
        robot = Robot(bus, i2c_msg, require_auto=True)
        try:
            run_pickup(robot, Nano(stream), config, pi_voltage_alarm(), args.pwm,
                       initial_pose, resume_lift, args.carry_ready is not None)
        except (Exception, KeyboardInterrupt):
            with contextlib.suppress(DemoError, OSError):
                robot.stop()
                if robot.signature == RELEASE_SIGNATURE:
                    robot.axis("gripper", 0)
            raise


def record_button(event, detail, boot_id):
    message = f"{event}: {detail}"
    print(message, flush=True)
    path = Path(__file__).resolve().with_name("button_attempts.log")
    try:
        wlan = Path("/sys/class/net/wlan0/operstate")
        wifi = wlan.read_text().strip() if wlan.is_file() else "unavailable"
        ntp = "yes" if Path("/run/systemd/timesync/synchronized").exists() else "no"
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with path.open("a", encoding="utf-8") as stream:
            # Offline wall time can jump when the Pi reconnects to NTP.
            stream.write(f"{timestamp} boot={boot_id} uptime_s={time.monotonic():.3f} "
                         f"ntp_seen={ntp} wlan0={wifi} {message}\n")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        print(f"Could not save Button A checkpoint: {error}", flush=True)


def wait_for_button(args, config, lock, *, run_once=None, on_state=None,
                    label="timed pickup", idle_poll=None):
    import fcntl

    from smbus2 import SMBus, i2c_msg

    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    previous = None
    last_wait_error = None
    run_fn = run_once if run_once is not None else (lambda: execute_pickup(args, config))
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            previous = None
            time.sleep(0.1)
            continue
        try:
            if idle_poll is not None:
                idle_poll()
            try:
                if not Path(args.nano).exists():
                    raise DemoError(f"Waiting for Nano serial device {args.nano}")
                with SMBus(1) as bus:
                    current = button_presses(bus, i2c_msg)
            except (DemoError, OSError) as error:
                previous = None
                if str(error) != last_wait_error:
                    last_wait_error = str(error)
                    print(last_wait_error, flush=True)
                    if on_state is not None:
                        on_state("Waiting", last_wait_error)
            else:
                last_wait_error = None
                if previous is None:
                    detail = f"press Romi Button A once (counter {current})"
                    record_button("READY", detail, boot_id)
                    if on_state is not None:
                        on_state("Ready", detail)
                    previous = current
                elif current == 0 and previous != 0:
                    detail = "Romi reset detected (counter 0)"
                    record_button("READY", detail, boot_id)
                    if on_state is not None:
                        on_state("Ready", detail)
                    previous = 0
                else:
                    presses = (current - previous) % 256
                    if current != 0 and 1 <= presses <= 4:
                        previous = current
                        detail = f"Romi Button A (counter {current})"
                        record_button("START", detail, boot_id)
                        if on_state is not None:
                            on_state("Start", detail)
                        try:
                            run_fn()
                        except (DemoError, OSError, RuntimeError, ValueError) as error:
                            record_button("STOP", str(error), boot_id)
                            if on_state is not None:
                                on_state("Stopped", str(error))
                        else:
                            done_detail = f"{label} stopped"
                            record_button("DONE", done_detail, boot_id)
                            if on_state is not None:
                                on_state("Complete", done_detail)
                        previous = None
                        time.sleep(0.35)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("calibration.json"))
    parser.add_argument("--nano", default="/dev/ttyUSB0")
    parser.add_argument("--pwm", type=int, default=100,
                        help="Cruise PWM for forward and reverse travel (default: 100)")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume-at-grasp", nargs=3, type=int, metavar=("PITCH", "LIFT", "JAW"),
                        help="Use the recorded starting ADC readings after a completed approach")
    resume.add_argument("--resume-at-lift", nargs=6, type=float,
                        metavar=("PITCH", "LIFT", "JAW", "PULSE", "CONTACT", "HEADING"),
                        help="Continue from a stationary, raised grip with a recorded starting pose")
    resume.add_argument("--carry-ready", nargs=3, type=int, metavar=("PITCH", "LIFT", "JAW"),
                        help="Turn with the already-supported object and keep the jaw command until release")
    resume.add_argument("--wait-button", action="store_true",
                        help="Wait for Romi Button A and run once per new press")
    args = parser.parse_args()
    initial_pose = args.carry_ready if args.carry_ready is not None else args.resume_at_grasp
    resume_lift = None
    if args.resume_at_lift is not None:
        readings = args.resume_at_lift[:-1]
        heading = args.resume_at_lift[-1]
        if any(not 0 <= value <= 1023 or value != int(value) for value in readings):
            parser.error("Starting ADC, pulse and contact must be integer readings in 0–1023")
        if not -20 <= heading <= 20:
            parser.error("Provide the logged outbound heading in degrees before the U-turn")
        initial_pose = tuple(map(int, readings[:3]))
        resume_lift = (int(readings[3]), int(readings[4]), heading)
    if not 80 <= args.pwm <= 180:
        parser.error("Cruise PWM must be 80–180")

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGHUP, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))

    import fcntl

    lock_path = Path(__file__).resolve().with_name(".timed_pickup.lock")
    try:
        with lock_path.open("a") as lock:
            if args.wait_button:
                wait_for_button(args, config, lock)
            else:
                deadline = time.monotonic() + 0.25
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise DemoError("A timed pickup is already running") from None
                        time.sleep(0.02)
                execute_pickup(args, config, initial_pose, resume_lift)
    except KeyboardInterrupt:
        return 130
    except (DemoError, OSError, ValueError, ImportError) as error:
        parser.exit(1, f"STOP: {error}\n")
    return 0


if __name__ == "__main__":
    main()
