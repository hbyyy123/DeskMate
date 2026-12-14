#!/usr/bin/env python3
"""Pi-side control and staged calibration for DeskMate."""
import argparse
import contextlib
import errno
import json
import math
import statistics
import struct
import time
from pathlib import Path

ADDRESS = 0x14
AUTO_SIGNATURE = 0xD5
VELOCITY_SIGNATURE = 0xD6
BUTTON_SIGNATURE = 0xD7
RELEASE_SIGNATURE = 0xD8
BUTTON_SIGNATURES = (BUTTON_SIGNATURE, RELEASE_SIGNATURE)
STEERING_SIGNATURES = (VELOCITY_SIGNATURE, BUTTON_SIGNATURE, RELEASE_SIGNATURE)
WHEEL_UPDATE_PERIOD = 0.020
LEGACY_SIGNATURE = 0xD4
STATUS = struct.Struct("<BBBBhh")
COMMAND = struct.Struct("<BBhhh")
AXES = {"pitch": 0, "lift": 1, "gripper": 2}
LIMITS = ((1200, 2350), (1000, 1900), (550, 2350))
ERRORS = {
    1: "invalid command",
    2: "drive timed out",
    3: "wheel encoder stopped advancing: check PWM, wheel direction and encoders",
    4: "received a new command during a movement",
    5: "lost I2C polling during movement",
    6: "wheel counts did not settle after stopping",
    7: "continuous wheel commands expired",
}


class DemoError(RuntimeError):
    pass


class FeedbackError(DemoError):
    pass


def i2c_retry(transaction, device):
    for attempt in range(3):
        try:
            return transaction()
        except OSError as error:
            transient = error.errno in (errno.EIO, getattr(errno, "EREMOTEIO", 121), errno.EAGAIN, errno.ETIMEDOUT)
            if not transient or attempt == 2:
                raise DemoError(f"{device}: {error}") from error
            time.sleep(0.002)


def button_presses(bus, message):
    request = message.read(ADDRESS, STATUS.size + 1)
    i2c_retry(lambda: bus.i2c_rdwr(request), "Read Romi Button A counter")
    data = bytes(request)
    if data[0] not in BUTTON_SIGNATURES:
        raise DemoError("Button A mode requires Romi firmware D7 or later")
    return data[-1]


def pi_voltage_alarm():
    for monitor in Path("/sys/class/hwmon").glob("hwmon*"):
        with contextlib.suppress(OSError):
            if (monitor / "name").read_text().strip() == "rpi_volt":
                alarm = monitor / "in0_lcrit_alarm"
                if alarm.is_file():
                    return alarm
    return None


def check_voltage(alarm):
    if alarm is not None and alarm.read_text().strip() != "0":
        raise DemoError("Pi undervoltage detected. Check the Romi and Pi power supply.")


def check_feedback(samples):
    at_rail = [axis for axis, value in zip(AXES, samples) if value in (0, 1023)]
    if at_rail:
        raise FeedbackError("Nano feedback at ADC rail: " + ", ".join(at_rail))


class Robot:
    def __init__(self, bus, message, require_auto=False):
        self.bus = bus
        self.message = message
        self.require_auto = require_auto
        self.signature = None
        self.seq, state, *_ = self.status()
        if require_auto and state == 1:
            raise DemoError("Romi is already executing a command")

    def status(self):
        message = self.message.read(ADDRESS, STATUS.size)
        i2c_retry(lambda: self.bus.i2c_rdwr(message), "Read Romi status")
        magic, seq, state, error, left, right = STATUS.unpack(bytes(message))
        if magic not in (AUTO_SIGNATURE, LEGACY_SIGNATURE, *STEERING_SIGNATURES):
            raise DemoError("This board is not sending the DeskMate firmware signature")
        self.signature = magic
        if self.require_auto and magic == LEGACY_SIGNATURE:
            raise DemoError("Automatic mode requires Romi firmware D5 or later")
        return seq, state, error, left, right

    def send(self, operation, first=0, second=0, third=0):
        # STOP uses its own sequence so an independent stop cannot look like
        # the acknowledgement for an in-flight movement.
        self.seq = 255 if operation == 0 else self.seq % 254 + 1
        self._write_command(self.seq, operation, first, second, third)
        return self.seq

    def _write_command(self, seq, operation, first, second, third):
        data = COMMAND.pack(seq, operation, first, second, third)
        message = self.message.write(ADDRESS, data)
        i2c_retry(lambda: self.bus.i2c_rdwr(message), "Send Romi command")

    def motion(self, operation, first, second, third=0, guard=None, progress=None, *,
               poll_interval=0.04):
        previous = self.seq
        if guard is not None:
            guard()
        if self.require_auto:
            ack, state, *_ = self.status()
            if ack != previous or state == 1:
                raise DemoError("Automatic motion interrupted by another Romi command")
        seq = self.send(operation, first, second, third)
        started = time.monotonic()
        deadline = started + 14
        acknowledged = False
        retries = 0
        retry_at = (0.04, 0.10, 0.20)
        while time.monotonic() < deadline:
            ack, state, error, left, right = self.status()
            retry = False
            if ack == seq:
                if retries and not acknowledged:
                    print(f"Servo ACK seq={seq} axis={first} pulse={second} after {retries} retries", flush=True)
                acknowledged = True
                if state == 3:
                    raise DemoError(f"Romi stopped: {ERRORS.get(error, error)} ({left}, {right})")
                if progress is not None and state in (1, 2):
                    progress(left, right)
            elif acknowledged or ack != previous:
                raise DemoError("Motion interrupted by another Romi command")
            else:
                elapsed = time.monotonic() - started
                if elapsed >= 0.40 or error or state == 3:
                    raise DemoError(f"Romi did not acknowledge the motion command: op={operation} "
                                    f"args=({first},{second},{third}) seq={seq} previous={previous} "
                                    f"status=({ack},{state},{error}) retries={retries}")
                # D8 ignores duplicate sequence IDs. Only retry an absolute
                # servo target while the previous completed command is visible.
                retry = (operation == 2 and self.signature == RELEASE_SIGNATURE
                         and previous != 0 and state == 2 and retries < len(retry_at)
                         and elapsed >= retry_at[retries])
            if guard is not None:
                guard()
            if retry and time.monotonic() - started < 0.40:
                self._write_command(seq, operation, first, second, third)
                retries += 1
            if ack == seq and state == 2:
                return left, right
            time.sleep(poll_interval)
        raise DemoError("No completion message from Romi")

    def stop(self, *, guard=None):
        """Confirm STOP, retrying only this idempotent command on a stale reply."""
        previous = self.seq
        seq = self.send(0)
        start = time.monotonic()
        retries = 0
        retry_at = (0.02, 0.05, 0.09)
        last = None
        while time.monotonic() - start < 0.35:
            last = self.status()
            ack, state, error, *_ = last
            if (ack, state, error) == (seq, 2, 0):
                if retries:
                    print(f"STOP confirmed after {retries} retries in "
                          f"{time.monotonic() - start:.3f} s (previous seq {previous})", flush=True)
                return
            # During automatic steering a reset, a different command, or a
            # firmware fault invalidates the route. Never erase it by retrying.
            if guard is not None and (ack not in (previous, seq) or state != 1 or error):
                raise DemoError(f"Steering interrupted during STOP (previous seq {previous}, status {last})")
            if retries < len(retry_at) and time.monotonic() - start >= retry_at[retries]:
                self.send(0)
                retries += 1
            if guard is not None:
                guard()  # Keep gyro, arm and power monitoring alive while awaiting the ACK.
            time.sleep(0.01)
        raise DemoError(f"Could not confirm that Romi acknowledged STOP "
                        f"(previous seq {previous}, {retries} retries, last status {last})")

    def axis(self, name, pulse, guard=None):
        index = AXES[name]
        if pulse == 0:
            if self.signature != RELEASE_SIGNATURE:
                raise DemoError("Disabling servo PWM requires Romi firmware D8 or later")
        else:
            lower, upper = LIMITS[index]
            if not lower <= pulse <= upper:
                raise DemoError(f"{name} pulse {pulse} outside {lower}–{upper} us")
        self.motion(2, index, pulse, guard=guard)

    def move(self, left_count, right_count, pwm, guard=None, *, progress=None,
             poll_interval=0.04):
        if max(abs(left_count), abs(right_count)) > 8000:
            raise DemoError("This test supports up to 8000 counts per wheel per move")
        if not 80 <= pwm <= 280:
            raise DemoError("PWM limit must be in 80–280")
        if not left_count and not right_count:
            return 0, 0
        return self.motion(1, left_count, right_count, pwm, guard, progress,
                           poll_interval=poll_interval)


    def steer(self, control, guard):
        """Run one continuous motor command, refreshed at 50 Hz."""
        if self.signature not in STEERING_SIGNATURES:
            raise DemoError("Continuous steering needs Romi firmware D6 or later")
        guard()
        previous = self.seq
        ack, state, *_ = self.status()
        if ack != previous or state == 1:
            raise DemoError("Romi became busy before continuous steering")
        seq = self.send(3)
        ack_deadline = time.monotonic() + 0.10
        while True:
            ack, state, error, *_ = self.status()
            if ack == seq and state == 1:
                break
            if ack == seq and state == 3:
                raise DemoError(f"Romi rejected steering: {ERRORS.get(error, error)}")
            if ack not in (previous, seq) or time.monotonic() >= ack_deadline:
                raise DemoError("Romi did not acknowledge continuous steering")
            time.sleep(0.005)

        started = next_update = time.monotonic()
        while True:
            guard()
            status = self.status()
            if status[:2] != (seq, 1):
                # Confirm an unexpected status before sending another motor command.
                first_status = status
                status = self.status()
                ack, state, error, left, right = status
                if ack == seq and state == 3:
                    raise DemoError(f"Romi stopped: {ERRORS.get(error, error)} ({left}, {right})")
                if status[:2] != (seq, 1):
                    elapsed = time.monotonic() - started
                    raise DemoError(f"Steering interrupted at {elapsed:.2f} s "
                                    f"(expected sequence {seq}, states {first_status} and {status})")
            _, _, _, left, right = status
            now = time.monotonic()
            if now - started >= 11.5 or now - next_update >= 0.06:
                raise DemoError("Continuous steering exceeded its update deadline")
            counts = (left, right)
            power = control(now - started, counts)
            if power is None:
                self.stop(guard=guard)
                return counts
            packet = COMMAND.pack(seq, 4, *power, 0)
            message = self.message.write(ADDRESS, packet)
            i2c_retry(lambda: self.bus.i2c_rdwr(message), "Refresh Romi wheel PWM")
            next_update += WHEEL_UPDATE_PERIOD
            time.sleep(max(0.0, next_update - time.monotonic()))


class Nano:
    def __init__(self, stream):
        self.stream = stream
        self.buffer = b""
        self.sample = None
        self.timestamp = 0.0

    def refresh(self, timeout):
        self.stream.reset_input_buffer()
        self.buffer = b""
        self.sample = None
        self.timestamp = 0.0
        return self.latest(timeout)

    def wait_for_stream(self, timeout):
        # Opening USB serial can reset the Nano. A buffered line just before
        # reset is not proof that the ~40 ms feedback stream has resumed.
        deadline = time.monotonic() + timeout
        self.refresh(timeout)
        while time.monotonic() < deadline:
            before = self.timestamp
            time.sleep(0.10)
            self.read_available()
            if 0 < self.timestamp - before < 0.25:
                return self.sample
        raise FeedbackError("Fresh Nano feedback is missing at startup")

    def read_available(self):
        try:
            chunk = self.stream.read_all()
        except OSError as error:
            raise FeedbackError(f"Nano feedback disconnected: {error}") from error
        if not chunk:
            return
        lines = (self.buffer + chunk).split(b"\n")
        self.buffer = lines.pop()[-100:]
        for line in lines:
            try:
                reading = tuple(map(int, line.strip().split(b",")))
            except ValueError:
                continue
            if len(reading) == 3 and all(0 <= value <= 1023 for value in reading):
                self.sample = reading
                self.timestamp = time.monotonic()

    def latest(self, timeout=0.0):
        until = time.monotonic() + timeout
        while True:
            self.read_available()
            if self.sample is not None and time.monotonic() - self.timestamp < 0.30:
                return self.sample
            if time.monotonic() >= until:
                raise FeedbackError("Fresh Nano feedback is missing")
            time.sleep(0.02)

    def jaw_sample(self, settle_seconds, guard=None):
        until = time.monotonic() + settle_seconds
        while time.monotonic() < until:
            if guard is not None:
                guard()
            self.latest(timeout=0.30)
            time.sleep(0.02)
        readings = []
        for _ in range(3):
            if guard is not None:
                guard()
            readings.append(self.latest(timeout=0.30)[2])
            time.sleep(0.045)
        return statistics.median(readings)


class Grasp:
    def __init__(self, robot, nano, calibration, notify=None, guard=None):
        self.robot = robot
        self.nano = nano
        self.notify = notify
        self.guard = guard
        self.open_us = calibration["gripper_open_us"]
        self.closed_us = calibration["gripper_empty_closed_us"]
        self.close_limit_us = calibration.get("gripper_close_limit_us")
        self.open_adc = calibration["gripper_open_adc"]
        self.closed_adc = calibration["gripper_empty_closed_adc"]
        self.contact_gap = calibration["contact_gap_adc"]
        self.hold_delta = calibration["hold_extra_us"]
        self.contact_adc = None
        self.lost_since = None
        self.span_adc = self.closed_adc - self.open_adc
        self.span_us = self.closed_us - self.open_us
        self.direction = 1 if self.span_adc > 0 else -1

    def credible(self, adc):
        lower, upper = sorted((self.open_adc, self.closed_adc))
        return lower - 15 <= adc <= upper + 15

    def report(self, event, **values):
        if self.notify is not None:
            self.notify(event, **values)

    def watch(self, timeout=0.25):
        try:
            current = self.nano.latest(timeout=timeout)[2]
        except FeedbackError:
            self.report("feedback_lost")
            raise
        if self.contact_adc is None:
            return
        if not self.credible(current):
            self.report("feedback_outside_range", adc=current)
            raise DemoError("Gripper feedback moved outside its calibrated range")
        if abs(current - self.contact_adc) <= max(12, self.contact_gap + 3):
            self.lost_since = None
        elif self.lost_since is None:
            self.lost_since = time.monotonic()
        elif time.monotonic() - self.lost_since >= 0.30:
            self.report("grip_changed", adc=current)
            raise DemoError("Grip changed during transport")

    def close(self, *, on_contact=None):
        try:
            self.close_with_feedback(on_contact)
        except FeedbackError:
            self.report("feedback_lost")
            raise

    def verify_open(self, settle_seconds=0.55):
        # The first pulse can be acknowledged while the jaws are still opening.
        actual = self.nano.jaw_sample(settle_seconds, self.guard)
        if abs(actual - self.open_adc) > self.contact_gap:
            self.report("open_position_mismatch", adc=actual)
            raise DemoError("Gripper did not reach its calibrated open position")
        return actual

    def close_with_feedback(self, on_contact=None):
        # The straight demo has already opened and verified the jaws before driving.
        tilt_on_contact = on_contact is not None
        start = self.verify_open(0.08 if tilt_on_contact else 0.55)
        step_us, settle_seconds = (45, 0.05) if tilt_on_contact else (25, 0.12)
        limit = self.close_limit_us if tilt_on_contact and self.close_limit_us is not None else self.closed_us
        closing_span = limit - self.open_us
        steps = math.ceil(abs(closing_span) / step_us)
        blocked_steps = 0
        best_travel = 0

        def sample_contact(expected):
            adc = self.nano.jaw_sample(settle_seconds, self.guard)
            if not self.credible(adc):
                raise DemoError("Gripper feedback is outside the calibrated range")
            blocked = (self.direction * (expected - adc) >= self.contact_gap
                       and self.direction * (self.closed_adc - adc) >= self.contact_gap)
            return adc, blocked

        for n in range(1, steps + 1):
            pulse = round(self.open_us + (n / steps) * closing_span)
            fraction = (pulse - self.open_us) / self.span_us
            self.robot.axis("gripper", pulse, self.guard)
            expected = self.open_adc + fraction * self.span_adc
            actual, blocked = sample_contact(expected)
            if tilt_on_contact and blocked:
                # Confirm at the same pulse so a suspected contact is never
                # followed by a tighter command just to verify the prediction.
                actual, blocked = sample_contact(expected)
            best_travel = max(best_travel, self.direction * (actual - start))
            blocked_steps = blocked_steps + 1 if blocked else 0
            if blocked_steps >= (1 if tilt_on_contact else 2):
                if best_travel < 4:
                    raise DemoError("Gripper barely moved: check the feedback lead or an obstruction at the open position")
                break
        else:
            if limit != self.closed_us:
                self.report("contact_unconfirmed", adc=actual, limit_us=limit)
                self.robot.axis("gripper", self.open_us, self.guard)
                raise DemoError("Reached the configured closure limit without confirmed contact")
            self.report("empty_grasp", adc=actual)
            raise DemoError("Reached the calibrated empty close position without confirmed contact")

        def holding_pulse(adc):
            fraction = (adc - self.open_adc) / self.span_adc
            requested = round(self.open_us + fraction * self.span_us
                              + math.copysign(self.hold_delta, self.span_us))
            return max(min(self.open_us, pulse), min(max(self.open_us, pulse), requested))

        hold_us = holding_pulse(actual)
        tolerance = max(12, self.contact_gap + 3)
        self.report("suspected_contact", adc=actual, hold_us=hold_us)
        if tilt_on_contact:
            try:
                on_contact()
                tilted_adc = self.nano.jaw_sample(0.0, self.guard)
                if (not self.credible(tilted_adc)
                        or self.direction * (tilted_adc - actual) > tolerance):
                    self.report("contact_unstable", adc=tilted_adc)
                    raise DemoError("Grip shifted toward empty close during wrist tilt")
                # Use the wider observed jaw position when reducing pressure.
                hold_us = holding_pulse(min(actual, tilted_adc, key=lambda adc: self.direction * adc))
            except (DemoError, OSError, KeyboardInterrupt):
                with contextlib.suppress(DemoError, OSError):
                    self.robot.stop()
                    self.robot.axis("gripper", hold_us, self.guard)
                raise
        self.robot.axis("gripper", hold_us, self.guard)
        held = self.nano.jaw_sample(0.25, self.guard)
        if tilt_on_contact:
            # The jaws can open slightly when the hold pulse is applied.
            confirmed = self.nano.jaw_sample(0.12, self.guard)
            stable = (abs(confirmed - held) <= tolerance
                      and self.direction * (confirmed - actual) <= tolerance
                      and self.direction * (confirmed - self.open_adc) >= 4)
            held = confirmed
        else:
            stable = abs(held - actual) <= tolerance
        if (not stable or not self.credible(held)
                or self.direction * (self.closed_adc - held) < self.contact_gap):
            self.report("contact_unstable", adc=held)
            raise DemoError("Grip position changed while setting the hold pulse")
        self.contact_adc = held
        self.watch()
        self.report("position_held", adc=held, hold_us=hold_us)
        print(f"Contact inferred: ADC={held}, holding at {hold_us} us", flush=True)


def read_calibration(path, mode="run"):
    calibration = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(calibration, dict):
        raise DemoError("Calibration must be a JSON object")
    axes = [("gripper_open_us", "gripper"), ("gripper_empty_closed_us", "gripper")]
    if mode != "grasp":
        axes.extend((
            ("lift_down_us", "lift"), ("lift_up_us", "lift"),
            ("pitch_pickup_us", "pitch"), ("pitch_up_us", "pitch"),
        ))
    for key, axis in axes:
        value = calibration.get(key)
        lower, upper = LIMITS[AXES[axis]]
        if type(value) is not int or not lower <= value <= upper:
            raise DemoError(f"Calibrate {key} first ({lower}–{upper} us)")
    for key in ("gripper_open_adc", "gripper_empty_closed_adc"):
        if type(calibration.get(key)) is not int or not 0 < calibration[key] < 1023:
            raise DemoError(f"Measure {key} on your gripper before running")
    span_adc = abs(calibration["gripper_open_adc"] - calibration["gripper_empty_closed_adc"])
    if span_adc < 25:
        raise DemoError("Open and empty-close ADC readings are too close")
    if abs(calibration["gripper_open_us"] - calibration["gripper_empty_closed_us"]) < 150:
        raise DemoError("The open and empty-close pulse widths are too close")
    limits = [("contact_gap_adc", 6, 25), ("hold_extra_us", 10, 80)]
    if mode != "grasp":
        if mode == "straight":
            cap = calibration.get("gripper_close_limit_us")
            lower, upper = sorted((calibration["gripper_open_us"], calibration["gripper_empty_closed_us"]))
            if cap is not None and (type(cap) is not int or not lower <= cap <= upper
                                    or cap == calibration["gripper_open_us"]):
                raise DemoError("gripper_close_limit_us must be between gripper open and empty close")
            if calibration["lift_down_us"] == calibration["lift_up_us"]:
                raise DemoError("Measure distinct lift pickup and carry positions")
            if calibration["pitch_pickup_us"] == calibration["pitch_up_us"]:
                raise DemoError("Measure distinct wrist pickup and carry positions")
        else:
            if calibration["lift_down_us"] <= calibration["lift_up_us"]:
                raise DemoError("On the standard Romi linkage, lift-down needs a longer pulse than lift-up")
            if calibration["pitch_up_us"] <= calibration["pitch_pickup_us"]:
                raise DemoError("On the standard Romi linkage, pitch-up needs a longer pulse")
        limits.append(("wheel_diameter_mm", 55, 85))
        pwm_keys = ("drive_pwm",) if mode == "straight" else ("drive_pwm", "nudge_pwm", "turn_pwm")
        for key in pwm_keys:
            if type(calibration.get(key)) is not int or not 80 <= calibration[key] <= 280:
                raise DemoError(f"{key} must be a measured integer in 80–280")
        if mode != "straight":
            limits.append(("turn_track_mm", 100, 180))
    if mode == "run":
        limits.extend((("approach_cm", 3, 95), ("nudge_cm", 1, 15)))
    if mode == "straight":
        limits.extend((("approach_cm", 3, 95), ("retreat_cm", 0.5, 20)))
    for key, lower, upper in limits:
        value = calibration.get(key)
        if type(value) not in (float, int) or not lower <= value <= upper:
            raise DemoError(f"{key} must be in {lower}–{upper}")
    if calibration["contact_gap_adc"] * 2 >= span_adc:
        raise DemoError("Contact threshold is too large for the measured gripper travel")
    return calibration


def encoder_counts(cm, wheel_diameter_mm=70.0):
    return round(cm * 10 * (12 * 3952 / 33) / (math.pi * wheel_diameter_mm))


def run_demo(robot, nano, config):
    grasp = Grasp(robot, nano, config)
    nano.latest(timeout=5.0)
    diameter = config["wheel_diameter_mm"]
    approach = encoder_counts(config["approach_cm"], diameter)
    nudge = encoder_counts(config["nudge_cm"], diameter)
    turn = encoder_counts(math.pi * config["turn_track_mm"] / 20, diameter)
    print("Ready. Clear the path and keep hands away from the arm.", flush=True)
    input("Press Enter to start, or Ctrl+C to abort: ")

    # Establish a known transport pose before the first drive.
    robot.axis("lift", config["lift_up_us"])
    time.sleep(0.40)
    robot.axis("pitch", config["pitch_pickup_us"])
    time.sleep(0.35)
    print("1. Drive toward the staged target", flush=True)
    first = robot.move(approach, approach, config["drive_pwm"])

    print("2. Lower the lift and open the gripper", flush=True)
    robot.axis("lift", config["lift_down_us"])
    time.sleep(0.40)
    robot.axis("gripper", config["gripper_open_us"])
    time.sleep(0.35)
    print("3. Nudge forward", flush=True)
    second = robot.move(nudge, nudge, config["nudge_pwm"])

    print("4. Close with position feedback", flush=True)
    try:
        grasp.close()
    except DemoError:
        robot.axis("gripper", config["gripper_open_us"])
        raise
    print("5. Tilt up slightly and lift", flush=True)
    robot.axis("pitch", config["pitch_up_us"], grasp.watch)
    for _ in range(8):
        grasp.watch()
        time.sleep(0.05)
    robot.axis("lift", config["lift_up_us"], grasp.watch)
    for _ in range(8):
        grasp.watch()
        time.sleep(0.05)

    print("6. U-turn and return", flush=True)
    robot.move(turn, -turn, config["turn_pwm"], grasp.watch)
    return_counts = round((sum(first) + sum(second)) / 2)
    robot.move(return_counts, return_counts, config["drive_pwm"], grasp.watch)
    print("Drive stopped. Target held. Place it on a support before opening.", flush=True)


def tilt_after_contact(robot, pitch, guard):
    deadline = time.monotonic() + 1.0

    def tilt_guard():
        guard()
        if time.monotonic() >= deadline:
            raise DemoError("Wrist exceeded the one-second initial grip interval")

    robot.axis("pitch", pitch, tilt_guard)
    for _ in range(6):
        tilt_guard()
        time.sleep(0.05)
    tilt_guard()


def run_straight_demo(robot, nano, config, voltage_alarm):
    check_voltage(voltage_alarm)
    check_feedback(nano.latest(timeout=5))
    diameter = config["wheel_diameter_mm"]
    approach = encoder_counts(config["approach_cm"], diameter)
    retreat = encoder_counts(config["retreat_cm"], diameter)
    pwm = config["drive_pwm"]

    def guard():
        check_voltage(voltage_alarm)
        check_feedback(nano.latest())

    def hold_guard():
        guard()
        grasp.watch(timeout=0)

    def settle(watch):
        for _ in range(9):
            watch()
            time.sleep(0.05)

    def drive(label, left, right, timeout, watch):
        started = time.monotonic()

        def wait_for_drive():
            watch()
            if time.monotonic() - started > timeout:
                raise DemoError(f"{label} exceeded {timeout:g} s")

        counts = robot.move(left, right, pwm, guard=wait_for_drive)
        print(f"{label}: wheel counts {counts}, {time.monotonic() - started:.2f} s", flush=True)
        return counts

    grasp = Grasp(robot, nano, config, guard=guard)
    print("Place the cube at the marked pickup point and clear the path in both directions.",
          flush=True)
    input("Enter to start the straight-line demo, or Ctrl+C to abort: ")
    check_feedback(nano.refresh(timeout=5))
    robot.axis("pitch", config["pitch_pickup_us"], guard)
    settle(guard)
    robot.axis("lift", config["lift_down_us"], guard)
    settle(guard)
    robot.axis("gripper", config["gripper_open_us"], guard)
    grasp.verify_open()

    print("Advancing toward the staged cube", flush=True)
    left, right = drive("Advance", approach, approach, 5.5, guard)
    print("Closing, tilting on contact, then relaxing to the hold pulse", flush=True)
    grasp.close(on_contact=lambda: tilt_after_contact(robot, config["pitch_up_us"], guard))

    print("Raising the arm after grip verification", flush=True)
    robot.axis("lift", config["lift_up_us"], hold_guard)
    settle(hold_guard)

    print("Backing up to the start marker", flush=True)
    drive("Return", -left, -right, 7.0, hold_guard)

    print("Lowering the arm, leveling the wrist, and releasing the cube", flush=True)
    robot.axis("lift", config["lift_down_us"], hold_guard)
    settle(hold_guard)
    robot.axis("pitch", config["pitch_pickup_us"], hold_guard)
    settle(hold_guard)
    robot.axis("gripper", config["gripper_open_us"], guard)
    grasp.verify_open()
    drive("Final retreat", -retreat, -retreat, 1.5, guard)
    print("Straight-line demo complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano", default="/dev/ttyUSB0")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("status")
    sub.add_parser("stop")
    sub.add_parser("feedback")
    axis = sub.add_parser("axis")
    axis.add_argument("axis", choices=AXES)
    axis.add_argument("microseconds", type=int)
    move = sub.add_parser("move")
    move.add_argument("centimeters", type=float)
    move.add_argument("--pwm", type=int, default=170)
    turn = sub.add_parser("turn")
    turn.add_argument("degrees", type=float)
    turn.add_argument("--track-mm", type=float, required=True)
    turn.add_argument("--pwm", type=int, default=150)
    for mode in ("grasp", "run"):
        sub.add_parser(mode).add_argument("--config", type=Path, default=Path("calibration.json"))
    straight = sub.add_parser("straight", help="Pick up a staged cube and return without a camera")
    straight.add_argument("--config", type=Path, default=Path("calibration.json"))
    auto = sub.add_parser("auto", help="Find, pick up, and bring back the orange cube")
    auto.add_argument("--config", type=Path, default=Path("calibration.json"))
    auto.add_argument("--preview-only", action="store_true", help="Show RGB-D without opening motor or servo connections")
    opts = parser.parse_args()

    try:
        if opts.mode == "auto":
            from deskauto import run_auto
            return run_auto(opts)
        if opts.mode == "feedback":
            from serial import Serial
            with Serial(opts.nano, 115200, timeout=0) as stream:
                nano = Nano(stream)
                nano.latest(timeout=5)
                while True:
                    print(dict(zip(AXES, nano.latest(timeout=0.30))), flush=True)
                    time.sleep(0.15)
        if opts.mode in ("grasp", "run", "straight"):
            config = read_calibration(opts.config, mode=opts.mode)
        from smbus2 import SMBus, i2c_msg
        with SMBus(1) as bus:
            robot = Robot(bus, i2c_msg, require_auto=opts.mode == "straight")
            try:
                if opts.mode == "status":
                    status = robot.status()
                    print(f"DeskMate firmware 0x{robot.signature:02X}")
                    print("seq, state, error, left, right:", status)
                elif opts.mode == "stop":
                    robot.stop()
                elif opts.mode == "axis":
                    robot.axis(opts.axis, opts.microseconds)
                elif opts.mode == "move":
                    count = encoder_counts(opts.centimeters)
                    print("Wheel counts:", robot.move(count, count, opts.pwm))
                elif opts.mode == "turn":
                    count = encoder_counts(math.pi * opts.track_mm * opts.degrees / 3600)
                    print("Wheel counts:", robot.move(count, -count, opts.pwm))
                elif opts.mode in ("grasp", "run", "straight"):
                    from serial import Serial
                    with Serial(opts.nano, 115200, timeout=0) as stream:
                        nano = Nano(stream)
                        if opts.mode == "straight":
                            run_straight_demo(robot, nano, config, pi_voltage_alarm())
                        elif opts.mode == "run":
                            run_demo(robot, nano, config)
                        else:
                            nano.latest(timeout=5)
                            robot.axis("gripper", config["gripper_open_us"])
                            nano.jaw_sample(0.5)
                            input("Gripper open. Position the test object, clear your hands, then press Enter: ")
                            grasp = Grasp(robot, nano, config)
                            try:
                                grasp.close()
                            except DemoError:
                                robot.axis("gripper", config["gripper_open_us"])
                                raise
            except (Exception, KeyboardInterrupt):
                try:
                    robot.stop()
                except (DemoError, OSError):
                    pass  # Firmware also stops an active movement if polling ends.
                raise
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError, ValueError, ImportError) as error:
        parser.exit(1, f"DeskMate: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
