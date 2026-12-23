<div align="center">

<h1>DeskMate: Vision-Guided Autonomous Object Retrieval with a Low-Cost Mobile Manipulator</h1>

<p><sub>UC Berkeley · EECS 249A · Group 3</sub></p>

<p>
  <a href="https://raw.githubusercontent.com/hbyyy123/DeskMate/readme-media/git_demo.mp4">
    <img src="https://img.shields.io/badge/Demo_Video-MP4-B91C1C?style=flat-square&logo=youtube&logoColor=white&labelColor=374151" height="24" alt="Demo Video (MP4)">
  </a>
  &nbsp;
  <a href="https://raw.githubusercontent.com/hbyyy123/DeskMate/readme-media/Final_report_group3.pdf">
    <img src="https://img.shields.io/badge/Report-PDF-003262?style=flat-square&logo=googledocs&logoColor=white&labelColor=374151" height="24" alt="Report (PDF)">
  </a>
  &nbsp;
  <a href="https://github.com/hbyyy123/DeskMate/blob/readme-media/Poster_Group%203.pdf">
    <img src="https://img.shields.io/badge/Poster-PDF-B45309?style=flat-square&logo=googleslides&logoColor=white&labelColor=374151" height="24" alt="Poster (PDF)">
  </a>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=374151" height="20" alt="Python 3.13"></a>
  <a href="https://opencv.org/"><img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" height="20" alt="OpenCV"></a>
  <a href="https://github.com/realsenseai/librealsense/tree/v2.59.2"><img src="https://img.shields.io/badge/RealSense-v2.59.2-0068B5?style=flat-square&logo=intel&logoColor=white&labelColor=374151" height="20" alt="RealSense v2.59.2"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" height="20" alt="NumPy"></a>
  <a href="https://www.arduino.cc/"><img src="https://img.shields.io/badge/Arduino-C%2B%2B-00979D?style=flat-square&logo=arduino&logoColor=white&labelColor=374151" height="20" alt="Arduino C++"></a>
  <a href="https://www.debian.org/"><img src="https://img.shields.io/badge/Debian-systemd-A81D33?style=flat-square&logo=debian&logoColor=white&labelColor=374151" height="20" alt="Debian systemd"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-15803D?style=flat-square&logo=opensourceinitiative&logoColor=white&labelColor=374151" height="20" alt="MIT License"></a>
</p>

<table width="100%">
  <thead>
    <tr>
      <th width="25%" align="center">
        <img src="https://api.iconify.design/lucide/camera.svg?color=%230068B5" width="16" height="16" align="absmiddle" alt="">&nbsp; Camera
      </th>
      <th width="25%" align="center">
        <img src="https://cdn.simpleicons.org/raspberrypi/A22846" width="16" height="16" align="absmiddle" alt="">&nbsp; Compute
      </th>
      <th width="25%" align="center">
        <img src="https://cdn.simpleicons.org/arduino/00979D" width="16" height="16" align="absmiddle" alt="">&nbsp; Control Board
      </th>
      <th width="25%" align="center">
        <img src="https://api.iconify.design/lucide/bot.svg?color=%23003262" width="16" height="16" align="absmiddle" alt="">&nbsp; Chassis &amp; Arm
      </th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Intel RealSense D435</td>
      <td align="center">Raspberry Pi 4</td>
      <td align="center">Romi 32U4 · Arduino Nano</td>
      <td align="center">Pololu Romi Chassis &amp; Arm</td>
    </tr>
  </tbody>
</table>

</div>

With one button press, DeskMate finds a light-green cup, detours around an obstacle if needed, and brings the cup back to its starting point.

https://github.com/user-attachments/assets/d42417c4-f4cc-40ea-8441-144092eb9b1a

[![DeskMate project poster showing the robot, retrieval sequence, and lab results](https://raw.githubusercontent.com/hbyyy123/DeskMate/readme-media/poster.png)](https://github.com/hbyyy123/DeskMate/blob/readme-media/Poster_Group%203.pdf)

<p align="center">
  <a href="#-system-overview">Overview</a> ·
  <a href="#-offline-operation--live-preview">Operation</a> ·
  <a href="#-hardware--wiring">Hardware</a> ·
  <a href="#-troubleshooting">Troubleshooting</a> ·
  <a href="#-software-firmware--calibration">Setup</a> ·
  <a href="#-manual-commands--unit-tests">Commands</a>
</p>

---

## <img src="https://api.iconify.design/lucide/layout-grid.svg?color=%23003262" width="20" height="20" align="absmiddle" alt=""> System Overview

DeskMate uses an **Intel RealSense D435** RGB-D camera, a **Raspberry Pi 4** controller, a **Pololu Romi Chassis** with a **Pololu Romi 32U4 Control Board** (firmware `0xD8`), and an **Arduino Nano** servo feedback bridge to locate a tabletop target, approach smoothly at 50 Hz under gyroscope heading control, grasp gently, lift and release gripper PWM during transport, return to the origin, set the object down, and retreat.

A systemd service (`deskmate-pickup.service`) runs the system completely offline on boot (triggered by Romi **Button A**) while serving a live color camera stream, target overlay, and stage telemetry on port `8080` whenever connected to a hotspot or local network.

### Key Entry Points

| Module | Role |
| :--- | :--- |
| **`vision_pickup.py`** | Main autonomous workflow — 360° smooth scan, centering, continuous 50 Hz gyroscope approach with live D435 heading trim, one-time lateral check below `check_z_m` (`0.29 m`), seamless blind `0.5 s` slow finish (`PWM 80`) from `handoff_z_m` (`0.255 m`), gentle plateau grasp, wrist tilt (`pitch_up_us`), lift, D8 passive PWM release (`gripper = 0`), U-turn, return to origin, unload, and `1 s` reverse. Supports `--wait-button` for offline Button A operation. |
| **`timed_pickup.py`** | Shared 50 Hz gyroscope motion primitives (`count_drive`, `timed_drive`, `turn_to`), gentle contact detection (`close_gently`), stall-relief easing (`ease_grip`), and Button A daemon loop (`wait_for_button`), plus standalone timed pickup mode. |
| **`deskvision.py`** | D435 RGB-D alignment, HSV segmentation, contour filtering (`single_target` mode supports close targets touching the bottom edge of the ROI), depth outlier rejection, and optical-to-body calibration (`fit_camera_to_body`). |
| **`deskauto.py`** | HTTP live preview server (`/` and `/status.json`), geometry model, and legacy step-based auto controller. |
| **`robot.py`** | I²C driver for Romi firmware (`0xD5`–`0xD8`), Nano serial potentiometer reader, safety guards (undervoltage, feedback saturation, stall detection), and CLI utilities (`status`, `feedback`, `move`, `turn`, `axis`, `grasp`, `straight`, `auto`). |
| **`RomiDemo/RomiDemo.ino`** & **`NanoFeedback/NanoFeedback.ino`** | Arduino sketches for Romi 32U4 (`0xD8` continuous steering + `pulse == 0` PWM release) and Nano 3-axis analog feedback (115200 baud CSV: `pitch,lift,gripper`). |
| **`test_deskauto.py`** | Offline unit and regression test suite (no hardware required). |

## <img src="https://api.iconify.design/lucide/play-circle.svg?color=%230F766E" width="20" height="20" align="absmiddle" alt=""> Offline Operation & Live Preview

### 1. Fully Offline Mode (No Laptop / No Wi-Fi Required)

1. Power the Raspberry Pi 4 via its dedicated USB-C power bank and turn on the Romi battery pack (with the `5V -> RPISHDN` isolation jumper installed).
2. Allow about 30 seconds after powering both boards. If the preview is available, wait for `Ready`. A press before the first counter read becomes part of the baseline and does not start a run. Neither network access nor an accurate wall clock is required.
3. Set the arm height and wrist angle for pickup. Place the cup about 30-90 cm away on a clear flat surface. Press **Button A** once and keep the base still during the first 5 seconds. After fresh Nano feedback arrives, the controller commands full opening before gyro calibration. Two successive jaw medians within 3 ADC counts under active PWM indicate a settled jaw, regardless of absolute ADC. A mechanical jam can also look stationary, so keep the jaw path clear. The wrist and lift stay at the staged pose until grasping.
4. If the cup is already visible, the robot centers it directly. Otherwise it sweeps in one direction up to a full turn (365 degrees including overlap). The gyro adjusts the starting `search_pwm` (56 by default) toward 42 degrees per second, slowing toward 32 when two observations agree and time permits. A right detour starts a left sweep and a left detour starts a right sweep.
   - A new cup requires four agreeing observations in five frames spanning at least 0.15 s. A centered cup confirmed at rest can be approached immediately.
   - If confirmation comes after the robot has turned past the cup, it stops and checks the bearing again. After a turn, two of three fresh stationary frames must match the confirmed cup. If the check fails, the robot resumes the same sweep for the remaining angle, with at most three retries. A full sweep without a lock ends with one more stationary check.
5. With the example configuration, an orange obstacle within 14.5 cm of the path center and at least 4 cm in front of the cup triggers a 45° detour at 34 cm. An obstacle already closer than 22 cm in the path stops the run. After a detour, the robot returns via the saved waypoint. At the origin it lowers the arm, restores the starting wrist angle, opens the jaws, then reverses for one second. Check `Contact` for closure time.
6. The service returns to `Ready` after release or a failed attempt. To check a full sweep, remove the cup and look for `Scan_end` in `journalctl -u deskmate-pickup.service`. A full turn with `locked=False` followed by `No target confirmed` is expected in this test.

For offline diagnosis, group `button_attempts.log` by boot ID and `uptime_s`. Wall time may be wrong after power loss until NTP synchronizes. `TRACE` saves the recent stages after each run, including scan statistics. The preview estimates event times using the viewing device's clock and the Pi's uptime.

### 2. Live Browser View Over PC Hotspot

Because `deskmate-pickup.service` binds to `0.0.0.0:8080` on boot:

1. Enable your PC's mobile hotspot so the Pi connects automatically.
2. Open `http://<pi-ip>:8080/` directly in any browser (no SSH tunnel required).
3. The page displays the live D435 RGB stream, current stage, `Depth Z`, lateral offset, pose and recent events. A yellow box indicates a measurable target in the current frame. Gray boxes mark rejected candidates. The orange obstacle has a separate status line. Look for `Target locked` in the task stages to confirm that the robot accepted the cup for approach. In `Ready`, the service waits for Button A even when a cup is visible.

## <img src="https://api.iconify.design/lucide/cpu.svg?color=%230068B5" width="20" height="20" align="absmiddle" alt=""> Hardware & Wiring

### Hardware Stack

| Component | Role / Notes |
| :--- | :--- |
| **Pololu Romi Chassis** & **Romi Arm Kit** | Differential-drive mobile base and 3-servo robotic arm |
| **Pololu Romi 32U4 Control Board** | Low-level motor/gyro/servo controller (firmware `0xD8`), I²C slave |
| **Raspberry Pi 4** | Main controller running vision, 50 Hz guidance, systemd service, and HTTP UI (`:8080`) |
| **Arduino Nano** | 3-axis analog servo potentiometer feedback bridge (115200 baud CSV) |
| **Intel RealSense D435** | RGB-D camera (firmware `5.16.0.1`), `480x270` depth / `424x240` color at `15 fps` |

### Wiring & Power Isolation

- **Static camera-only bench testing**: Power the Pi from a USB-C power bank, keep the Romi battery off, and unplug the Romi Micro-USB cable (Romi USB back-powers logic and, without isolation, feeds 5 V onto the header).
- **Pi power isolation**: With all power off, install an insulated jumper from `5V` to `RPISHDN` on the Romi board. Verify `RPISHDN ≈ 5 V` and `RPI5V ≈ 0 V` with only the Romi battery on, then connect the Pi USB-C power bank. Check `vcgencmd get_throttled` (`0x0` expected; `0x50005` indicates undervoltage/throttling).
- **Servo & Nano wiring**:
  - Romi servo control pins: `A0` (Pitch), `A3` (Lift), `A4` (Gripper).
  - Nano analog feedback pins: `A0` (Pitch), `A1` (Lift), `A2` (Gripper).
  - Power servos from a regulated 4.8–6 V buck converter with common ground across Pi, Romi, Nano, and servo supply.
- **D435 camera**: Connect to a Pi USB-A port using a USB 3-capable cable (`lsusb -t`). Verified with D435 firmware `5.16.0.1` at `480x270` depth and `424x240` color (`15 fps`).

References: [Pololu Romi Power](https://www.pololu.com/docs/0J69/3.5) · [RPi Header & I²C](https://www.pololu.com/docs/0J69/3.7) · [Pololu Arm](https://www.pololu.com/docs/0J76/4)

## <img src="https://api.iconify.design/lucide/wrench.svg?color=%23B45309" width="20" height="20" align="absmiddle" alt=""> Troubleshooting

| Symptom | What to check |
| :--- | :--- |
| A green object appears in the preview but the robot keeps searching | `Target detected` describes one RGB-D frame. The controller checks several frames for a consistent position before it accepts the cup. `Target_locked` marks the transition to approach. The orange obstacle has its own status line. |
| The robot pauses after a detour or loses the cup during a turn | Look for `Detour_drive`, then `Reacquiring` with the wheel counts and opposite scan direction. If the STOP acknowledgement is missing, the controller retries STOP within the original timeout. A persistent fault ends the run. In `Scan_end`, compare the peak vote count with the number of valid frames. |
| Button A appears unresponsive or placement stops early | Check for `Ready` before pressing A. `Preparing` confirms the press. Keep the base still during `Calibrating`. Check `Startup_open` before travel and `Lift_restored`, `Wrist_restored`, then `Jaw_open` at drop-off. If a step fails, read the last `Stopped` event before retrying. |

Use the live page or inspect the service log on the Pi with:

```bash
journalctl -u deskmate-pickup.service -b -n 100 --no-pager
```

## <img src="https://api.iconify.design/lucide/settings.svg?color=%235C3EE8" width="20" height="20" align="absmiddle" alt=""> Software, Firmware & Calibration

<details>
<summary><strong>Software & SDK Setup (Raspberry Pi 4)</strong></summary>

Install system Python packages:

```bash
sudo apt install -y python3-numpy python3-pil python3-opencv python3-smbus2 python3-serial v4l-utils
```

If building `pyrealsense2` from source with RSUSB backend (e.g., Debian 13 / ARM64 / Python 3.13 using [librealsense v2.59.2](https://github.com/realsenseai/librealsense/tree/v2.59.2)):

```bash
cmake -S . -B build-pi -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_PYTHON_BINDINGS=ON -DPYTHON_EXECUTABLE=/usr/bin/python3 \
  -DFORCE_RSUSB_BACKEND=ON -DBUILD_WITH_CUDA=OFF -DBUILD_WITH_DDS=OFF \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
  -DBUILD_TOOLS=OFF
cmake --build build-pi -j 3 --target pyrealsense2
module=$(find "$PWD/build-pi" -name 'pyrealsense2.cpython-313*.so' -print -quit)
test -n "$module" && export PYTHONPATH="$(dirname "$module")"
python3 -c 'import cv2, pyrealsense2'
```

Ensure udev permissions allow the `plugdev` group access to Intel RealSense `8086:0b07`, and ensure the user belongs to `i2c`, `dialout`, and `video`.

</details>

<details>
<summary><strong>Firmware, Calibration & Bench Checks</strong></summary>

1. Flash `RomiDemo/RomiDemo.ino` (`Pololu A-Star 32U4` + `Romi32U4`) to the Romi and `NanoFeedback/NanoFeedback.ino` to the Nano.
2. Verify hardware communication on the Pi:
   ```bash
   python3 robot.py status
   python3 robot.py --nano /dev/ttyUSB0 feedback
   ```
3. With drive wheels raised, verify forward wheel sign (`move 3 --pwm 150`), U-turn accuracy (`turn 180`), and safe servo limits (`axis`).
4. Copy `calibration.example.json` to `calibration.json` on the Pi and fill in your measured servo endpoints (`lift_down_us`, `lift_up_us`, `pitch_pickup_us`, `pitch_up_us`, `gripper_open_us`, `gripper_open_adc`, `gripper_close_limit_us`, `contact_gap_adc`), `vision` HSV thresholds/ROI, and `vision_pickup` tuning (`handoff_z_m`, `handoff_cam_x_m`, `check_z_m`, `final_approach_s`, `final_pwm`, `pwm`, `fast_pwm`).
5. If upgrading an existing calibration, merge the example's green-cup settings (`vision.roi` of `[0, 0.18, 1, 1]`, `min_core_chroma` of 16) and `vision_pickup.search_pwm` of 56 into your local file. Keep the measured servo endpoints and camera offsets for your robot.
6. Adjust the service user, project path and Python module path in `deskmate-pickup.service` to match your Pi. Install the service with the following commands.
   ```bash
   sudo cp deskmate-pickup.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now deskmate-pickup.service
   ```

</details>

## <img src="https://api.iconify.design/lucide/terminal.svg?color=%23374151" width="20" height="20" align="absmiddle" alt=""> Manual Commands & Unit Tests

- **Visual preview only**:
  ```bash
  PYTHONPATH="$HOME/deskmate-sdk/rsusb-preview-2.58.4" python3 robot.py auto --preview-only --config calibration.json
  ```
- **Manual visual pickup (prompt or immediate)**:
  ```bash
  PYTHONPATH="$HOME/deskmate-sdk/rsusb-preview-2.58.4" python3 vision_pickup.py --config calibration.json
  ```
- **Timed straight pickup (no camera)**:
  ```bash
  python3 robot.py --nano /dev/ttyUSB0 straight --config calibration.json
  ```
- **Run offline unit tests (no robot/camera required)**:
  ```bash
  python3 -m unittest -v test_deskauto
  ```

## <img src="https://api.iconify.design/lucide/scale.svg?color=%2315803D" width="20" height="20" align="absmiddle" alt=""> License

This project is released under the [MIT License](LICENSE). Copyright © 2026 Boyong Huang.
