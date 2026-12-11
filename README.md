# DeskMate Autonomous Visual Pickup

DeskMate uses an Intel RealSense D435 RGB-D camera, a Raspberry Pi controller, a Pololu Romi 32U4 base (firmware `0xD8`), and an Arduino Nano servo feedback bridge to locate a tabletop target, approach smoothly at 50 Hz under gyroscope heading control, grasp gently, lift and release gripper PWM during transport, return to the origin, set the object down, and retreat.

A systemd service (`deskmate-pickup.service`) runs the system completely offline on boot (triggered by Romi **Button A**) while serving a live color camera stream, target overlay, and stage telemetry on port `8080` whenever connected to a hotspot or local network.

For detailed Chinese experiment logs and step-by-step lab notes, see [EXPERIMENT_AND_USAGE.md](EXPERIMENT_AND_USAGE.md).

## Key Entry Points

- **`vision_pickup.py`**: Main autonomous workflow — 360° smooth scan, centering, continuous 50 Hz gyroscope approach with live D435 heading trim, one-time lateral check below `check_z_m` (`0.29 m`), seamless blind `0.7 s` slow finish (`PWM 80`) from `handoff_z_m` (`0.255 m`), gentle plateau grasp, wrist tilt (`pitch_up_us`), lift, D8 passive PWM release (`gripper = 0`), U-turn, return to origin, unload, and `1 s` reverse. Supports `--wait-button` for offline Button A operation.
- **`timed_pickup.py`**: Shared 50 Hz gyroscope motion primitives (`count_drive`, `timed_drive`, `turn_to`), gentle contact detection (`close_gently`), stall-relief easing (`ease_grip`), and Button A daemon loop (`wait_for_button`), plus standalone timed pickup mode.
- **`deskvision.py`**: D435 RGB-D alignment, HSV segmentation, contour filtering (`single_target` mode supports close targets touching the bottom edge of the ROI), depth outlier rejection, and optical-to-body calibration (`fit_camera_to_body`).
- **`deskauto.py`**: HTTP live preview server (`/` and `/status.json`), geometry model, and legacy step-based auto controller.
- **`robot.py`**: I²C driver for Romi firmware (`0xD5`–`0xD8`), Nano serial potentiometer reader, safety guards (undervoltage, feedback saturation, stall detection), and CLI utilities (`status`, `feedback`, `move`, `turn`, `axis`, `grasp`, `straight`, `auto`).
- **`RomiDemo/RomiDemo.ino`** & **`NanoFeedback/NanoFeedback.ino`**: Arduino sketches for Romi 32U4 (`0xD8` continuous steering + `pulse == 0` PWM release) and Nano 3-axis analog feedback (115200 baud CSV: `pitch,lift,gripper`).
- **`test_deskauto.py`**: Offline unit and regression test suite (`34` tests, no hardware required).

## Offline Operation & Live Camera Preview

### 1. Fully Offline Mode (No Laptop / No Wi-Fi Required)
1. Power the Raspberry Pi via its dedicated USB-C power bank and turn on the Romi battery pack (with the `5V -> RPISHDN` isolation jumper installed).
2. Wait ~20–30 seconds for boot and `deskmate-pickup.service` initialization.
3. Place the target cup/object within ~30–90 cm on a clear flat surface, then press **Button A** on the Romi once to execute a full pickup-and-return cycle.
4. After returning and releasing the object, the service automatically returns to `Ready` for the next Button A press.

### 2. Live Browser View Over PC Hotspot
Because `deskmate-pickup.service` binds to `0.0.0.0:8080` on boot:
1. Enable your PC's mobile hotspot so the Pi connects automatically.
2. Open `http://<pi-ip>:8080/` directly in any browser (no SSH tunnel required).
3. The page displays the live D435 RGB stream with bounding box & crosshair, current stage, `Depth Z` and lateral offset, estimated pose/heading, and recent events.

## Wiring & Power Isolation

- **Static camera-only bench testing**: Power the Pi from a USB-C power bank, keep the Romi battery off, and unplug the Romi Micro-USB cable (Romi USB back-powers logic and, without isolation, feeds 5 V onto the header).
- **Pi power isolation**: With all power off, install an insulated jumper from `5V` to `RPISHDN` on the Romi board. Verify `RPISHDN ≈ 5 V` and `RPI5V ≈ 0 V` with only the Romi battery on, then connect the Pi USB-C power bank. Check `vcgencmd get_throttled` (`0x0` expected; `0x50005` indicates undervoltage/throttling).
- **Servo & Nano wiring**:
  - Romi servo control pins: `A0` (Pitch), `A3` (Lift), `A4` (Gripper).
  - Nano analog feedback pins: `A0` (Pitch), `A1` (Lift), `A2` (Gripper).
  - Power servos from a regulated 4.8–6 V buck converter with common ground across Pi, Romi, Nano, and servo supply.
- **D435 camera**: Connect to a Pi USB-A port using a USB 3-capable cable (`lsusb -t`). Verified with D435 firmware `5.16.0.1` at `480x270` depth and `424x240` color (`15 fps`).

References: [Pololu Romi Power](https://www.pololu.com/docs/0J69/3.5) · [RPi Header & I²C](https://www.pololu.com/docs/0J69/3.7) · [Pololu Arm](https://www.pololu.com/docs/0J76/4)

## Software & SDK Setup (Raspberry Pi)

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

## Firmware, Calibration & Bench Checks

1. Flash `RomiDemo/RomiDemo.ino` (`Pololu A-Star 32U4` + `Romi32U4`) to the Romi and `NanoFeedback/NanoFeedback.ino` to the Nano.
2. Verify hardware communication on the Pi:
   ```bash
   python3 robot.py status
   python3 robot.py --nano /dev/ttyUSB0 feedback
   ```
3. With drive wheels raised, verify forward wheel sign (`move 3 --pwm 150`), U-turn accuracy (`turn 180`), and safe servo limits (`axis`).
4. Copy `calibration.example.json` to `calibration.json` on the Pi and fill in your measured servo endpoints (`lift_down_us`, `lift_up_us`, `pitch_pickup_us`, `pitch_up_us`, `gripper_open_us`, `gripper_open_adc`, `gripper_close_limit_us`, `contact_gap_adc`), `vision` HSV thresholds/ROI, and `vision_pickup` tuning (`handoff_z_m`, `handoff_cam_x_m`, `check_z_m`, `final_approach_s`, `final_pwm`, `pwm`, `fast_pwm`).
5. Install the systemd service (`deskmate-pickup.service`):
   ```bash
   sudo cp deskmate-pickup.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now deskmate-pickup.service
   ```

## Manual Commands & Unit Tests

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
