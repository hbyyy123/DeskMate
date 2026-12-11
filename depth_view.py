#!/usr/bin/env python3
"""Live Z16 depth preview on 127.0.0.1:8080. Open via SSH port forwarding."""
import argparse
import contextlib
import io
import math
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    OVERLAY_FONT = ImageFont.truetype("DejaVuSans.ttf", 19)
except OSError:
    OVERLAY_FONT = ImageFont.load_default()

PAGE = b"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>DeskMate depth</title>
<body style="font:16px system-ui;background:#12151b;color:white;margin:2rem">
<h1>DeskMate depth camera</h1>
<p>Aim the crosshair at an object to read its depth. Near: yellow. Far: dark blue.</p>
<img src="/depth.mjpg" alt="Live depth images" style="width:min(95vw,960px)">
</body></html>"""


def center_depth_m(depth, meters_per_unit):
    height, width = depth.shape
    x, y = width // 2, height // 2
    patch = depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
    valid = patch[patch > 0]
    if valid.size < 3:
        return None
    return float(np.median(valid)) * meters_per_unit


def draw_depth_overlay(image, distance):
    draw = ImageDraw.Draw(image)
    x, y = image.width // 2, image.height // 2
    crosshair = (
        (x - 12, y, x - 4, y), (x + 4, y, x + 12, y),
        (x, y - 12, x, y - 4), (x, y + 4, x, y + 12),
    )
    for segment in crosshair:
        draw.line(segment, fill="black", width=4)
        draw.line(segment, fill="white", width=2)

    label = "Center: no valid depth" if distance is None else f"Center: {distance:.2f} m"
    text_box = draw.textbbox((13, 11), label, font=OVERLAY_FONT)
    draw.rectangle((7, 7, text_box[2] + 6, text_box[3] + 5), fill="#0c1018")
    draw.text((13, 11), label, font=OVERLAY_FONT, fill="white")


def serialize_depth(depth, near, far, meters_per_unit):
    brightness = (far - np.clip(depth.astype(np.float32), near, far)) / (far - near)
    brightness = (brightness * 255).astype(np.uint8)
    image = ImageOps.colorize(Image.fromarray(brightness), "#16336b", "#ffd24c")
    image.paste("black", mask=Image.fromarray((depth == 0).astype(np.uint8) * 255))
    draw_depth_overlay(image, center_depth_m(depth, meters_per_unit))
    result = io.BytesIO()
    image.save(result, "JPEG", quality=75)
    return result.getvalue()


def video_args(opts, *args):
    return ["v4l2-ctl", "--device", opts.device, *args]


def v4l_frames(opts):
    setting = f"--set-fmt-video=width={opts.width},height={opts.height},pixelformat=Z16 "
    rate = f"--set-parm={opts.fps}"
    current = subprocess.check_output(
        video_args(opts, setting, rate, "--get-fmt-video"), text=True
    )
    shape = re.search(r"Width/Height\s*:\s*(\d+)\s*/\s*(\d+)", current)
    stride = re.search(r"Bytes per Line\s*:\s*(\d+)", current)
    frame = re.search(r"Size Image\s*:\s*(\d+)", current)
    pixel_format = re.search(r"Pixel Format\s*:\s*'([^']+)'", current)
    if not all((shape, stride, frame, pixel_format)) or pixel_format[1].strip() != "Z16":
        raise RuntimeError(f"V4L2 did not accept Z16 on {opts.device}:\n{current}")
    width, height = map(int, shape.groups())
    step = int(stride[1])
    byte_count = int(frame[1])
    if (width, height) != (opts.width, opts.height) or step < width * 2 or byte_count < step * height:
        raise RuntimeError(f"Camera did not accept the requested depth layout:\n{current}")

    # v4l2-ctl writes captured data to stdout and capture statistics to stderr.
    with subprocess.Popen(
        video_args(opts, setting, rate, "--stream-mmap=4", "--stream-to=-"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as reader:
        try:
            while True:
                data = reader.stdout.read(byte_count)
                if len(data) != byte_count:
                    raise RuntimeError("Depth camera stopped sending frames")
                depth = np.ndarray((height, width), dtype="<u2", buffer=data, strides=(step, 2))
                yield depth, opts.depth_unit_mm / 1000
        finally:
            if reader.poll() is None:
                reader.terminate()


def sdk_frames(opts):
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, opts.width, opts.height, rs.format.z16, opts.fps)
    profile = pipe.start(config)
    try:
        meters_per_unit = profile.get_device().first_depth_sensor().get_depth_scale()
        while True:
            depth = pipe.wait_for_frames(3000).get_depth_frame()
            if depth:
                yield np.asanyarray(depth.get_data()), meters_per_unit
    finally:
        pipe.stop()


class Preview(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
            return
        if self.path != "/depth.mjpg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        sequence = 0
        self.connection.settimeout(4.0)
        with contextlib.suppress(OSError):
            while True:
                with self.server.ready:
                    ready = self.server.ready.wait_for(
                        lambda: self.server.sequence != sequence, timeout=5.0
                    )
                    if not ready:
                        return
                    sequence, jpeg = self.server.sequence, self.server.jpeg
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--device", help="V4L2 Z16 node, e.g. /dev/video2")
    source.add_argument("--sdk", action="store_true", help="Use installed pyrealsense2")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--near", type=int, default=200, help="minimum displayed raw depth")
    parser.add_argument("--far", type=int, default=2000, help="maximum displayed raw depth")
    parser.add_argument("--depth-unit-mm", type=float, default=1.0,
                        help="millimeters per Z16 unit in V4L2 mode (D435 default: 1)")
    opts = parser.parse_args()
    if not 0 <= opts.near < opts.far <= 65535 or min(opts.width, opts.height, opts.fps) < 1:
        parser.error("Invalid display range or camera mode")
    if not math.isfinite(opts.depth_unit_mm) or opts.depth_unit_mm <= 0:
        parser.error("--depth-unit-mm must be positive and finite")
    frames = sdk_frames(opts) if opts.sdk else v4l_frames(opts)
    with contextlib.closing(frames), ThreadingHTTPServer(("127.0.0.1", 8080), Preview) as server:
        server.ready = threading.Condition()
        server.sequence = 0
        server.jpeg = b""
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        print("Depth preview: http://127.0.0.1:8080 via the SSH tunnel", flush=True)
        try:
            for depth, meters_per_unit in frames:
                jpeg = serialize_depth(depth, opts.near, opts.far, meters_per_unit)
                with server.ready:
                    server.jpeg = jpeg
                    server.sequence += 1
                    server.ready.notify_all()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
