"""D435 color segmentation and depth registered to the RGB image."""
import math
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

DEFAULT_VISION = {
    "depth_width": 480, "depth_height": 270,
    "color_width": 424, "color_height": 240, "fps": 15,
    "hsv_lower": [4, 185, 125], "hsv_upper": [20, 255, 255],
    "roi": [0.0, 0.15, 1.0, 1.0],
    "min_core_chroma": 0, "min_area_px": 65, "min_fill": 0.55, "max_aspect": 2.4,
    "min_aspect_hw": 0.0, "min_solidity": 0.0,
    "min_top_fraction": 0.0, "min_top_to_bottom_width": 0.0,
    "min_depth_samples": 18, "min_depth_fraction": 0.35,
    "min_z_m": 0.08, "max_z_m": 1.5, "max_depth_spread_m": 0.055,
    "single_target": False,
}


@dataclass(frozen=True)
class Observation:
    code: str
    xyz: Optional[tuple] = None
    box: Optional[tuple] = None
    pixel: Optional[tuple] = None
    samples: int = 0


def vision_settings(overrides):
    if not isinstance(overrides, dict) or overrides.keys() - DEFAULT_VISION.keys():
        raise ValueError("vision contains unknown settings or is not an object")
    settings = {**DEFAULT_VISION, **overrides}
    for key in ("depth_width", "depth_height", "color_width", "color_height",
                "fps", "min_area_px", "min_depth_samples"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"vision.{key} must be a positive integer")
    lower, upper = settings["hsv_lower"], settings["hsv_upper"]
    if any(not isinstance(values, list) or len(values) != 3 for values in (lower, upper)):
        raise ValueError("vision HSV bounds must have three channels")
    for low, high, cap in zip(lower, upper, (179, 255, 255)):
        if type(low) is not int or type(high) is not int or not 0 <= low <= high <= cap:
            raise ValueError("Invalid OpenCV HSV bounds")
    roi = settings["roi"]
    if (not isinstance(roi, list) or len(roi) != 4
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in roi)
            or roi[0] >= roi[2] or roi[1] >= roi[3]):
        raise ValueError("vision.roi must be [left, top, right, bottom] in fractions")
    for key, low, high in (
        ("min_core_chroma", 0, 255), ("min_fill", 0.01, 1), ("min_depth_fraction", 0.01, 1),
        ("max_aspect", 1, 10), ("min_aspect_hw", 0, 5),
        ("min_solidity", 0, 1), ("min_top_fraction", 0, 0.9),
        ("min_top_to_bottom_width", 0, 5), ("min_z_m", 0.01, 3), ("max_z_m", 0.02, 10),
        ("max_depth_spread_m", 0.001, 1),
    ):
        if type(settings[key]) not in (int, float) or not low <= settings[key] <= high:
            raise ValueError(f"vision.{key} must be in {low}–{high}")
    if settings["min_z_m"] >= settings["max_z_m"]:
        raise ValueError("Minimum Z must be below maximum Z")
    if not isinstance(settings["single_target"], bool):
        raise ValueError("vision.single_target must be a boolean")
    return settings


def _matches_shape(contour, x, y, w, h, area, mask_shape, cfg):
    """Filter candidate contours by fill, upright aspect, solidity, and T-flange profile."""
    if not (area >= cfg["min_area_px"] and area / (w * h) >= cfg["min_fill"]
            and max(w / h, h / w) <= cfg["max_aspect"]):
        return False
    if cfg["min_aspect_hw"] > 0 and h / w < cfg["min_aspect_hw"]:
        return False
    if cfg["min_solidity"] > 0:
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0 or area / hull_area < cfg["min_solidity"]:
            return False
    if cfg["min_top_fraction"] > 0 or cfg["min_top_to_bottom_width"] > 0:
        roi_mask = np.zeros((h, w), np.uint8)
        local_contour = contour - np.array([[[x, y]]], dtype=contour.dtype)
        cv2.drawContours(roi_mask, [local_contour], -1, 255, cv2.FILLED)
        if cfg["min_top_fraction"] > 0 and h >= 4:
            half = h // 2
            top_px = np.count_nonzero(roi_mask[:half, :])
            bot_px = np.count_nonzero(roi_mask[h - half:, :])
            if top_px + bot_px == 0 or top_px / (top_px + bot_px) < cfg["min_top_fraction"]:
                return False
        bottom_clipped = (y + h == mask_shape[0])
        if cfg["min_top_to_bottom_width"] > 0 and h >= 12 and not bottom_clipped:
            row_widths = np.count_nonzero(roi_mask, axis=1)
            top_w = int(np.max(row_widths[:max(1, h // 3)]))
            bot_w = float(np.median(row_widths[max(0, 2 * h // 3):]))
            if bot_w <= 0 or top_w / bot_w < cfg["min_top_to_bottom_width"]:
                return False
    return True


def _t_shape_bonus(contour, x, y, w, h):
    """Return True when the unclipped contour shows a wider top flange over a narrower stem."""
    if h < 12 or w < 4:
        return False
    roi_mask = np.zeros((h, w), np.uint8)
    local_contour = contour - np.array([[[x, y]]], dtype=contour.dtype)
    cv2.drawContours(roi_mask, [local_contour], -1, 255, cv2.FILLED)
    half = h // 2
    top_px = np.count_nonzero(roi_mask[:half, :])
    bot_px = np.count_nonzero(roi_mask[h - half:, :])
    if top_px + bot_px == 0 or top_px / (top_px + bot_px) < 0.49:
        return False
    row_widths = np.count_nonzero(roi_mask, axis=1)
    top_w = int(np.max(row_widths[:max(1, h // 3)]))
    bot_w = float(np.median(row_widths[max(0, 2 * h // 3):]))
    return bot_w > 0 and top_w / bot_w >= 1.10


def detect(color, aligned_depth, scale, deproject, cfg):
    if color is None or aligned_depth is None or color.shape[:2] != aligned_depth.shape:
        return Observation("incomplete_rgbd")
    height, width = aligned_depth.shape
    left, top, right, bottom = map(int, np.array(cfg["roi"]) * [width, height, width, height])
    if right - left < 3 or bottom - top < 3:
        return Observation("empty_roi")
    hsv = cv2.cvtColor(color[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, tuple(cfg["hsv_lower"]), tuple(cfg["hsv_upper"]))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if not _matches_shape(contour, x, y, w, h, area, mask.shape, cfg):
            continue
        roi_d = aligned_depth[top + y:top + y + h, left + x:left + x + w] * scale
        valid_d = roi_d[np.isfinite(roi_d) & (roi_d > 0)]
        has_depth = len(valid_d) >= cfg["min_depth_samples"]
        if has_depth:
            med_z = float(np.median(valid_d))
            if med_z < cfg["min_z_m"] or med_z > cfg["max_z_m"]:
                continue
        candidates.append((contour, x, y, w, h, has_depth, area))
    if not candidates:
        return Observation("target_absent")
    if len(candidates) != 1:
        if not cfg.get("single_target"):
            return Observation("ambiguous_target")
        candidates.sort(
            key=lambda item: (item[5], _t_shape_bonus(*item[:5]), item[6]), reverse=True,
        )

    # A green fragment on the edge of the image may outrank the actual cup.
    # Keep the best diagnostic only if none of the candidates is measurable.
    failure = None
    for contour, x, y, w, h, _, _ in candidates:
        result = _measure_candidate(contour, x, y, w, h, left, top, mask, hsv,
                                    aligned_depth, scale, deproject, cfg)
        if result.xyz is not None:
            return result
        if failure is None:
            failure = result
    return failure


def _measure_candidate(contour, x, y, w, h, left, top, mask, hsv, aligned_depth, scale, deproject, cfg):
    box = (left + x, top + y, w, h)
    bottom_only = (y + h == mask.shape[0] and x > 0 and y > 0 and x + w < mask.shape[1])
    if x == 0 or y == 0 or x + w == mask.shape[1] or (y + h == mask.shape[0] and not (cfg.get("single_target") and bottom_only)):
        return Observation("target_clipped", box=box)
    local_contour = contour - np.array([[[x, y]]], dtype=contour.dtype)
    interior = np.zeros((h, w), np.uint8)
    cv2.drawContours(interior, [local_contour], -1, 255, cv2.FILLED)
    interior = cv2.erode(interior, None, iterations=2, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    interior = (interior > 0) & (mask[y:y + h, x:x + w] > 0)
    if cfg["min_core_chroma"] > 0:
        # HSV hue becomes unreliable on nearly black surfaces. Require a
        # colored core, but keep the dim outer contour for shape and depth.
        region = hsv[y:y + h, x:x + w]
        chroma = region[:, :, 1].astype(np.uint16) * region[:, :, 2]
        colored = interior & (chroma >= 255 * cfg["min_core_chroma"])
        if np.count_nonzero(colored) < max(4, 0.20 * np.count_nonzero(interior)):
            return Observation("weak_target_color", box=box)
    depths = aligned_depth[top + y:top + y + h, left + x:left + x + w] * scale
    valid = interior & np.isfinite(depths) & (depths >= cfg["min_z_m"]) & (depths <= cfg["max_z_m"])
    rows, cols = np.nonzero(valid)
    count = len(rows)
    if count < max(cfg["min_depth_samples"], cfg["min_depth_fraction"] * np.count_nonzero(interior)):
        return Observation("invalid_target_depth", box=box, samples=count)
    z_values = depths[valid]
    low, high = np.quantile(z_values, [0.15, 0.85])
    if high - low > cfg["max_depth_spread_m"]:
        return Observation("inconsistent_depth", box=box, samples=count)
    inliers = (z_values >= low) & (z_values <= high)
    px = (float(np.median(cols[inliers]) + left + x), float(np.median(rows[inliers]) + top + y))
    xyz = tuple(float(v) for v in deproject(px, float(np.median(z_values[inliers]))))
    if not all(math.isfinite(v) for v in xyz) or xyz[2] <= 0:
        return Observation("invalid_projection", box=box, samples=count)
    return Observation("target", xyz, box, px, count)


def rgbd_frames(cfg, stop):
    import pyrealsense2 as rs

    pipe = rs.pipeline()
    streams = rs.config()
    streams.enable_stream(rs.stream.depth, cfg["depth_width"], cfg["depth_height"],
                          rs.format.z16, cfg["fps"])
    streams.enable_stream(rs.stream.color, cfg["color_width"], cfg["color_height"],
                          rs.format.bgr8, cfg["fps"])
    profile = pipe.start(streams)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        last_numbers = None
        while not stop.is_set():
            frames = align.process(pipe.wait_for_frames(1500))
            acquired = time.monotonic()
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color or not depth:
                continue
            numbers = (color.get_frame_number(), depth.get_frame_number())
            if last_numbers and any(a <= b for a, b in zip(numbers, last_numbers)):
                continue
            last_numbers = numbers
            intrinsics = color.profile.as_video_stream_profile().intrinsics

            def deproject(pixel, z):
                if intrinsics.model == rs.distortion.modified_brown_conrady:
                    matrix = np.array([[intrinsics.fx, 0, intrinsics.ppx],
                                       [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]], dtype=float)
                    normalized = cv2.undistortPoints(
                        np.array([[pixel]], dtype=float), matrix, np.array(intrinsics.coeffs)
                    )[0, 0]
                    return (*[v * z for v in normalized], z)
                return rs.rs2_deproject_pixel_to_point(intrinsics, pixel, z)

            yield acquired, np.asanyarray(color.get_data()), np.asanyarray(depth.get_data()), scale, deproject
    finally:
        pipe.stop()


def encode(color, observation, obstacle=None):
    image = color.copy()
    if obstacle is not None and obstacle.box:
        ox, oy, ow, oh = obstacle.box
        cv2.rectangle(image, (ox, oy), (ox + ow - 1, oy + oh - 1), (0, 60, 255), 2)
        if obstacle.xyz is not None:
            label = f"OBS {obstacle.xyz[0]*100:+.0f},{obstacle.xyz[2]*100:.0f}cm"
            cv2.putText(image, label, (ox, max(12, oy - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 60, 255), 1, cv2.LINE_AA)
    if observation.box:
        x, y, w, h = observation.box
        if observation.xyz is not None:
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (0, 170, 255), 2)
        else:
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (160, 160, 160), 1)
    if observation.pixel:
        cv2.drawMarker(image, tuple(map(round, observation.pixel)), (255, 255, 255),
                       cv2.MARKER_CROSS, 11, 1)
    success, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not success:
        raise RuntimeError("RGB preview JPEG encoding failed")
    return jpeg.tobytes()


def fit_camera_to_body(camera, body):
    """Fit a rigid transform to paired optical and tabletop coordinates."""
    camera = np.asarray(camera, dtype=float)
    body = np.asarray(body, dtype=float)
    if (camera.shape != body.shape or camera.ndim != 2 or camera.shape[0] < 6
            or camera.shape[1] != 3 or not np.isfinite(camera).all() or not np.isfinite(body).all()):
        raise ValueError("Supply six or more finite paired 3D camera/body points in meters")
    cam_mean, body_mean = camera.mean(axis=0), body.mean(axis=0)
    cam_centered, body_centered = camera - cam_mean, body - body_mean
    u, spread, vt = np.linalg.svd(cam_centered.T @ body_centered)
    if spread[1] < 0.05 * spread[0] or spread[0] < 1e-5:
        raise ValueError("Spread the calibration points across a wider area in both axes")
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = body_mean - rotation @ cam_mean
    errors = np.linalg.norm(camera @ rotation.T + translation - body, axis=1)
    return rotation, translation, errors


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Fit the D435 optical-to-body geometry.")
    parser.add_argument("pairs", type=Path, help="JSON with equal camera_xyz_m and body_xyz_m arrays")
    args = parser.parse_args()
    try:
        data = json.loads(args.pairs.read_text(encoding="utf-8-sig"))
        rotation, translation, errors = fit_camera_to_body(data["camera_xyz_m"], data["body_xyz_m"])
        print(json.dumps({"camera_rotation": rotation.tolist(),
                          "camera_translation_m": translation.tolist(),
                          "residuals_m": errors.tolist()}, indent=2))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Geometry fit: {error}\n")
