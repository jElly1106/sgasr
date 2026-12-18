"""Standardize labeled fundus images and retain both clean and soft-flagged cases."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)


class PreprocessFailure(Exception):
    def __init__(self, message, reasons=None):
        super().__init__(message)
        self.reasons = reasons or []


def odd_ksize(value):
    value = max(3, int(round(value)))
    if value % 2 == 0:
        value += 1
    return value


def normalize_dataset_name(dataset_name):
    s = str(dataset_name).strip().lower()
    return "".join(ch for ch in s if ch.isalnum())


def get_profile_key_for_dataset(dataset_name):
    norm = normalize_dataset_name(dataset_name)
    if "messidor" in norm:
        return "messidor"
    if "aptos" in norm:
        return "aptos_medium"
    if "eyepacs" in norm or ("eye" in norm and "pacs" in norm):
        return "strict"
    if "idrid" in norm:
        return "idrid_relaxed_fov"
    return "strict"


def get_dataset_quality_settings(dataset_name, config):
    base_qcfg = dict(config["quality"])

    base_behavior = {
        "enable_soft_rules": True,
        "use_contrast_rule": True,
        "use_dynamic_range_rule": True,
        "use_center_offset_soft_rule": True,
        "fov_hard_extreme_only": False,
        "disable_fov_hard_fail": False,
    }

    profile_key = get_profile_key_for_dataset(dataset_name)
    profile = config.get("quality_profiles", {}).get(profile_key, {})

    qcfg = dict(base_qcfg)
    qcfg.update(profile.get("threshold_overrides", {}))

    behavior = dict(base_behavior)
    behavior.update(profile.get("behavior_overrides", {}))

    return qcfg, behavior, profile_key


def load_rgb_image(img_path):
    img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_rgb_image(img_rgb, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", img_bgr)
    if not success:
        raise ValueError(f"Failed to encode image: {out_path}")
    encoded.tofile(str(out_path))


def largest_connected_component(mask):
    mask_u8 = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return None, None, 0, None

    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0:
        return None, None, 0, None

    largest_idx = int(np.argmax(areas)) + 1
    component = (labels == largest_idx).astype(np.uint8)
    x = int(stats[largest_idx, cv2.CC_STAT_LEFT])
    y = int(stats[largest_idx, cv2.CC_STAT_TOP])
    w = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
    h = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])
    area = int(stats[largest_idx, cv2.CC_STAT_AREA])

    contours, _ = cv2.findContours(component.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    return component, (x, y, x + w, y + h), area, contour


def detect_fundus_roi(img_rgb, config):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    fg_cfg = config["foreground"]

    blurred = cv2.GaussianBlur(gray, (odd_ksize(fg_cfg["blur_ksize"]), odd_ksize(fg_cfg["blur_ksize"])), 0)
    otsu_threshold, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(float(fg_cfg["threshold"]), float(otsu_threshold) * float(fg_cfg["otsu_scale"]))

    mask = (blurred >= threshold).astype(np.uint8) * 255
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (odd_ksize(fg_cfg["close_kernel"]), odd_ksize(fg_cfg["close_kernel"])),
    )
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (odd_ksize(fg_cfg["open_kernel"]), odd_ksize(fg_cfg["open_kernel"])),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    component, bbox, area, contour = largest_connected_component(mask)
    if component is None or contour is None:
        raise PreprocessFailure("Fundus ROI detection failed.", ["roi_detection_failed"])

    filled = np.zeros_like(component, dtype=np.uint8)
    cv2.drawContours(filled, [contour], -1, 1, thickness=-1)

    dilate_iterations = int(fg_cfg.get("dilate_iterations", 0))
    if dilate_iterations > 0:
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        filled = cv2.dilate(filled, dilate_kernel, iterations=dilate_iterations)

    component, bbox, area, contour = largest_connected_component(filled)
    if component is None or contour is None:
        raise PreprocessFailure("Fundus ROI detection failed after mask refinement.", ["roi_detection_failed"])

    h, w = gray.shape
    area_ratio = float(area) / float(max(h * w, 1))
    if area_ratio < float(fg_cfg["min_component_area_ratio"]):
        raise PreprocessFailure(
            f"Fundus ROI too small: area_ratio={area_ratio:.4f}",
            ["roi_too_small"],
        )

    return {
        "gray": gray,
        "mask": component.astype(np.uint8),
        "bbox": bbox,
        "area": int(area),
        "area_ratio": area_ratio,
        "contour": contour,
    }


def estimate_fundus_circle(mask, contour):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise PreprocessFailure("Fundus ROI has no valid pixels.", ["roi_detection_failed"])

    area = float(xs.size)
    centroid_x = float(xs.mean())
    centroid_y = float(ys.mean())

    if contour is not None and len(contour) >= 5:
        (circle_x, circle_y), enclosing_radius = cv2.minEnclosingCircle(contour)
    else:
        circle_x, circle_y = centroid_x, centroid_y
        enclosing_radius = math.sqrt(area / math.pi)

    area_radius = math.sqrt(area / math.pi)
    radius = float(max(area_radius, enclosing_radius * 0.98, 1.0))

    return {
        "center_x": float(circle_x),
        "center_y": float(circle_y),
        "radius": radius,
        "centroid_x": centroid_x,
        "centroid_y": centroid_y,
    }


def rasterize_circle(shape, center_x, center_y, radius):
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - float(center_x)) ** 2 + (yy - float(center_y)) ** 2
    return dist2 <= float(radius) ** 2


def compute_fov_metrics(mask, circle_info, config):
    h, w = mask.shape
    cx = float(circle_info["center_x"])
    cy = float(circle_info["center_y"])
    radius = float(circle_info["radius"])

    mask_bool = mask.astype(bool)
    circle_bool = rasterize_circle(mask.shape, cx, cy, radius)

    theoretical_circle_area = max(math.pi * radius * radius, 1.0)
    intersection_pixels = int(np.logical_and(mask_bool, circle_bool).sum())
    union_pixels = max(int(np.logical_or(mask_bool, circle_bool).sum()), 1)

    border_touch = bool(
        mask_bool[0, :].any()
        or mask_bool[-1, :].any()
        or mask_bool[:, 0].any()
        or mask_bool[:, -1].any()
    )

    min_border_distance = min(cx, cy, (w - 1) - cx, (h - 1) - cy)
    border_margin_ratio = float(min_border_distance / max(radius, 1e-6))

    image_center_x = (w - 1) / 2.0
    image_center_y = (h - 1) / 2.0
    center_offset_ratio = float(
        math.hypot(cx - image_center_x, cy - image_center_y) / max(radius, 1e-6)
    )

    edge_samples = int(config["circle"]["edge_sample_points"])
    angles = np.linspace(0.0, 2.0 * math.pi, num=edge_samples, endpoint=False)
    edge_x = cx + radius * np.cos(angles)
    edge_y = cy + radius * np.sin(angles)
    edge_outside = (edge_x < 0) | (edge_x > (w - 1)) | (edge_y < 0) | (edge_y > (h - 1))
    edge_truncation_ratio = float(edge_outside.mean())

    return {
        "fov_touch_border": border_touch,
        "fov_complete_ratio": float(mask_bool.sum() / theoretical_circle_area),
        "fov_circle_coverage_ratio": float(intersection_pixels / theoretical_circle_area),
        "fov_circle_iou": float(intersection_pixels / union_pixels),
        "border_margin_ratio": border_margin_ratio,
        "center_offset_ratio": center_offset_ratio,
        "edge_truncation_ratio": edge_truncation_ratio,
    }


def build_stats_mask(mask, erode_kernel_size):
    mask_u8 = (mask > 0).astype(np.uint8)
    erode_kernel_size = int(erode_kernel_size)
    if erode_kernel_size <= 1:
        return mask_u8

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (odd_ksize(erode_kernel_size), odd_ksize(erode_kernel_size)),
    )
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    if int(eroded.sum()) < 64:
        return mask_u8
    return eroded


def compute_roi_quality_metrics(gray, roi_mask, config):
    quality_cfg = config["quality"]
    stats_mask = build_stats_mask(roi_mask, quality_cfg["stats_mask_erode_kernel"]).astype(bool)

    pixels = gray[stats_mask].astype(np.float32)
    if pixels.size < 64:
        raise PreprocessFailure("ROI pixels are insufficient for quality estimation.", ["roi_too_small"])

    p1, p99 = np.percentile(pixels, [1.0, 99.0])
    laplacian = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    blur_values = laplacian[stats_mask]

    return {
        "roi_gray_mean": float(pixels.mean()),
        "roi_gray_std": float(pixels.std()),
        "roi_dynamic_range": float(p99 - p1),
        "blur_score": float(blur_values.var()),
        "underexposed_ratio": float((pixels <= float(quality_cfg["underexposed_threshold"])).mean()),
        "overexposed_ratio": float((pixels >= float(quality_cfg["overexposed_threshold"])).mean()),
    }


def largest_component_area(mask_bool, min_pixels=1):
    mask_u8 = (mask_bool.astype(np.uint8)) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

    best_area = 0
    best_mask = np.zeros_like(mask_bool, dtype=bool)

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < int(min_pixels):
            continue
        if area > best_area:
            best_area = area
            best_mask = (labels == label_idx)

    return best_area, best_mask


def compute_dark_artifact_metrics(gray, roi_mask, circle_info, config):
    qcfg = config["quality"]

    stats_mask = build_stats_mask(roi_mask, qcfg["stats_mask_erode_kernel"]).astype(bool)
    pixels = gray[stats_mask].astype(np.float32)

    if pixels.size < 64:
        return {
            "largest_dark_region_ratio": 0.0,
            "central_dark_region_ratio": 0.0,
            "dark_region_threshold": 0.0,
        }

    p5, p15 = np.percentile(pixels, [5.0, float(qcfg["dark_region_percentile"])])

    dark_threshold = min(float(qcfg["dark_region_abs_threshold"]), float(p15))
    dark_threshold = max(dark_threshold, float(p5) + 2.0)

    dark_mask = (gray.astype(np.float32) <= dark_threshold) & stats_mask

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (odd_ksize(qcfg["dark_region_close_kernel"]), odd_ksize(qcfg["dark_region_close_kernel"]))
    )
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (odd_ksize(qcfg["dark_region_open_kernel"]), odd_ksize(qcfg["dark_region_open_kernel"]))
    )

    dark_u8 = (dark_mask.astype(np.uint8)) * 255
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, close_kernel)
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_OPEN, open_kernel)
    dark_mask = dark_u8 > 0

    roi_area = max(int(stats_mask.sum()), 1)
    largest_dark_area, _ = largest_component_area(
        dark_mask,
        min_pixels=qcfg["dark_region_min_component_pixels"]
    )
    largest_dark_region_ratio = float(largest_dark_area / roi_area)

    cx = float(circle_info["center_x"])
    cy = float(circle_info["center_y"])
    radius = float(circle_info["radius"])
    central_zone = rasterize_circle(
        gray.shape,
        cx,
        cy,
        radius * float(qcfg["central_zone_radius_ratio"])
    ) & stats_mask

    central_area = max(int(central_zone.sum()), 1)
    central_dark_region_ratio = float(np.logical_and(dark_mask, central_zone).sum() / central_area)

    return {
        "largest_dark_region_ratio": largest_dark_region_ratio,
        "central_dark_region_ratio": central_dark_region_ratio,
        "dark_region_threshold": float(dark_threshold),
    }


def assess_quality(roi_metrics, fov_metrics, dataset_name, config):
    qcfg, behavior, profile_key = get_dataset_quality_settings(dataset_name, config)

    hard_reasons = []
    soft_reasons = []

    def hard_or_soft(condition_hard, condition_soft, hard_reason, soft_reason=None, allow_soft=True):
        if condition_hard:
            hard_reasons.append(hard_reason)
        elif behavior["enable_soft_rules"] and allow_soft and condition_soft:
            soft_reasons.append(soft_reason or hard_reason)

    hard_or_soft(
        roi_metrics["roi_area_ratio"] < qcfg["hard_min_roi_area_ratio"],
        roi_metrics["roi_area_ratio"] < qcfg["soft_min_roi_area_ratio"],
        "roi_too_small",
        "roi_area_small",
    )
    hard_or_soft(
        roi_metrics["roi_gray_mean"] < qcfg["hard_min_roi_gray_mean"],
        roi_metrics["roi_gray_mean"] < qcfg["soft_min_roi_gray_mean"],
        "roi_extremely_dark",
        "roi_slightly_dark",
    )

    if behavior["use_contrast_rule"]:
        hard_or_soft(
            roi_metrics["roi_gray_std"] < qcfg["hard_min_roi_gray_std"],
            roi_metrics["roi_gray_std"] < qcfg["soft_min_roi_gray_std"],
            "roi_very_low_contrast",
            "roi_low_contrast",
        )

    if behavior["use_dynamic_range_rule"]:
        hard_or_soft(
            roi_metrics["roi_dynamic_range"] < qcfg["hard_min_roi_dynamic_range"],
            roi_metrics["roi_dynamic_range"] < qcfg["soft_min_roi_dynamic_range"],
            "roi_dynamic_range_too_low",
            "roi_dynamic_range_limited",
        )

    hard_or_soft(
        roi_metrics["blur_score"] < qcfg["hard_min_blur_score"],
        roi_metrics["blur_score"] < qcfg["soft_min_blur_score"],
        "severe_blur",
        "mild_blur",
    )
    hard_or_soft(
        roi_metrics["underexposed_ratio"] > qcfg["hard_max_underexposed_ratio"],
        roi_metrics["underexposed_ratio"] > qcfg["soft_max_underexposed_ratio"],
        "severe_underexposure",
        "mild_underexposure",
    )
    hard_or_soft(
        roi_metrics["overexposed_ratio"] > qcfg["hard_max_overexposed_ratio"],
        roi_metrics["overexposed_ratio"] > qcfg["soft_max_overexposed_ratio"],
        "severe_overexposure",
        "mild_overexposure",
    )

    hard_or_soft(
        roi_metrics["largest_dark_region_ratio"] > qcfg["hard_max_largest_dark_region_ratio"],
        roi_metrics["largest_dark_region_ratio"] > qcfg["soft_max_largest_dark_region_ratio"],
        "large_dark_artifact",
        "mild_dark_artifact",
    )

    hard_or_soft(
        roi_metrics["central_dark_region_ratio"] > qcfg["hard_max_central_dark_region_ratio"],
        roi_metrics["central_dark_region_ratio"] > qcfg["soft_max_central_dark_region_ratio"],
        "central_dark_occlusion",
        "central_dark_shadow",
    )

    if behavior.get("disable_fov_hard_fail", False):
        fov_hard = False
    elif behavior["fov_hard_extreme_only"]:
        # For APTOS, only extreme field-of-view loss triggers rejection.
        fov_hard = (
            fov_metrics["fov_complete_ratio"] < qcfg["extreme_min_fov_complete_ratio"]
            or fov_metrics["border_margin_ratio"] < qcfg["extreme_min_border_margin_ratio"]
            or fov_metrics["edge_truncation_ratio"] > qcfg["extreme_max_edge_truncation_ratio"]
        )
    else:
        fov_hard = (
            fov_metrics["fov_complete_ratio"] < qcfg["hard_min_fov_complete_ratio"]
            or fov_metrics["border_margin_ratio"] < qcfg["hard_min_border_margin_ratio"]
            or fov_metrics["edge_truncation_ratio"] > qcfg["hard_max_edge_truncation_ratio"]
        )

    fov_soft = (
        fov_metrics["fov_touch_border"]
        or fov_metrics["fov_complete_ratio"] < qcfg["soft_min_fov_complete_ratio"]
        or fov_metrics["border_margin_ratio"] < qcfg["soft_min_border_margin_ratio"]
        or fov_metrics["edge_truncation_ratio"] > qcfg["soft_max_edge_truncation_ratio"]
    )

    if fov_hard:
        hard_reasons.append("severe_fov_incomplete")
    elif behavior["enable_soft_rules"] and fov_soft:
        soft_reasons.append("mild_fov_incomplete")

    if behavior["enable_soft_rules"] and behavior["use_center_offset_soft_rule"]:
        if fov_metrics["center_offset_ratio"] > qcfg["soft_max_center_offset_ratio"]:
            soft_reasons.append("center_offset_large")

    hard_reasons = sorted(set(hard_reasons))
    soft_reasons = sorted(set(soft_reasons))

    if hard_reasons:
        status = "failed"
    elif soft_reasons:
        status = "soft_low_quality"
    else:
        status = "ok"

    return status, hard_reasons, soft_reasons, profile_key


def extract_square_crop_with_padding(img_rgb, center_x, center_y, half_size, pad_value):
    if half_size <= 0:
        raise ValueError("half_size must be positive.")

    side = max(1, int(round(half_size * 2.0)))
    x1 = int(round(center_x - half_size))
    y1 = int(round(center_y - half_size))
    x2 = x1 + side
    y2 = y1 + side

    h, w = img_rgb.shape[:2]
    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)

    if src_x1 >= src_x2 or src_y1 >= src_y2:
        raise ValueError("Computed crop does not overlap the source image.")

    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    canvas = np.full((side, side, 3), int(pad_value), dtype=np.uint8)
    canvas[dst_y1:dst_y2, dst_x1:dst_x2] = img_rgb[src_y1:src_y2, src_x1:src_x2]
    return canvas


def apply_center_circle_mask(img_rgb, radius_ratio, pad_value):
    h, w = img_rgb.shape[:2]
    radius = min(h, w) * 0.5 * float(radius_ratio)
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    circle_mask = rasterize_circle((h, w), cx, cy, radius)

    output = np.full_like(img_rgb, int(pad_value))
    output[circle_mask] = img_rgb[circle_mask]
    return output


def standardize_fundus_image(img_rgb, circle_info, config):
    circle_cfg = config["circle"]
    crop_radius = float(circle_info["radius"]) * float(circle_cfg["crop_radius_scale"])
    cropped = extract_square_crop_with_padding(
        img_rgb,
        center_x=float(circle_info["center_x"]),
        center_y=float(circle_info["center_y"]),
        half_size=crop_radius,
        pad_value=config["pad_value"],
    )
    resized = cv2.resize(
        cropped,
        (int(config["target_size"]), int(config["target_size"])),
        interpolation=cv2.INTER_AREA,
    )

    if circle_cfg["apply_output_circle_mask"]:
        resized = apply_center_circle_mask(
            resized,
            radius_ratio=circle_cfg["output_circle_radius_ratio"],
            pad_value=config["pad_value"],
        )

    return resized


def preprocess_one_image(img_path, dataset_name, config):
    try:
        img_rgb = load_rgb_image(img_path)
    except Exception as exc:
        raise PreprocessFailure(str(exc), ["image_read_failed"]) from exc

    roi_info = detect_fundus_roi(img_rgb, config)
    circle_info = estimate_fundus_circle(roi_info["mask"], roi_info["contour"])

    roi_metrics = compute_roi_quality_metrics(roi_info["gray"], roi_info["mask"], config)
    roi_metrics["roi_area_ratio"] = float(roi_info["area_ratio"])

    dark_metrics = compute_dark_artifact_metrics(
        roi_info["gray"],
        roi_info["mask"],
        circle_info,
        config
    )
    roi_metrics.update(dark_metrics)

    fov_metrics = compute_fov_metrics(roi_info["mask"], circle_info, config)

    preprocess_status, hard_reasons, soft_reasons, profile_key = assess_quality(
        roi_metrics,
        fov_metrics,
        dataset_name,
        config,
    )

    if preprocess_status == "failed":
        detail = ", ".join(hard_reasons) if hard_reasons else "unknown_hard_quality_failure"
        raise PreprocessFailure(f"Hard quality failure: {detail}", hard_reasons)

    processed_img = standardize_fundus_image(img_rgb, circle_info, config)

    return processed_img, {
        "preprocess_status": preprocess_status,
        "hard_reasons": hard_reasons,
        "soft_reasons": soft_reasons,
        "quality_reasons": ";".join(soft_reasons),
        "quality_profile": profile_key,
        "debug_metrics": {
            **roi_metrics,
            **fov_metrics,
            "circle_center_x": float(circle_info["center_x"]),
            "circle_center_y": float(circle_info["center_y"]),
            "circle_radius": float(circle_info["radius"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("preprocessing.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rows = pd.read_csv(args.input, dtype={"image_id": str})
    required = {"image_id", "dataset_name", "image_path", "label_mapped"}
    if required - set(rows):
        parser.error(f"Missing input columns: {sorted(required - set(rows))}")
    if rows.duplicated(["dataset_name", "image_id"]).any():
        parser.error("Duplicate image ID within a dataset")
    rows["label_mapped"] = pd.to_numeric(rows["label_mapped"], errors="coerce")
    if "split" in rows and not rows["split"].isin(["train", "val", "test"]).all():
        parser.error("Optional split values must be train, val or test")
    args.output.mkdir(parents=True, exist_ok=True)
    accepted, rejected = [], []
    for row in rows.to_dict("records"):
        domain, uid = row["dataset_name"], row["image_id"]
        for key in (domain, uid):
            if not isinstance(key, str) or not key.strip() or key in (".", "..") or "/" in key or "\\" in key:
                raise ValueError(f"Invalid dataset name or image ID: {key!r}")
        if pd.isna(row["label_mapped"]) or row["label_mapped"] not in range(5):
            rejected.append((domain, uid, "invalid_label"))
            continue
        path = args.input.parent / row["image_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            image, info = preprocess_one_image(path, domain, config)
        except PreprocessFailure as exc:
            rejected.append((domain, uid, str(exc)))
            continue
        out = Path("images") / domain / (uid + ".png")
        save_rgb_image(image, args.output / out)
        record = {
            "dataset_name": domain, "image_id": uid,
            "label_mapped": int(row["label_mapped"]),
            "processed_image_path": out.as_posix(),
            "preprocess_status": info["preprocess_status"],
            "quality_reasons": info["quality_reasons"],
        }
        if "split" in row:
            record["split"] = row["split"]
        accepted.append(record)
    pd.DataFrame(accepted).to_csv(args.output / "metadata.csv", index=False)
    pd.DataFrame(rejected, columns=["dataset_name", "image_id", "reason"]).to_csv(
        args.output / "rejected.csv", index=False)
    print(f"Retained {len(accepted)} images, rejected {len(rejected)}")
    if not accepted:
        raise SystemExit("No usable images. Check the input labels and rejected.csv.")


if __name__ == "__main__":
    main()
