"""
Inference module for drone orthophoto semantic segmentation.
- When custom trained weights (weights/parcel_seg_model.pth) are active, runs
  batched DeepLabV3Plus sliding-window inference.
- Otherwise (zero-shot mode), runs Ultralytics SAM 2.1 Tiny (sam2.1_t.pt)
  automatic mask generation on 1024x1024 tiles and classifies isolated physical
  structures into PARCEL (1), BUILDING (2), and ROAD (3) using geometry & spectral cues.
"""

import io
import logging
import math
import time
from pathlib import Path

import numpy as np
import cv2
import rasterio
import rasterio.warp
import rasterio.enums
from PIL import Image
import shapely.geometry
import torch
from django.conf import settings

from mapper.mongo import get_db
from . import model_loader

logger = logging.getLogger(__name__)

# ImageNet normalization parameters
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

MAX_INFERENCE_DIM = 2048
INFERENCE_BATCH_SIZE = 4


def _normalize_rgb_uint8(chw_array: np.ndarray) -> np.ndarray:
    """
    Normalizes a (3, H, W) raster array (uint8, uint16, or float) to (H, W, 3) uint8.
    """
    if chw_array.shape[0] == 1:
        chw_array = np.repeat(chw_array, 3, axis=0)
    elif chw_array.shape[0] > 3:
        chw_array = chw_array[:3]

    hwc = np.transpose(chw_array, (1, 2, 0))
    if hwc.dtype == np.uint8:
        return np.ascontiguousarray(hwc)

    out = np.zeros_like(hwc, dtype=np.uint8)
    for c in range(3):
        band = hwc[:, :, c].astype(np.float32)
        valid = band[band > 0]
        if len(valid) > 0:
            p2, p98 = np.percentile(valid, (2, 98))
            if p98 > p2:
                band = np.clip((band - p2) / (p98 - p2) * 255.0, 0, 255)
            else:
                band = np.clip(band, 0, 255)
        else:
            band = np.clip(band, 0, 255)
        out[:, :, c] = band.astype(np.uint8)
    return out


def generate_web_preview_from_rgb(rgb_uint8: np.ndarray) -> bytes:
    """
    Compresses an (H, W, 3) uint8 RGB array into web-friendly PNG bytes.
    """
    img = Image.fromarray(rgb_uint8)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _estimate_gsd_meters(scaled_transform, src_crs, center_lat: float) -> float:
    """
    Estimates ground sampling distance (meters per pixel) for the resampled raster.
    """
    px_w = abs(float(scaled_transform.a))
    px_h = abs(float(scaled_transform.e))
    px_size = 0.5 * (px_w + px_h)

    crs_str = str(src_crs).upper() if src_crs else ""
    if "4326" in crs_str or "LONGLAT" in crs_str or px_size < 0.01:
        # Geographic degrees -> approximate meters
        meters_per_deg = 111320.0 * max(0.2, math.cos(math.radians(center_lat)))
        return max(0.02, px_size * meters_per_deg)
    return max(0.02, px_size)


def _run_sam_zeroshot(rgb_uint8: np.ndarray, gsd_m: float):
    """
    Runs Ultralytics SAM 2.1 Tiny automatic mask generation on non-overlapping
    1024x1024 tiles and classifies each isolated mask into PARCEL (1),
    BUILDING (2), or ROAD (3) using geometry + spectral/texture cues
    (rejecting street intersections & crosswalks from BUILDING).
    """
    sam_model = model_loader.get_sam_model()
    h, w, _ = rgb_uint8.shape

    tile_size = 1024
    y_coords = list(range(0, h, tile_size))
    x_coords = list(range(0, w, tile_size))

    parcel_mask = np.zeros((h, w), dtype=np.uint8)
    road_mask = np.zeros((h, w), dtype=np.uint8)
    building_mask = np.zeros((h, w), dtype=np.uint8)
    confidence_map = np.full((h, w), 0.85, dtype=np.float32)

    total_tiles = len(y_coords) * len(x_coords)
    print(
        f"[AI Pipeline] Step 2/3: Running SAM 2.1 zero-shot segmentation ({total_tiles} tiles on {w}x{h})...",
        flush=True,
    )

    sq_m_per_px = gsd_m * gsd_m

    for y in y_coords:
        for x in x_coords:
            actual_h = min(tile_size, h - y)
            actual_w = min(tile_size, w - x)
            tile_rgb = rgb_uint8[y : y + actual_h, x : x + actual_w]

            results = sam_model.predict(tile_rgb, verbose=False)
            if not results or results[0].masks is None:
                continue

            masks_tensor = results[0].masks.data
            confs_tensor = results[0].boxes.conf if results[0].boxes is not None else None

            tile_gray = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2GRAY)
            tile_hsv = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2HSV)
            tile_laplacian = cv2.Laplacian(tile_gray, cv2.CV_32F)
            tile_area_px = actual_h * actual_w

            for idx in range(masks_tensor.shape[0]):
                mask_np = masks_tensor[idx].cpu().numpy() > 0.5
                if mask_np.shape != (actual_h, actual_w):
                    mask_np = cv2.resize(
                        mask_np.astype(np.uint8),
                        (actual_w, actual_h),
                        interpolation=cv2.INTER_NEAREST,
                    ) > 0

                px_area = int(np.count_nonzero(mask_np))
                if px_area < 120 or px_area > int(0.65 * tile_area_px):
                    continue

                area_sqm = px_area * sq_m_per_px
                if area_sqm < 30.0:
                    continue

                contours, _ = cv2.findContours(
                    mask_np.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if not contours:
                    continue
                largest_cnt = max(contours, key=cv2.contourArea)
                pts = largest_cnt.reshape(-1, 2)
                if len(pts) < 4:
                    continue

                poly = shapely.geometry.Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.is_empty or poly.area <= 0:
                    continue

                perim_px = float(poly.length)
                min_rect = poly.minimum_rotated_rectangle
                min_rect_area = float(min_rect.area)
                rectangularity = float(poly.area) / max(1e-6, min_rect_area)
                isoperimetric = (perim_px * perim_px) / max(1e-6, float(poly.area))

                rect_coords = list(min_rect.exterior.coords)
                if len(rect_coords) >= 4:
                    s1 = math.hypot(rect_coords[1][0] - rect_coords[0][0], rect_coords[1][1] - rect_coords[0][1])
                    s2 = math.hypot(rect_coords[2][0] - rect_coords[1][0], rect_coords[2][1] - rect_coords[1][1])
                    aspect_ratio = max(s1, s2) / max(1e-6, min(s1, s2))
                else:
                    aspect_ratio = 1.0

                gray_mean = float(np.mean(tile_gray[mask_np]))
                sat_mean = float(np.mean(tile_hsv[:, :, 1][mask_np]))
                laplacian_var = float(np.var(tile_laplacian[mask_np]))

                conf_val = (
                    float(confs_tensor[idx].item())
                    if confs_tensor is not None and idx < len(confs_tensor)
                    else 0.88
                )
                conf_val = float(np.clip(conf_val, 0.65, 0.99))

                # 1. Reject/classify street intersections, asphalt corridors & crosswalks as ROAD (never BUILDING)
                is_crosswalk = (sat_mean < 32.0) and (laplacian_var > 600.0)
                is_elongated = (aspect_ratio > 3.2) or (isoperimetric > 26.0)
                is_large_asphalt = (area_sqm > 450.0) and (sat_mean < 25.0) and (55.0 <= gray_mean <= 135.0) and (rectangularity < 0.78)

                if is_crosswalk or is_elongated or is_large_asphalt:
                    if area_sqm >= 60.0:
                        target_sub = road_mask[y : y + actual_h, x : x + actual_w]
                        target_sub[mask_np] = 1
                    else:
                        continue
                # 2. Distinct rooftop structures -> BUILDING
                elif 40.0 <= area_sqm <= 1800.0 and rectangularity >= 0.72:
                    target_sub = building_mask[y : y + actual_h, x : x + actual_w]
                    target_sub[mask_np] = 1
                # 3. Larger enclosed yard/lot boundaries -> PARCEL
                elif 120.0 <= area_sqm <= 10000.0:
                    target_sub = parcel_mask[y : y + actual_h, x : x + actual_w]
                    target_sub[mask_np] = 1
                else:
                    continue

                conf_sub = confidence_map[y : y + actual_h, x : x + actual_w]
                conf_sub[mask_np] = np.maximum(conf_sub[mask_np], conf_val)

    class_mask = np.zeros((h, w), dtype=np.uint8)
    class_mask[parcel_mask > 0] = 1
    class_mask[road_mask > 0] = 3
    class_mask[building_mask > 0] = 2

    return class_mask, confidence_map


def _run_custom_deeplab(rgb_uint8: np.ndarray, model, device):
    """
    Runs batched 512x512 sliding-window inference using custom trained DeepLabV3Plus weights.
    """
    new_h, new_w, _ = rgb_uint8.shape
    tile_size = 512
    overlap = 64
    stride = tile_size - overlap

    prob_accum = np.zeros((4, new_h, new_w), dtype=np.float32)
    weight_accum = np.zeros((new_h, new_w), dtype=np.float32)

    w1d = np.bartlett(tile_size).astype(np.float32)
    w2d = np.outer(w1d, w1d) + 1e-4

    y_coords = list(range(0, max(1, new_h - tile_size + 1), stride))
    if not y_coords or y_coords[-1] + tile_size < new_h:
        y_coords.append(max(0, new_h - tile_size))

    x_coords = list(range(0, max(1, new_w - tile_size + 1), stride))
    if not x_coords or x_coords[-1] + tile_size < new_w:
        x_coords.append(max(0, new_w - tile_size))

    tile_specs = []
    for y in y_coords:
        for x in x_coords:
            actual_h = min(tile_size, new_h - y)
            actual_w = min(tile_size, new_w - x)
            patch = rgb_uint8[y : y + actual_h, x : x + actual_w]

            pad_h = tile_size - actual_h
            pad_w = tile_size - actual_w
            if pad_h > 0 or pad_w > 0:
                patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

            tile_specs.append((y, x, actual_h, actual_w, patch))

    print(
        f"[AI Pipeline] Step 2/3: Running DeepLabV3+ segmentation ({len(tile_specs)} tiles on {new_w}x{new_h}, batch_size={INFERENCE_BATCH_SIZE})...",
        flush=True,
    )

    with torch.inference_mode():
        for start_idx in range(0, len(tile_specs), INFERENCE_BATCH_SIZE):
            batch = tile_specs[start_idx : start_idx + INFERENCE_BATCH_SIZE]
            batch_tensors = []

            for _, _, _, _, patch_rgb in batch:
                patch_chw = np.transpose(patch_rgb.astype(np.float32) / 255.0, (2, 0, 1))
                norm_chw = (patch_chw - IMAGENET_MEAN) / IMAGENET_STD
                batch_tensors.append(norm_chw)

            input_tensor = torch.from_numpy(np.stack(batch_tensors, axis=0)).to(device)
            logits = model(input_tensor)
            probs_batch = torch.softmax(logits, dim=1).cpu().numpy()

            for idx_in_batch, (y, x, actual_h, actual_w, _) in enumerate(batch):
                probs = probs_batch[idx_in_batch][:, :actual_h, :actual_w]
                w_window = w2d[:actual_h, :actual_w]

                prob_accum[:, y : y + actual_h, x : x + actual_w] += probs * w_window
                weight_accum[y : y + actual_h, x : x + actual_w] += w_window

    prob_accum /= np.maximum(weight_accum, 1e-6)
    class_mask = np.argmax(prob_accum, axis=0).astype(np.uint8)
    confidence_map = np.max(prob_accum, axis=0).astype(np.float32)
    return class_mask, confidence_map


def run_orthophoto_inference(survey_doc: dict):
    """
    Performs fast raster resampling (max_inference_dim=2048), web preview generation,
    and either custom DeepLabV3+ inference or SAM 2.1 Tiny zero-shot segmentation.
    Updates bounds & preview_url in MongoDB and returns:
    (class_mask, confidence_map, scaled_transform, src_crs, bounds, preview_url).
    """
    t0 = time.perf_counter()
    survey_id = str(survey_doc["_id"])
    ortho_path = Path(settings.MEDIA_ROOT) / survey_doc["orthophoto_path"]
    if not ortho_path.exists():
        raise FileNotFoundError(f"Orthophoto not found at {ortho_path}")

    model, device = model_loader.get_segmentation_model()
    db = get_db()

    with rasterio.open(ortho_path) as src:
        orig_w, orig_h = src.width, src.height
        src_crs = src.crs
        orig_transform = src.transform

        print(f"[AI Pipeline] Step 1/3: Resampling raster ({orig_w}x{orig_h}) for survey {survey_id}...", flush=True)

        center_lat = 20.0
        try:
            min_x, min_y, max_x, max_y = rasterio.warp.transform_bounds(
                src_crs, "EPSG:4326", *src.bounds, densify_pts=21
            )
            bounds = [[float(min_y), float(min_x)], [float(max_y), float(max_x)]]
            center_lat = 0.5 * (min_y + max_y)
        except Exception as e:
            logger.warning(f"Could not transform bounds to EPSG:4326 ({e}). Using raw bounds.")
            b = src.bounds
            bounds = [[float(b.bottom), float(b.left)], [float(b.top), float(b.right)]]

        if max(orig_w, orig_h) > MAX_INFERENCE_DIM:
            scale = MAX_INFERENCE_DIM / float(max(orig_w, orig_h))
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            scaled_transform = orig_transform * orig_transform.scale(orig_w / float(new_w), orig_h / float(new_h))
        else:
            new_w, new_h = orig_w, orig_h
            scaled_transform = orig_transform

        read_indices = [1, 2, 3] if src.count >= 3 else [1]
        resampled_raw = src.read(
            indexes=read_indices,
            out_shape=(len(read_indices), new_h, new_w),
            resampling=rasterio.enums.Resampling.bilinear,
        )

    rgb_uint8 = _normalize_rgb_uint8(resampled_raw)

    preview_url = ""
    try:
        preview_bytes = generate_web_preview_from_rgb(rgb_uint8)
        previews_dir = Path(settings.MEDIA_ROOT) / "surveys" / "previews"
        previews_dir.mkdir(parents=True, exist_ok=True)
        preview_filename = f"{survey_id}_preview.png"
        (previews_dir / preview_filename).write_bytes(preview_bytes)
        preview_url = f"{settings.MEDIA_URL}surveys/previews/{preview_filename}"
    except Exception as e:
        logger.warning(f"Failed to generate preview image: {e}")

    db.surveys.update_one(
        {"_id": survey_id},
        {"$set": {"bounds": bounds, "preview_url": preview_url}},
    )

    if model_loader.HAS_CUSTOM_WEIGHTS:
        class_mask, confidence_map = _run_custom_deeplab(rgb_uint8, model, device)
    else:
        gsd_m = _estimate_gsd_meters(scaled_transform, src_crs, center_lat)
        class_mask, confidence_map = _run_sam_zeroshot(rgb_uint8, gsd_m)

    elapsed = time.perf_counter() - t0
    print(f"[AI Pipeline] Segmentation finished in {elapsed:.2f}s.", flush=True)

    return class_mask, confidence_map, scaled_transform, src_crs, bounds, preview_url
