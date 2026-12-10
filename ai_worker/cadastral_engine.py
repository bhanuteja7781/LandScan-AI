"""
Purpose-Built Cadastral Feature Extraction Engine (`ai_worker/cadastral_engine.py`).
Pipeline:
  1. Strict Nodata Removal + 4px erosion -> `valid_boundary_poly` & transparent RGBA PNG overlay.
  2. Stage A: Tiled sliding-window (512x512, 25% overlap) Domain Aerial Segmentation
     (custom fine-tuned checkpoint OR pretrained SegFormer-B2 aerial/urban backbone + radiometric cues).
  3. Stage B: Prompted SAM 2.1 edge refinement (bounding boxes + center points from Stage A).
  4. Stage C: CAD orthogonal building regularization (`#BLD-0001`).
  5. Stage D: Topological Land Plot / Parcel subdivision (`valid_boundary_poly - (buildings | roads)` -> `#PLT-0001`).
"""

import base64
import io
import logging
import math
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pyproj
import rasterio
import rasterio.enums
import rasterio.features
import rasterio.warp
import shapely
import shapely.geometry
import torch
from PIL import Image
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree

logger = logging.getLogger("landscan_cadastral_engine")

MAX_RASTER_DIM = 3072
TILE_SIZE = 512
TILE_STRIDE = 384  # 25% overlap (128px)
MIN_BUILDING_AREA_SQM = 35.0
MIN_ROAD_AREA_SQM = 40.0
MIN_PARCEL_AREA_SQM = 80.0

# ADE20K class indices mapped to cadastral targets for default SegFormer-B2 backbone
ADE_BUILDING_IDS = {1, 25, 48, 84, 104}  # building, house, skyscraper, hovel, tent
ADE_ROAD_IDS = {6, 11, 52, 54}           # road, sidewalk, path, runway

_ENGINE_LOCK = threading.Lock()
_SEMANTIC_MODEL = None
_SEMANTIC_PROCESSOR = None
_SEMANTIC_KIND = None  # "custom_smp" | "segformer" | None
_SAM_MODEL = None


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_semantic_model():
    """
    Loads custom fine-tuned weights (CUSTOM_CADASTRAL_WEIGHTS) if provided,
    otherwise loads pretrained Hugging Face SegFormer-B2 aerial/urban backbone.
    """
    global _SEMANTIC_MODEL, _SEMANTIC_PROCESSOR, _SEMANTIC_KIND
    if _SEMANTIC_MODEL is not None:
        return _SEMANTIC_MODEL, _SEMANTIC_PROCESSOR, _SEMANTIC_KIND

    with _ENGINE_LOCK:
        if _SEMANTIC_MODEL is not None:
            return _SEMANTIC_MODEL, _SEMANTIC_PROCESSOR, _SEMANTIC_KIND

        device = _get_device()
        custom_ref = os.environ.get("CUSTOM_CADASTRAL_WEIGHTS", "").strip()

        if custom_ref:
            try:
                local_path = Path(custom_ref)
                if not local_path.exists() and "/" in custom_ref:
                    from huggingface_hub import hf_hub_download

                    local_path = Path(hf_hub_download(repo_id=custom_ref, filename="landscan_cadastral_best.pt"))

                if local_path.exists():
                    import segmentation_models_pytorch as smp

                    ckpt = torch.load(local_path, map_location=device, weights_only=False)
                    encoder_name = ckpt.get("encoder_name", "resnet34") if isinstance(ckpt, dict) else "resnet34"
                    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

                    model = smp.UnetPlusPlus(encoder_name=encoder_name, encoder_weights=None, in_channels=3, classes=4)
                    model.load_state_dict(state_dict)
                    model.to(device).eval()
                    _SEMANTIC_MODEL = model
                    _SEMANTIC_KIND = "custom_smp"
                    logger.info(f"Loaded custom fine-tuned cadastral model ({encoder_name}) from {local_path}")
                    return _SEMANTIC_MODEL, _SEMANTIC_PROCESSOR, _SEMANTIC_KIND
            except Exception as exc:
                logger.warning(f"Failed loading CUSTOM_CADASTRAL_WEIGHTS={custom_ref}: {exc}. Falling back to SegFormer.")

        # Default out-of-the-box aerial/urban semantic backbone
        try:
            from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

            model_id = os.environ.get("DEFAULT_AERIAL_MODEL", "nvidia/segformer-b2-finetuned-ade-512-512")
            logger.info(f"Loading pretrained semantic backbone: {model_id} on {device}")
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForSemanticSegmentation.from_pretrained(model_id).to(device).eval()
            _SEMANTIC_MODEL = model
            _SEMANTIC_PROCESSOR = processor
            _SEMANTIC_KIND = "segformer"
        except Exception as exc:
            logger.warning(f"Could not load SegFormer ({exc}); using radiometric-morphological fallback.")
            _SEMANTIC_MODEL = "radiometric"
            _SEMANTIC_KIND = "radiometric"

        return _SEMANTIC_MODEL, _SEMANTIC_PROCESSOR, _SEMANTIC_KIND


def get_sam_model():
    global _SAM_MODEL
    if _SAM_MODEL is not None:
        return _SAM_MODEL
    with _ENGINE_LOCK:
        if _SAM_MODEL is not None:
            return _SAM_MODEL
        from ultralytics import SAM

        sam_path = Path("weights/sam2.1_t.pt")
        _SAM_MODEL = SAM(str(sam_path) if sam_path.exists() else "sam2.1_t.pt")
        return _SAM_MODEL


def normalize_rgb_uint8(chw_array: np.ndarray) -> np.ndarray:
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
            band = np.clip((band - p2) / max(1e-5, p98 - p2) * 255.0, 0, 255)
        else:
            band = np.clip(band, 0, 255)
        out[:, :, c] = band.astype(np.uint8)
    return out


def extract_valid_mask_and_boundary(dataset_mask_arr: np.ndarray, rgb_uint8: np.ndarray, transform, src_crs):
    """
    Strict Nodata Removal:
      1. Combines rasterio dataset_mask() with border-connected near-black padding (R<15 & G<15 & B<15)
         detected via flood-fill from image edges.
      2. Erodes the valid pixel mask by 4px to eliminate border fringe artifacts.
      3. Builds `valid_boundary_poly` in EPSG:4326.
    """
    h, w, _ = rgb_uint8.shape
    valid_mask = (dataset_mask_arr > 0) if dataset_mask_arr is not None else np.ones((h, w), dtype=bool)

    near_black = ((rgb_uint8[:, :, 0] < 25) & (rgb_uint8[:, :, 1] < 25) & (rgb_uint8[:, :, 2] < 25)).astype(np.uint8)
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    border_seeds = []
    for offset in (0, 4):
        for x in range(0, w, max(1, w // 64)):
            if near_black[offset, x]:
                border_seeds.append((x, offset))
            if near_black[h - 1 - offset, x]:
                border_seeds.append((x, h - 1 - offset))
        for y in range(0, h, max(1, h // 64)):
            if near_black[y, offset]:
                border_seeds.append((offset, y))
            if near_black[y, w - 1 - offset]:
                border_seeds.append((w - 1 - offset, y))

    work = near_black.copy()
    for sx, sy in border_seeds:
        if work[sy, sx] == 1:
            cv2.floodFill(work, flood_mask, (sx, sy), 2)

    border_padding = (work == 2)
    valid_mask = valid_mask & (~border_padding)

    # Erode by 4px so edge artifacts are never traced
    eroded_u8 = cv2.erode(valid_mask.astype(np.uint8), np.ones((9, 9), dtype=np.uint8), iterations=1)
    if np.count_nonzero(eroded_u8) > 100:
        valid_mask = eroded_u8 > 0

    # Build EPSG:4326 valid_boundary_poly
    src_crs_str = str(src_crs).upper() if src_crs else ""
    if src_crs and src_crs_str not in ("EPSG:4326", "4326", "+PROJ=LONGLAT +DATUM=WGS84 +NO_DEFS"):
        to_4326 = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True).transform
        reproject = lambda g: shapely_transform(to_4326, g)
    else:
        reproject = lambda g: g

    polys_4326 = []
    for geom_dict, val in rasterio.features.shapes(valid_mask.astype(np.uint8), mask=valid_mask.astype(np.uint8), transform=transform):
        if int(val) != 1:
            continue
        shp = shapely.make_valid(reproject(shapely.geometry.shape(geom_dict))).buffer(0)
        if isinstance(shp, shapely.geometry.MultiPolygon):
            polys_4326.extend(list(shp.geoms))
        elif isinstance(shp, shapely.geometry.Polygon):
            polys_4326.append(shp)

    if polys_4326:
        valid_boundary_poly = max(polys_4326, key=lambda p: p.area).simplify(0.000005, preserve_topology=True)
    else:
        valid_boundary_poly = None

    return valid_mask, valid_boundary_poly


def encode_rgba_preview_data_url(rgb_uint8: np.ndarray, valid_mask: np.ndarray) -> str:
    """
    Exports the web map overlay as a 4-channel transparent RGBA PNG (alpha=0 outside valid_mask).
    """
    alpha = np.where(valid_mask, 255, 0).astype(np.uint8)
    rgba = np.dstack([rgb_uint8, alpha])
    img = Image.fromarray(rgba, mode="RGBA")
    img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _estimate_gsd_meters(scaled_transform, src_crs, center_lat: float) -> float:
    px_size = 0.5 * (abs(float(scaled_transform.a)) + abs(float(scaled_transform.e)))
    is_geo = bool(getattr(src_crs, "is_geographic", False)) if src_crs is not None else (px_size < 0.005)
    if is_geo:
        return max(0.02, px_size * 111320.0 * max(0.2, math.cos(math.radians(center_lat))))
    return max(0.02, px_size)


def _radiometric_building_road_cues(tile_rgb: np.ndarray):
    gray = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2HSV)
    r, g, b = tile_rgb[:, :, 0].astype(np.int16), tile_rgb[:, :, 1].astype(np.int16), tile_rgb[:, :, 2].astype(np.int16)

    asphalt = ((gray >= 40) & (gray <= 108) & (hsv[:, :, 1] < 24)).astype(np.uint8)
    road_cue = cv2.morphologyEx(asphalt, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(np.float32)

    bright_roof = (gray > 175) & (hsv[:, :, 1] < 55)
    terracotta = (r - g > 22) & (r - b > 32)
    bldg_raw = (bright_roof | terracotta).astype(np.uint8)
    bldg_cue = cv2.morphologyEx(bldg_raw, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(np.float32)
    # Reject vegetation (ExG = 2G - R - B > 14) and bare dirt/gravel from Stage A building probs
    exg = 2.0 * tile_rgb[:, :, 1].astype(np.float32) - tile_rgb[:, :, 0].astype(np.float32) - tile_rgb[:, :, 2].astype(np.float32)
    veg_mask = exg > 14.0
    bldg_cue[veg_mask] = 0.0
    road_cue[veg_mask] = 0.0
    return bldg_cue, road_cue


def run_stage_a_tiled_segmentation(rgb_uint8: np.ndarray, valid_mask: np.ndarray):
    """
    Stage A: Tiled sliding-window (512x512, 25% overlap) aerial semantic segmentation.
    Returns (building_prob_map, road_prob_map) of shape (H, W) float32.
    """
    model, processor, kind = get_semantic_model()
    device = _get_device()
    h, w, _ = rgb_uint8.shape

    bldg_accum = np.zeros((h, w), dtype=np.float32)
    road_accum = np.zeros((h, w), dtype=np.float32)
    w_accum = np.zeros((h, w), dtype=np.float32)

    w1d = np.bartlett(TILE_SIZE).astype(np.float32)
    w2d = np.outer(w1d, w1d) + 1e-4

    y_coords = list(range(0, max(1, h - TILE_SIZE + 1), TILE_STRIDE))
    if not y_coords or y_coords[-1] + TILE_SIZE < h:
        y_coords.append(max(0, h - TILE_SIZE))
    x_coords = list(range(0, max(1, w - TILE_SIZE + 1), TILE_STRIDE))
    if not x_coords or x_coords[-1] + TILE_SIZE < w:
        x_coords.append(max(0, w - TILE_SIZE))

    imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    imagenet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    with torch.inference_mode():
        for y in y_coords:
            for x in x_coords:
                actual_h = min(TILE_SIZE, h - y)
                actual_w = min(TILE_SIZE, w - x)
                if not np.any(valid_mask[y : y + actual_h, x : x + actual_w]):
                    continue

                patch = rgb_uint8[y : y + actual_h, x : x + actual_w]
                if actual_h < TILE_SIZE or actual_w < TILE_SIZE:
                    patch = np.pad(patch, ((0, TILE_SIZE - actual_h), (0, TILE_SIZE - actual_w), (0, 0)), mode="reflect")

                if kind == "custom_smp":
                    chw = np.transpose(patch.astype(np.float32) / 255.0, (2, 0, 1))
                    norm = (chw - imagenet_mean) / imagenet_std
                    tensor = torch.from_numpy(norm).unsqueeze(0).to(device)
                    probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
                    bldg_tile = probs[1]
                    road_tile = probs[2]
                elif kind == "segformer":
                    inputs = processor(images=Image.fromarray(patch), return_tensors="pt").to(device)
                    logits = model(**inputs).logits
                    up_logits = torch.nn.functional.interpolate(logits, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False)
                    probs = torch.softmax(up_logits, dim=1)[0].cpu().numpy()
                    bldg_sem = np.sum(probs[list(ADE_BUILDING_IDS)], axis=0)
                    road_sem = np.sum(probs[list(ADE_ROAD_IDS)], axis=0)
                    bldg_rad, road_rad = _radiometric_building_road_cues(patch)
                    bldg_tile = np.clip(np.maximum(bldg_sem, 0.55 * bldg_rad) + 0.25 * bldg_sem, 0.0, 1.0)
                    road_tile = np.clip(0.55 * road_sem + 0.45 * road_rad, 0.0, 1.0)
                else:
                    bldg_tile, road_tile = _radiometric_building_road_cues(patch)

                bldg_sub = bldg_tile[:actual_h, :actual_w]
                road_sub = road_tile[:actual_h, :actual_w]
                win = w2d[:actual_h, :actual_w]

                bldg_accum[y : y + actual_h, x : x + actual_w] += bldg_sub * win
                road_accum[y : y + actual_h, x : x + actual_w] += road_sub * win
                w_accum[y : y + actual_h, x : x + actual_w] += win

    w_safe = np.maximum(w_accum, 1e-6)
    bldg_prob = (bldg_accum / w_safe) * valid_mask.astype(np.float32)
    road_prob = (road_accum / w_safe) * valid_mask.astype(np.float32)
    return bldg_prob, road_prob


def run_stage_b_sam_refinement(rgb_uint8: np.ndarray, bldg_prob: np.ndarray, valid_mask: np.ndarray, gsd_m: float):
    """
    Stage B: Prompted SAM 2.1 edge refinement on connected components of `bldg_prob > 0.45`.
    Returns list of (pixel_mask_crop, x0, y0, confidence) for each refined building.
    """
    binary = ((bldg_prob > 0.45) & valid_mask).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    sq_m_per_px = gsd_m * gsd_m
    h, w, _ = rgb_uint8.shape
    sam_model = None
    try:
        sam_model = get_sam_model()
    except Exception as exc:
        logger.warning(f"SAM 2.1 unavailable for prompted refinement ({exc}); using Stage A masks directly.")

    refined = []
    for lbl in range(1, num_labels):
        px_area = int(stats[lbl, cv2.CC_STAT_AREA])
        area_sqm = px_area * sq_m_per_px
        if area_sqm < MIN_BUILDING_AREA_SQM or area_sqm > 15000.0:
            continue

        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        comp_mask = labels == lbl
        sem_conf = float(np.mean(bldg_prob[comp_mask]))

        pad = max(24, int(0.25 * max(bw, bh)))
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
        crop_rgb = rgb_uint8[y0:y1, x0:x1]

        refined_crop = comp_mask[y0:y1, x0:x1]
        sam_iou = sem_conf

        if sam_model is not None:
            try:
                rel_box = [bx - x0, by - y0, bx + bw - x0, by + bh - y0]
                rel_pt = [[cx - x0, cy - y0]]
                res = sam_model.predict(
                    crop_rgb,
                    bboxes=[rel_box],
                    points=rel_pt,
                    labels=[1],
                    verbose=False,
                )
                if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                    sam_m = res[0].masks.data[0].cpu().numpy() > 0.5
                    if sam_m.shape != crop_rgb.shape[:2]:
                        sam_m = cv2.resize(sam_m.astype(np.uint8), (crop_rgb.shape[1], crop_rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    if np.count_nonzero(sam_m) >= 0.4 * np.count_nonzero(refined_crop):
                        refined_crop = sam_m & valid_mask[y0:y1, x0:x1]
                        if res[0].boxes is not None and len(res[0].boxes.conf) > 0:
                            sam_iou = float(res[0].boxes.conf[0].item())
            except Exception:
                pass

        conf = round(float(np.clip(0.5 * sem_conf + 0.5 * sam_iou, 0.55, 0.99)), 3)
        refined.append((refined_crop, x0, y0, conf))

    return refined


def _compute_utm_metrics(poly_4326: shapely.geometry.Polygon, utm_transformers: dict):
    try:
        c = poly_4326.centroid
        zone = max(1, min(60, int(math.floor((c.x + 180.0) / 6.0)) + 1))
        utm_epsg = 32600 + zone if c.y >= 0 else 32700 + zone
        if utm_epsg not in utm_transformers:
            utm_transformers[utm_epsg] = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
            utm_transformers[f"inv_{utm_epsg}"] = pyproj.Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)
        poly_utm = shapely_transform(utm_transformers[utm_epsg].transform, poly_4326)
        return round(float(poly_utm.area), 2), round(float(poly_utm.length), 2), utm_epsg
    except Exception:
        return 0.0, 0.0, None


def regularize_building_polygon(poly_4326: shapely.geometry.Polygon, utm_transformers: dict) -> shapely.geometry.Polygon:
    """
    Stage C: CAD Orthogonal Building Regularization.
    Simplifies in local UTM (~0.3m) and snaps high-rectangularity footprints (>= 0.78)
    to their clean 4-corner `minimum_rotated_rectangle`.
    """
    area_sqm, _, utm_epsg = _compute_utm_metrics(poly_4326, utm_transformers)
    if utm_epsg is None or area_sqm <= 0:
        return poly_4326

    to_utm = utm_transformers[utm_epsg].transform
    to_4326 = utm_transformers[f"inv_{utm_epsg}"].transform

    poly_utm = shapely_transform(to_utm, poly_4326)
    simp_utm = poly_utm.simplify(0.30, preserve_topology=True)
    if simp_utm.is_empty:
        simp_utm = poly_utm

    min_rect = simp_utm.minimum_rotated_rectangle
    if isinstance(min_rect, shapely.geometry.Polygon) and min_rect.area > 0:
        if (simp_utm.area / min_rect.area) >= 0.78:
            simp_utm = min_rect

    out_4326 = shapely_transform(to_4326, simp_utm)
    if not out_4326.is_valid:
        out_4326 = out_4326.buffer(0)
    return out_4326


def process_geotiff_cadastral(tif_path: str | Path, survey_id: str):
    """
    Full end-to-end Cadastral AI pipeline on a GeoTIFF path.
    Returns (bounds, preview_data_url, parcel_docs).
    """
    tif_path = Path(tif_path)
    with rasterio.open(tif_path) as src:
        orig_w, orig_h = src.width, src.height
        src_crs = src.crs
        orig_transform = src.transform

        center_lat = 20.0
        try:
            min_x, min_y, max_x, max_y = rasterio.warp.transform_bounds(src_crs, "EPSG:4326", *src.bounds, densify_pts=21)
            bounds = [[float(min_y), float(min_x)], [float(max_y), float(max_x)]]
            center_lat = 0.5 * (min_y + max_y)
        except Exception:
            b = src.bounds
            bounds = [[float(b.bottom), float(b.left)], [float(b.top), float(b.right)]]

        if max(orig_w, orig_h) > MAX_RASTER_DIM:
            scale = MAX_RASTER_DIM / float(max(orig_w, orig_h))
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
        ds_mask = src.read_masks(1, out_shape=(new_h, new_w))

    rgb_uint8 = normalize_rgb_uint8(resampled_raw)
    valid_mask, valid_boundary_poly = extract_valid_mask_and_boundary(ds_mask, rgb_uint8, scaled_transform, src_crs)
    preview_data_url = encode_rgba_preview_data_url(rgb_uint8, valid_mask)
    gsd_m = _estimate_gsd_meters(scaled_transform, src_crs, center_lat)

    # Stage A + B: If custom fine-tuned model is active, use Stage A -> prompted SAM 2.1.
    # In out-of-the-box nadir mode, combine Stage A with SAM 2.1 nadir isolation inside valid_mask
    # so pitched/shingled/flat roofs are never missed when ADE20K street-level scores are low.
    _, _, sem_kind = get_semantic_model()
    bldg_prob, road_prob = run_stage_a_tiled_segmentation(rgb_uint8, valid_mask)
    refined_buildings = run_stage_b_sam_refinement(rgb_uint8, bldg_prob, valid_mask, gsd_m)

    if sem_kind != "custom_smp" and len(refined_buildings) < 5:
        try:
            sam_model = get_sam_model()
            nadir_tile = 1024
            sq_m_per_px = gsd_m * gsd_m
            for ty in range(0, new_h, nadir_tile):
                for tx in range(0, new_w, nadir_tile):
                    ah, aw = min(nadir_tile, new_h - ty), min(nadir_tile, new_w - tx)
                    vm_sub = valid_mask[ty : ty + ah, tx : tx + aw]
                    if np.mean(vm_sub) < 0.05:
                        continue
                    t_rgb = rgb_uint8[ty : ty + ah, tx : tx + aw]
                    res = sam_model.predict(t_rgb, verbose=False)
                    if not res or res[0].masks is None:
                        continue
                    t_gray = cv2.cvtColor(t_rgb, cv2.COLOR_RGB2GRAY)
                    t_hsv = cv2.cvtColor(t_rgb, cv2.COLOR_RGB2HSV)
                    t_lap = cv2.Laplacian(t_gray, cv2.CV_32F)
                    t_exg = 2.0 * t_rgb[:, :, 1].astype(np.float32) - t_rgb[:, :, 0].astype(np.float32) - t_rgb[:, :, 2].astype(np.float32)
                    m_data = res[0].masks.data
                    c_data = res[0].boxes.conf if res[0].boxes is not None else None
                    for i in range(m_data.shape[0]):
                        m_np = (m_data[i].cpu().numpy() > 0.5)
                        if m_np.shape != (ah, aw):
                            m_np = cv2.resize(m_np.astype(np.uint8), (aw, ah), interpolation=cv2.INTER_NEAREST) > 0
                        m_np = m_np & vm_sub
                        px_a = int(np.count_nonzero(m_np))
                        a_sqm = px_a * sq_m_per_px
                        if a_sqm < MIN_BUILDING_AREA_SQM or a_sqm > 15000.0:
                            continue
                        # Reject green vegetation / lawn strips and bare soil/gravel
                        exg_mean = float(np.mean(t_exg[m_np]))
                        if exg_mean > 12.0:
                            continue
                        cnts, _ = cv2.findContours(m_np.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not cnts:
                            continue
                        pts = max(cnts, key=cv2.contourArea).reshape(-1, 2)
                        if len(pts) < 4:
                            continue
                        sp = shapely.geometry.Polygon(pts).buffer(0)
                        if sp.is_empty or sp.area <= 0:
                            continue
                        mr = sp.minimum_rotated_rectangle
                        rect = float(sp.area) / max(1e-6, float(mr.area))
                        mr_coords = list(mr.exterior.coords)
                        if len(mr_coords) >= 4:
                            s1 = math.hypot(mr_coords[1][0] - mr_coords[0][0], mr_coords[1][1] - mr_coords[0][1])
                            s2 = math.hypot(mr_coords[2][0] - mr_coords[1][0], mr_coords[2][1] - mr_coords[1][1])
                            aspect = max(s1, s2) / max(1e-6, min(s1, s2))
                        else:
                            aspect = 1.0
                        g_mean = float(np.mean(t_gray[m_np]))
                        s_mean = float(np.mean(t_hsv[:, :, 1][m_np]))
                        l_var = float(np.var(t_lap[m_np]))
                        is_road_like = (
                            (s_mean < 28.0 and l_var > 600.0)
                            or (aspect > 3.5)
                            or (a_sqm > 450.0 and s_mean < 22.0 and 40.0 <= g_mean <= 108.0 and rect < 0.72)
                        )
                        is_roof_tone = (g_mean > 115.0) or (s_mean >= 28.0 and g_mean > 85.0)
                        if not is_road_like and rect >= 0.45 and is_roof_tone:
                            cf = float(c_data[i].item()) if c_data is not None and i < len(c_data) else 0.88
                            refined_buildings.append((m_np, tx, ty, round(float(np.clip(cf, 0.60, 0.99)), 3)))
        except Exception as exc:
            logger.warning(f"Nadir SAM fallback failed: {exc}")

    src_crs_str = str(src_crs).upper() if src_crs else ""
    if src_crs and src_crs_str not in ("EPSG:4326", "4326", "+PROJ=LONGLAT +DATUM=WGS84 +NO_DEFS"):
        to_4326 = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True).transform
        reproject = lambda g: shapely_transform(to_4326, g)
    else:
        reproject = lambda g: g

    utm_transformers = {}
    building_entries = []
    for crop_mask, x0, y0, conf in refined_buildings:
        sub_transform = scaled_transform * rasterio.Affine.translation(x0, y0)
        for geom_dict, val in rasterio.features.shapes(crop_mask.astype(np.uint8), mask=crop_mask.astype(np.uint8), transform=sub_transform):
            if int(val) != 1:
                continue
            shp = shapely.make_valid(reproject(shapely.geometry.shape(geom_dict))).buffer(0)
            polys = list(shp.geoms) if isinstance(shp, shapely.geometry.MultiPolygon) else ([shp] if isinstance(shp, shapely.geometry.Polygon) else [])
            for p in polys:
                p_reg = regularize_building_polygon(p, utm_transformers)
                if not isinstance(p_reg, shapely.geometry.Polygon) or p_reg.is_empty:
                    continue
                area_sqm, perim_m, _ = _compute_utm_metrics(p_reg, utm_transformers)
                if area_sqm >= MIN_BUILDING_AREA_SQM:
                    building_entries.append((p_reg, area_sqm, perim_m, conf))

    # Extract clean Road polygons from road_prob > 0.52, subtracting detected buildings
    road_entries = []
    bldg_union_geom = shapely.unary_union([b[0] for b in building_entries]).buffer(0) if building_entries else None
    road_bin = ((road_prob > 0.52) & valid_mask).astype(np.uint8)
    road_bin = cv2.morphologyEx(road_bin, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    road_bin = cv2.morphologyEx(road_bin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    for geom_dict, val in rasterio.features.shapes(road_bin, mask=road_bin, transform=scaled_transform):
        if int(val) != 1:
            continue
        shp = shapely.make_valid(reproject(shapely.geometry.shape(geom_dict))).buffer(0)
        if bldg_union_geom is not None and not bldg_union_geom.is_empty:
            shp = shp.difference(bldg_union_geom)
        shp = shp.simplify(0.00002, preserve_topology=True)
        polys = list(shp.geoms) if isinstance(shp, shapely.geometry.MultiPolygon) else ([shp] if isinstance(shp, shapely.geometry.Polygon) else [])
        for p in polys:
            area_sqm, perim_m, _ = _compute_utm_metrics(p, utm_transformers)
            if area_sqm >= MIN_ROAD_AREA_SQM:
                road_entries.append((p, area_sqm, perim_m, 0.85))

    # Stage D: Topological Land Plot / Parcel Subdivision
    parcel_entries = []
    if valid_boundary_poly is not None and not valid_boundary_poly.is_empty:
        occupied = []
        occupied.extend([b[0] for b in building_entries])
        occupied.extend([r[0] for r in road_entries])
        if occupied:
            occ_union = shapely.unary_union(occupied).buffer(0)
            remaining = valid_boundary_poly.difference(occ_union)
        else:
            remaining = valid_boundary_poly

        rem_polys = list(remaining.geoms) if isinstance(remaining, shapely.geometry.MultiPolygon) else ([remaining] if isinstance(remaining, shapely.geometry.Polygon) else [])
        for p in rem_polys:
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_empty or not isinstance(p, shapely.geometry.Polygon):
                continue
            p_clean = p.simplify(0.000008, preserve_topology=True)
            if not p_clean.is_valid or p_clean.is_empty:
                continue
            area_sqm, perim_m, _ = _compute_utm_metrics(p_clean, utm_transformers)
            if area_sqm >= MIN_PARCEL_AREA_SQM:
                parcel_entries.append((p_clean, area_sqm, perim_m, 0.90))

    # Build MongoDB GeoJSON documents
    now_utc = datetime.now(timezone.utc)
    parcel_docs = []

    for idx, (poly, area_sqm, perim_m, conf) in enumerate(building_entries, 1):
        parcel_docs.append({
            "_id": str(uuid.uuid4()),
            "survey_id": survey_id,
            "parcel_code": f"BLD-{idx:04d}",
            "feature_type": "BUILDING",
            "geometry": shapely.geometry.mapping(poly),
            "area_sqm": area_sqm,
            "perimeter_m": perim_m,
            "confidence_score": conf,
            "has_topology_error": False,
            "is_verified": False,
            "updated_at": now_utc,
        })

    for idx, (poly, area_sqm, perim_m, conf) in enumerate(road_entries, 1):
        parcel_docs.append({
            "_id": str(uuid.uuid4()),
            "survey_id": survey_id,
            "parcel_code": f"RD-{idx:04d}",
            "feature_type": "ROAD",
            "geometry": shapely.geometry.mapping(poly),
            "area_sqm": area_sqm,
            "perimeter_m": perim_m,
            "confidence_score": conf,
            "has_topology_error": False,
            "is_verified": False,
            "updated_at": now_utc,
        })

    for idx, (poly, area_sqm, perim_m, conf) in enumerate(parcel_entries, 1):
        parcel_docs.append({
            "_id": str(uuid.uuid4()),
            "survey_id": survey_id,
            "parcel_code": f"PLT-{idx:04d}",
            "feature_type": "PARCEL",
            "geometry": shapely.geometry.mapping(poly),
            "area_sqm": area_sqm,
            "perimeter_m": perim_m,
            "confidence_score": conf,
            "has_topology_error": False,
            "is_verified": False,
            "updated_at": now_utc,
        })

    return bounds, preview_data_url, parcel_docs
