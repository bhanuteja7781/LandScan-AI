"""
Self-contained FastAPI AI Inference Worker for Hugging Face Spaces (Port 7860).
Runs SAM 2.1 Tiny zero-shot segmentation, spectral crosswalk/road filtering,
architectural corner regularization, and Voronoi non-overlapping parcel generation,
then writes GeoJSON documents directly to MongoDB Atlas.
"""

import base64
import io
import logging
import math
import os
import tempfile
import threading
import time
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
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image
from pymongo import MongoClient
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("landscan_hf_worker")

app = FastAPI(title="LandScan AI Worker", version="1.0.0")

MAX_INFERENCE_DIM = 2048
MAX_POLYGONS_PER_SURVEY = 150
MAX_POLYGON_VERTICES = 120
MIN_AREA_SQM = 30.0

CLASS_MAPPING = {
    1: ("PARCEL", "PRC"),
    2: ("BUILDING", "BLD"),
    3: ("ROAD", "RD"),
}

_LOCK = threading.Lock()
_SAM_MODEL = None
_MONGO_CLIENT = None


def get_db():
    global _MONGO_CLIENT
    uri = os.environ.get("MONGODB_URI", "")
    if not uri:
        raise RuntimeError("MONGODB_URI environment variable is not configured.")
    db_name = os.environ.get("MONGODB_DB_NAME", "landscan_ai")
    if _MONGO_CLIENT is None:
        with _LOCK:
            if _MONGO_CLIENT is None:
                _MONGO_CLIENT = MongoClient(uri, serverSelectionTimeoutMS=5000)
    return _MONGO_CLIENT[db_name]


def get_sam_model():
    global _SAM_MODEL
    if _SAM_MODEL is not None:
        return _SAM_MODEL
    with _LOCK:
        if _SAM_MODEL is not None:
            return _SAM_MODEL
        from ultralytics import SAM

        logger.info("Loading SAM 2.1 Tiny (sam2.1_t.pt)...")
        _SAM_MODEL = SAM("sam2.1_t.pt")
        return _SAM_MODEL


def _normalize_rgb_uint8(chw_array: np.ndarray) -> np.ndarray:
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


def _encode_preview_data_url(rgb_uint8: np.ndarray) -> str:
    img = Image.fromarray(rgb_uint8)
    img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _estimate_gsd_meters(scaled_transform, src_crs, center_lat: float) -> float:
    px_w = abs(float(scaled_transform.a))
    px_h = abs(float(scaled_transform.e))
    px_size = 0.5 * (px_w + px_h)
    crs_str = str(src_crs).upper() if src_crs else ""
    if "4326" in crs_str or "LONGLAT" in crs_str or px_size < 0.01:
        meters_per_deg = 111320.0 * max(0.2, math.cos(math.radians(center_lat)))
        return max(0.02, px_size * meters_per_deg)
    return max(0.02, px_size)


def _run_sam_zeroshot(rgb_uint8: np.ndarray, gsd_m: float):
    sam_model = get_sam_model()
    h, w, _ = rgb_uint8.shape

    tile_size = 1024
    y_coords = list(range(0, h, tile_size))
    x_coords = list(range(0, w, tile_size))

    parcel_mask = np.zeros((h, w), dtype=np.uint8)
    road_mask = np.zeros((h, w), dtype=np.uint8)
    building_mask = np.zeros((h, w), dtype=np.uint8)
    confidence_map = np.full((h, w), 0.85, dtype=np.float32)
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
                if area_sqm < MIN_AREA_SQM:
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
                rectangularity = float(poly.area) / max(1e-6, float(min_rect.area))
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

                is_crosswalk = (sat_mean < 32.0) and (laplacian_var > 600.0)
                is_elongated = (aspect_ratio > 3.2) or (isoperimetric > 26.0)
                is_large_asphalt = (
                    (area_sqm > 450.0)
                    and (sat_mean < 25.0)
                    and (55.0 <= gray_mean <= 135.0)
                    and (rectangularity < 0.78)
                )

                if is_crosswalk or is_elongated or is_large_asphalt:
                    if area_sqm >= 60.0:
                        road_mask[y : y + actual_h, x : x + actual_w][mask_np] = 1
                    else:
                        continue
                elif 40.0 <= area_sqm <= 1800.0 and rectangularity >= 0.72:
                    building_mask[y : y + actual_h, x : x + actual_w][mask_np] = 1
                elif 120.0 <= area_sqm <= 10000.0:
                    parcel_mask[y : y + actual_h, x : x + actual_w][mask_np] = 1
                else:
                    continue

                conf_sub = confidence_map[y : y + actual_h, x : x + actual_w]
                conf_sub[mask_np] = np.maximum(conf_sub[mask_np], conf_val)

    class_mask = np.zeros((h, w), dtype=np.uint8)
    class_mask[parcel_mask > 0] = 1
    class_mask[road_mask > 0] = 3
    class_mask[building_mask > 0] = 2
    return class_mask, confidence_map


def _simplify_to_max_vertices(poly: shapely.geometry.Polygon, max_vertices: int = MAX_POLYGON_VERTICES):
    tol = 0.000008
    current = poly
    for _ in range(5):
        if len(current.exterior.coords) <= max_vertices:
            break
        simplified = current.simplify(tolerance=tol, preserve_topology=True)
        if isinstance(simplified, shapely.geometry.Polygon) and not simplified.is_empty and len(simplified.exterior.coords) >= 4:
            current = simplified
        tol *= 2.0
    return current


def _straighten_collinear_edges(poly: shapely.geometry.Polygon, angle_tol_deg: float = 8.0):
    coords = list(poly.exterior.coords)
    if len(coords) <= 5:
        return poly
    ring = coords[:-1]
    n = len(ring)
    cos_thresh = math.cos(math.radians(180.0 - angle_tol_deg))
    kept = []
    for i in range(n):
        p_prev, p_curr, p_next = ring[(i - 1) % n], ring[i], ring[(i + 1) % n]
        v1x, v1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 == 0 or l2 == 0:
            continue
        if (v1x * v2x + v1y * v2y) / (l1 * l2) > cos_thresh:
            kept.append(p_curr)
    if len(kept) >= 3:
        cand = shapely.geometry.Polygon(kept)
        if cand.is_valid and not cand.is_empty and cand.area > 0:
            return cand
    return poly


def _regularize_polygon(geom: shapely.geometry.Polygon, feature_type: str):
    if feature_type == "BUILDING":
        min_rect = geom.minimum_rotated_rectangle
        if isinstance(min_rect, shapely.geometry.Polygon) and min_rect.area > 0:
            if (geom.area / min_rect.area) >= 0.75:
                return min_rect
        return _simplify_to_max_vertices(geom, max_vertices=40)
    if feature_type == "PARCEL":
        simplified = geom.simplify(tolerance=0.000012, preserve_topology=True)
        if isinstance(simplified, shapely.geometry.Polygon) and not simplified.is_empty and len(simplified.exterior.coords) >= 4:
            return _straighten_collinear_edges(simplified)
        return _simplify_to_max_vertices(geom, max_vertices=60)
    return _simplify_to_max_vertices(geom, max_vertices=MAX_POLYGON_VERTICES)


def _compute_utm_metrics_shapely(poly_4326: shapely.geometry.Polygon, utm_transformers: dict):
    try:
        c = poly_4326.centroid
        zone = max(1, min(60, int(math.floor((c.x + 180.0) / 6.0)) + 1))
        utm_epsg = 32600 + zone if c.y >= 0 else 32700 + zone
        if utm_epsg not in utm_transformers:
            utm_transformers[utm_epsg] = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
        poly_utm = shapely_transform(utm_transformers[utm_epsg].transform, poly_4326)
        return round(float(poly_utm.area), 2), round(float(poly_utm.length), 2)
    except Exception:
        return 0.0, 0.0


def _vectorize_and_save(survey_id: str, class_mask, confidence_map, transform, src_crs, db) -> int:
    db.parcels.delete_many({"survey_id": survey_id})
    sieved_mask = rasterio.features.sieve(class_mask.astype(np.int16), size=64)

    src_crs_str = str(src_crs).upper() if src_crs else ""
    if src_crs and src_crs_str not in ("EPSG:4326", "4326", "+PROJ=LONGLAT +DATUM=WGS84 +NO_DEFS"):
        transformer = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        reproject_func = lambda g: shapely_transform(transformer.transform, g)
    else:
        reproject_func = lambda g: g

    inv_transform = ~transform
    h, w = confidence_map.shape
    utm_transformers = {}
    candidates = []

    for geom_dict, class_val in rasterio.features.shapes(
        sieved_mask, mask=(sieved_mask > 0).astype(np.uint8), transform=transform
    ):
        class_val = int(class_val)
        if class_val not in CLASS_MAPPING:
            continue
        feature_type, code_prefix = CLASS_MAPPING[class_val]
        raw_shape = shapely.geometry.shape(geom_dict)
        if raw_shape.is_empty or raw_shape.area <= 0:
            continue

        try:
            minx, miny, maxx, maxy = raw_shape.bounds
            px1, py1 = inv_transform * (minx, maxy)
            px2, py2 = inv_transform * (maxx, miny)
            x0, x1 = max(0, min(w, int(min(px1, px2)))), max(0, min(w, int(max(px1, px2))))
            y0, y1 = max(0, min(h, int(min(py1, py2)))), max(0, min(h, int(max(py1, py2))))
            mean_conf = float(np.mean(confidence_map[y0:y1, x0:x1])) if (x1 > x0 and y1 > y0) else 0.85
        except Exception:
            mean_conf = 0.85
        mean_conf = round(float(np.clip(mean_conf, 0.50, 0.99)), 3)

        try:
            cleaned = (
                shapely.make_valid(reproject_func(raw_shape))
                .buffer(0)
                .simplify(tolerance=0.000003, preserve_topology=True)
            )
        except Exception:
            continue

        polys = list(cleaned.geoms) if isinstance(cleaned, shapely.geometry.MultiPolygon) else ([cleaned] if isinstance(cleaned, shapely.geometry.Polygon) else [])
        for poly in polys:
            poly = _regularize_polygon(poly, feature_type)
            if not poly.is_valid or poly.is_empty or poly.area <= 0 or len(poly.exterior.coords) < 4:
                continue
            area_sqm, perim_m = _compute_utm_metrics_shapely(poly, utm_transformers)
            if area_sqm >= MIN_AREA_SQM:
                candidates.append(
                    {
                        "feature_type": feature_type,
                        "code_prefix": code_prefix,
                        "poly": poly,
                        "area_sqm": area_sqm,
                        "perimeter_m": perim_m,
                        "confidence_score": mean_conf,
                    }
                )

    building_items = sorted([c for c in candidates if c["feature_type"] == "BUILDING"], key=lambda x: x["area_sqm"], reverse=True)[:65]
    road_items = sorted([c for c in candidates if c["feature_type"] == "ROAD"], key=lambda x: x["area_sqm"], reverse=True)[:20]
    raw_parcel_items = [c for c in candidates if c["feature_type"] == "PARCEL"]

    generated_parcels = []
    if building_items:
        ref_c = building_items[0]["poly"].centroid
        zone = max(1, min(60, int(math.floor((ref_c.x + 180.0) / 6.0)) + 1))
        utm_epsg = 32600 + zone if ref_c.y >= 0 else 32700 + zone
        to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True).transform
        to_4326 = pyproj.Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True).transform

        road_utms = [shapely_transform(to_utm, r["poly"]) for r in road_items]
        road_union = shapely.unary_union(road_utms) if road_utms else None
        bldg_utms = [shapely_transform(to_utm, b["poly"]) for b in building_items]
        bldg_centroids = [b.centroid for b in bldg_utms]

        lot_utms = []
        for b_utm in bldg_utms:
            buf = b_utm.buffer(3.2, join_style=2)
            if road_union is not None and not road_union.is_empty:
                buf = buf.difference(road_union)
            lot_utms.append(buf)

        lot_tree = STRtree(lot_utms)
        clipped_lots = []
        for i, lot_i in enumerate(lot_utms):
            if lot_i.is_empty:
                clipped_lots.append(lot_i)
                continue
            ci = bldg_centroids[i]
            cur = lot_i
            minx, miny, maxx, maxy = cur.bounds
            pad = max(maxx - minx, maxy - miny, 50.0) * 2.0
            for j in lot_tree.query(lot_i):
                if j == i:
                    continue
                cj = bldg_centroids[j]
                dx, dy = cj.x - ci.x, cj.y - ci.y
                dist = math.hypot(dx, dy)
                if dist < 1e-3:
                    continue
                mx, my = 0.5 * (ci.x + cj.x), 0.5 * (ci.y + cj.y)
                nx, ny = dx / dist, dy / dist
                tx, ty = -ny, nx
                half_plane = shapely.geometry.Polygon([
                    (mx + tx * pad, my + ty * pad),
                    (mx - tx * pad, my - ty * pad),
                    (mx - tx * pad - nx * pad, my - ty * pad - ny * pad),
                    (mx + tx * pad - nx * pad, my + ty * pad - ny * pad),
                ])
                cur = cur.intersection(half_plane)
                if cur.is_empty:
                    break
            clipped_lots.append(cur)

        occupied_union = None
        for idx, lot_utm in enumerate(clipped_lots):
            if lot_utm.is_empty:
                continue
            if occupied_union is not None:
                lot_utm = lot_utm.difference(occupied_union)
            if lot_utm.is_empty:
                continue
            if isinstance(lot_utm, shapely.geometry.MultiPolygon):
                c_pt = bldg_centroids[idx]
                containing = [g for g in lot_utm.geoms if g.contains(c_pt)]
                lot_utm = containing[0] if containing else max(lot_utm.geoms, key=lambda g: g.area)
            elif not isinstance(lot_utm, shapely.geometry.Polygon):
                continue
            if lot_utm.area < MIN_AREA_SQM:
                continue
            lot_4326 = _regularize_polygon(shapely_transform(to_4326, lot_utm), "PARCEL")
            if not lot_4326.is_valid or lot_4326.is_empty or len(lot_4326.exterior.coords) < 4:
                continue
            area_sqm, perim_m = _compute_utm_metrics_shapely(lot_4326, utm_transformers)
            if area_sqm >= MIN_AREA_SQM:
                occupied_union = lot_utm if occupied_union is None else occupied_union.union(lot_utm)
                generated_parcels.append(
                    {
                        "feature_type": "PARCEL",
                        "code_prefix": "PRC",
                        "poly": lot_4326,
                        "area_sqm": area_sqm,
                        "perimeter_m": perim_m,
                        "confidence_score": building_items[idx]["confidence_score"],
                    }
                )
    else:
        generated_parcels = raw_parcel_items

    final_items = (generated_parcels + building_items + road_items)[:MAX_POLYGONS_PER_SURVEY]
    parcel_indices = [i for i, c in enumerate(final_items) if c["feature_type"] == "PARCEL"]
    overlap_flags = [False] * len(final_items)

    if len(parcel_indices) > 1:
        accepted_4326 = None
        for cand_idx in parcel_indices:
            geom = final_items[cand_idx]["poly"]
            if accepted_4326 is not None and geom.overlaps(accepted_4326):
                trimmed = geom.difference(accepted_4326)
                if isinstance(trimmed, shapely.geometry.MultiPolygon):
                    trimmed = max(trimmed.geoms, key=lambda g: g.area)
                if isinstance(trimmed, shapely.geometry.Polygon) and trimmed.is_valid and not trimmed.is_empty and len(trimmed.exterior.coords) >= 4:
                    final_items[cand_idx]["poly"] = trimmed
                    area_sqm, perim_m = _compute_utm_metrics_shapely(trimmed, utm_transformers)
                    final_items[cand_idx]["area_sqm"] = area_sqm
                    final_items[cand_idx]["perimeter_m"] = perim_m
                    geom = trimmed
            accepted_4326 = geom if accepted_4326 is None else accepted_4326.union(geom)

        parcel_geoms = [final_items[i]["poly"] for i in parcel_indices]
        tree = STRtree(parcel_geoms)
        for local_idx, cand_idx in enumerate(parcel_indices):
            geom = parcel_geoms[local_idx]
            for hit_idx in tree.query(geom):
                if hit_idx != local_idx and geom.overlaps(parcel_geoms[hit_idx]):
                    overlap_flags[cand_idx] = True
                    break

    counters = {"PARCEL": 1, "BUILDING": 1, "ROAD": 1}
    parcel_docs = []
    now_utc = datetime.now(timezone.utc)
    for idx, item in enumerate(final_items):
        ftype = item["feature_type"]
        code = f"{item['code_prefix']}-{counters[ftype]:04d}"
        counters[ftype] += 1
        parcel_docs.append(
            {
                "_id": str(uuid.uuid4()),
                "survey_id": survey_id,
                "parcel_code": code,
                "feature_type": ftype,
                "geometry": shapely.geometry.mapping(item["poly"]),
                "area_sqm": float(item["area_sqm"]),
                "perimeter_m": float(item["perimeter_m"]),
                "confidence_score": float(item["confidence_score"]),
                "has_topology_error": bool(overlap_flags[idx]),
                "is_verified": False,
                "updated_at": now_utc,
            }
        )

    if parcel_docs:
        db.parcels.insert_many(parcel_docs)
    return len(parcel_docs)


@app.get("/health")
def health_check():
    return {"status": "ok", "worker": "landscan-sam2.1"}


@app.post("/process-survey")
async def process_survey(
    survey_id: str = Form(...),
    orthophoto: UploadFile = File(...),
    x_worker_secret: str = Header(default=""),
):
    expected_secret = os.environ.get("WORKER_SECRET_KEY", "")
    if expected_secret and x_worker_secret != expected_secret:
        raise HTTPException(status_code=401, detail="Invalid worker secret.")

    db = get_db()
    db.surveys.update_one(
        {"_id": survey_id},
        {"$set": {"status": "PROCESSING", "error_message": ""}},
    )

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tif_path = Path(tmpdir) / f"{survey_id}.tif"
            with open(tif_path, "wb") as f:
                while chunk := await orthophoto.read(1024 * 1024):
                    f.write(chunk)

            t0 = time.perf_counter()
            with rasterio.open(tif_path) as src:
                orig_w, orig_h = src.width, src.height
                src_crs = src.crs
                orig_transform = src.transform

                center_lat = 20.0
                try:
                    min_x, min_y, max_x, max_y = rasterio.warp.transform_bounds(
                        src_crs, "EPSG:4326", *src.bounds, densify_pts=21
                    )
                    bounds = [[float(min_y), float(min_x)], [float(max_y), float(max_x)]]
                    center_lat = 0.5 * (min_y + max_y)
                except Exception:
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
            preview_data_url = _encode_preview_data_url(rgb_uint8)
            gsd_m = _estimate_gsd_meters(scaled_transform, src_crs, center_lat)

            class_mask, confidence_map = _run_sam_zeroshot(rgb_uint8, gsd_m)
            total_parcels = _vectorize_and_save(survey_id, class_mask, confidence_map, scaled_transform, src_crs, db)

            db.surveys.update_one(
                {"_id": survey_id},
                {
                    "$set": {
                        "status": "COMPLETED",
                        "error_message": "",
                        "bounds": bounds,
                        "preview_url": preview_data_url,
                    }
                },
            )
            elapsed = round(time.perf_counter() - t0, 2)
            return {"status": "COMPLETED", "survey_id": survey_id, "features": total_parcels, "elapsed_s": elapsed}

    except Exception as exc:
        logger.exception(f"Worker failed for survey {survey_id}")
        db.surveys.update_one(
            {"_id": survey_id},
            {"$set": {"status": "FAILED", "error_message": str(exc)}},
        )
        raise HTTPException(status_code=500, detail=str(exc))
