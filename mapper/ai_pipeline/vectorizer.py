"""
Geospatial Vectorization and In-Memory Cadastral Topology Validation.
Converts segmented raster masks into clean, topologically valid EPSG:4326 vector polygons,
computes metric area/perimeter in memory via PyProj UTM, checks spatial overlaps
in memory via Shapely STRtree, caps to the top 250 largest polygons, and persists
all records to Neon PostGIS in a single bulk_create() call (< 1s).
"""

import logging
import math
import time
import uuid
from datetime import datetime, timezone
import numpy as np
import rasterio.features
import shapely
import shapely.geometry
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree
import pyproj

from mapper.mongo import get_db

logger = logging.getLogger(__name__)

CLASS_MAPPING = {
    1: ("PARCEL", "PRC"),
    2: ("BUILDING", "BLD"),
    3: ("ROAD", "RD"),
}

MAX_POLYGONS_PER_SURVEY = 150
MAX_POLYGON_VERTICES = 120
MIN_AREA_SQM = 30.0


def _straighten_collinear_edges(poly: shapely.geometry.Polygon, angle_tol_deg: float = 8.0) -> shapely.geometry.Polygon:
    """
    Removes near-collinear intermediate vertices so parcel boundaries form crisp straight segments.
    """
    coords = list(poly.exterior.coords)
    if len(coords) <= 5:
        return poly

    ring = coords[:-1]
    n = len(ring)
    cos_thresh = math.cos(math.radians(180.0 - angle_tol_deg))
    kept = []

    for i in range(n):
        p_prev = ring[(i - 1) % n]
        p_curr = ring[i]
        p_next = ring[(i + 1) % n]

        v1x, v1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        len1 = math.hypot(v1x, v1y)
        len2 = math.hypot(v2x, v2y)
        if len1 == 0 or len2 == 0:
            continue
        dot = (v1x * v2x + v1y * v2y) / (len1 * len2)
        if dot > cos_thresh:
            kept.append(p_curr)

    if len(kept) >= 3:
        candidate = shapely.geometry.Polygon(kept)
        if candidate.is_valid and not candidate.is_empty and candidate.area > 0:
            return candidate
    return poly


def regularize_polygon(geom: shapely.geometry.Polygon, feature_type: str) -> shapely.geometry.Polygon:
    """
    Applies architectural corner regularization:
    - BUILDING: snaps rectangular footprints (rectangularity >= 0.75) to minimum_rotated_rectangle
      for razor-sharp 90-degree corners.
    - PARCEL: applies Douglas-Peucker simplification (tolerance=0.000012) + edge straightening.
    - ROAD / other: adaptive vertex capping.
    """
    if feature_type == "BUILDING":
        min_rect = geom.minimum_rotated_rectangle
        if isinstance(min_rect, shapely.geometry.Polygon) and min_rect.area > 0:
            rectangularity = geom.area / min_rect.area
            if rectangularity >= 0.75:
                return min_rect
        return _simplify_to_max_vertices(geom, max_vertices=40)

    if feature_type == "PARCEL":
        simplified = geom.simplify(tolerance=0.000012, preserve_topology=True)
        if isinstance(simplified, shapely.geometry.Polygon) and not simplified.is_empty and len(simplified.exterior.coords) >= 4:
            return _straighten_collinear_edges(simplified)
        return _simplify_to_max_vertices(geom, max_vertices=60)

    return _simplify_to_max_vertices(geom, max_vertices=MAX_POLYGON_VERTICES)


def _simplify_to_max_vertices(poly: shapely.geometry.Polygon, max_vertices: int = MAX_POLYGON_VERTICES) -> shapely.geometry.Polygon:
    """
    Adaptively simplifies a polygon so complex shapes (like road networks)
    never store thousands of staircase vertices that could freeze browser editors.
    """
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


def _compute_utm_metrics_shapely(poly_4326: shapely.geometry.Polygon, utm_transformers: dict):
    """
    Computes accurate area (m^2) and perimeter (m) in memory by projecting a
    Shapely EPSG:4326 polygon into its local UTM zone via PyProj.
    """
    try:
        centroid = poly_4326.centroid
        lon, lat = centroid.x, centroid.y
        zone = int(math.floor((lon + 180.0) / 6.0)) + 1
        zone = max(1, min(60, zone))
        utm_epsg = 32600 + zone if lat >= 0 else 32700 + zone

        if utm_epsg not in utm_transformers:
            utm_transformers[utm_epsg] = pyproj.Transformer.from_crs(
                "EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True
            )
        poly_utm = shapely_transform(utm_transformers[utm_epsg].transform, poly_4326)
        return round(float(poly_utm.area), 2), round(float(poly_utm.length), 2)
    except Exception:
        return 0.0, 0.0


def vectorize_and_save_parcels(survey_id: str, class_mask, confidence_map, transform, src_crs):
    """
    1. Sieves out tiny pixel noise with rasterio.features.sieve.
    2. Extracts vector shapes for PARCEL (1), BUILDING (2), and ROAD (3).
    3. Reprojects to EPSG:4326, regularizes corners, generates non-overlapping
       Voronoi urban parcels around buildings, and computes metric area/perimeter in memory.
    4. Checks spatial overlaps in memory via Shapely STRtree.
    5. Bulk-inserts GeoJSON documents into MongoDB (`db.parcels.insert_many`).
    """
    t0 = time.perf_counter()
    sid = str(survey_id)
    db = get_db()
    print(f"[AI Pipeline] Step 3/3: Vectorizing polygons to MongoDB Atlas for survey {sid}...", flush=True)

    # Clear any previously extracted parcels for this survey
    db.parcels.delete_many({"survey_id": sid})

    # 1. Sieve tiny speckles (size threshold = 64 pixels)
    sieved_mask = rasterio.features.sieve(class_mask.astype(np.int16), size=64)

    # Setup CRS transformer to EPSG:4326 if needed
    src_crs_str = str(src_crs).upper() if src_crs else ""
    if src_crs and src_crs_str not in ("EPSG:4326", "4326", "+PROJ=LONGLAT +DATUM=WGS84 +NO_DEFS"):
        try:
            transformer = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
            reproject_func = lambda g: shapely_transform(transformer.transform, g)
        except Exception as e:
            logger.warning(f"Could not build CRS transformer for {src_crs} ({e}). Retaining coordinates.")
            reproject_func = lambda g: g
    else:
        reproject_func = lambda g: g

    inv_transform = ~transform
    h, w = confidence_map.shape
    utm_transformers = {}

    candidates = []

    # 2. Extract shapes for classes 1, 2, 3
    mask_binary = (sieved_mask > 0).astype(np.uint8)
    shapes_gen = rasterio.features.shapes(
        sieved_mask,
        mask=mask_binary,
        transform=transform,
    )

    for geom_dict, class_val in shapes_gen:
        class_val = int(class_val)
        if class_val not in CLASS_MAPPING:
            continue

        feature_type, code_prefix = CLASS_MAPPING[class_val]
        raw_shape = shapely.geometry.shape(geom_dict)
        if raw_shape.is_empty or raw_shape.area <= 0:
            continue

        # Compute mean confidence over the shape's raster bbox
        try:
            minx, miny, maxx, maxy = raw_shape.bounds
            px1, py1 = inv_transform * (minx, maxy)
            px2, py2 = inv_transform * (maxx, miny)
            x0 = max(0, min(w, int(min(px1, px2))))
            x1 = max(0, min(w, int(max(px1, px2))))
            y0 = max(0, min(h, int(min(py1, py2))))
            y1 = max(0, min(h, int(max(py1, py2))))
            if x1 > x0 and y1 > y0:
                mean_conf = float(np.mean(confidence_map[y0:y1, x0:x1]))
            else:
                mean_conf = 0.85
        except Exception:
            mean_conf = 0.85

        mean_conf = round(float(np.clip(mean_conf, 0.50, 0.99)), 3)

        try:
            geom_4326 = reproject_func(raw_shape)
            cleaned = (
                shapely.make_valid(geom_4326)
                .buffer(0)
                .simplify(tolerance=0.000003, preserve_topology=True)
            )
        except Exception:
            continue

        if isinstance(cleaned, shapely.geometry.MultiPolygon):
            polys = list(cleaned.geoms)
        elif isinstance(cleaned, shapely.geometry.Polygon):
            polys = [cleaned]
        else:
            continue

        for poly in polys:
            poly = regularize_polygon(poly, feature_type)
            if not poly.is_valid or poly.is_empty or poly.area <= 0:
                continue
            if len(poly.exterior.coords) < 4:
                continue

            area_sqm, perimeter_m = _compute_utm_metrics_shapely(poly, utm_transformers)
            if area_sqm < MIN_AREA_SQM:
                continue

            candidates.append(
                {
                    "feature_type": feature_type,
                    "code_prefix": code_prefix,
                    "poly": poly,
                    "area_sqm": area_sqm,
                    "perimeter_m": perimeter_m,
                    "confidence_score": mean_conf,
                }
            )

    # 3. Generate clean, non-overlapping urban PARCEL boundaries around BUILDINGS
    building_items = [c for c in candidates if c["feature_type"] == "BUILDING"]
    road_items = [c for c in candidates if c["feature_type"] == "ROAD"]
    raw_parcel_items = [c for c in candidates if c["feature_type"] == "PARCEL"]

    building_items.sort(key=lambda item: item["area_sqm"], reverse=True)
    road_items.sort(key=lambda item: item["area_sqm"], reverse=True)
    building_items = building_items[:65]
    road_items = road_items[:20]

    generated_parcels = []
    if building_items:
        ref_centroid = building_items[0]["poly"].centroid
        zone = max(1, min(60, int(math.floor((ref_centroid.x + 180.0) / 6.0)) + 1))
        utm_epsg = 32600 + zone if ref_centroid.y >= 0 else 32700 + zone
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

        # Voronoi half-plane bisector clipping between intersecting neighbor buffers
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
                # Unit normal pointing from ci toward cj, and tangent vector
                nx, ny = dx / dist, dy / dist
                tx, ty = -ny, nx
                # Large half-plane on the ci side of the perpendicular bisector
                p1 = (mx + tx * pad, my + ty * pad)
                p2 = (mx - tx * pad, my - ty * pad)
                p3 = (mx - tx * pad - nx * pad, my - ty * pad - ny * pad)
                p4 = (mx + tx * pad - nx * pad, my + ty * pad - ny * pad)
                half_plane = shapely.geometry.Polygon([p1, p2, p3, p4])
                cur = cur.intersection(half_plane)
                if cur.is_empty:
                    break
            clipped_lots.append(cur)

        # Sequential difference to guarantee zero floating-point overlaps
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

            lot_4326 = shapely_transform(to_4326, lot_utm)
            lot_4326 = regularize_polygon(lot_4326, "PARCEL")
            if not lot_4326.is_valid or lot_4326.is_empty or len(lot_4326.exterior.coords) < 4:
                continue

            area_sqm, perim_m = _compute_utm_metrics_shapely(lot_4326, utm_transformers)
            if area_sqm < MIN_AREA_SQM:
                continue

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

        # Include standalone open lot masks (>= 120 m^2) that don't overlap building lots
        bldg_union = shapely.unary_union(bldg_utms)
        for rp in raw_parcel_items:
            if rp["area_sqm"] < 120.0:
                continue
            rp_utm = shapely_transform(to_utm, rp["poly"])
            if rp_utm.intersects(bldg_union):
                continue
            if road_union is not None and not road_union.is_empty:
                rp_utm = rp_utm.difference(road_union)
            if occupied_union is not None:
                rp_utm = rp_utm.difference(occupied_union)
            if rp_utm.is_empty or rp_utm.area < 120.0:
                continue
            if isinstance(rp_utm, shapely.geometry.MultiPolygon):
                rp_utm = max(rp_utm.geoms, key=lambda g: g.area)
            if not isinstance(rp_utm, shapely.geometry.Polygon):
                continue
            rp_4326 = regularize_polygon(shapely_transform(to_4326, rp_utm), "PARCEL")
            if rp_4326.is_valid and not rp_4326.is_empty and len(rp_4326.exterior.coords) >= 4:
                area_sqm, perim_m = _compute_utm_metrics_shapely(rp_4326, utm_transformers)
                if area_sqm >= 120.0:
                    generated_parcels.append(
                        {
                            "feature_type": "PARCEL",
                            "code_prefix": "PRC",
                            "poly": rp_4326,
                            "area_sqm": area_sqm,
                            "perimeter_m": perim_m,
                            "confidence_score": rp["confidence_score"],
                        }
                    )
    else:
        generated_parcels = raw_parcel_items

    candidates = (generated_parcels + building_items + road_items)[:MAX_POLYGONS_PER_SURVEY]

    # 4. In-memory Shapely STRtree overlap resolution for PARCEL polygons (guarantees 0 overlaps)
    parcel_indices = [i for i, c in enumerate(candidates) if c["feature_type"] == "PARCEL"]
    overlap_flags = [False] * len(candidates)

    if len(parcel_indices) > 1:
        accepted_4326 = None
        for cand_idx in parcel_indices:
            geom = candidates[cand_idx]["poly"]
            if accepted_4326 is not None and geom.overlaps(accepted_4326):
                trimmed = geom.difference(accepted_4326)
                if isinstance(trimmed, shapely.geometry.MultiPolygon):
                    trimmed = max(trimmed.geoms, key=lambda g: g.area)
                if isinstance(trimmed, shapely.geometry.Polygon) and trimmed.is_valid and not trimmed.is_empty and len(trimmed.exterior.coords) >= 4:
                    candidates[cand_idx]["poly"] = trimmed
                    area_sqm, perim_m = _compute_utm_metrics_shapely(trimmed, utm_transformers)
                    candidates[cand_idx]["area_sqm"] = area_sqm
                    candidates[cand_idx]["perimeter_m"] = perim_m
                    geom = trimmed
            accepted_4326 = geom if accepted_4326 is None else accepted_4326.union(geom)

        parcel_geoms = [candidates[i]["poly"] for i in parcel_indices]
        tree = STRtree(parcel_geoms)
        for local_idx, cand_idx in enumerate(parcel_indices):
            geom = parcel_geoms[local_idx]
            for hit_idx in tree.query(geom):
                if hit_idx != local_idx and geom.overlaps(parcel_geoms[hit_idx]):
                    overlap_flags[cand_idx] = True
                    break

    # 5. Build MongoDB GeoJSON documents and insert_many in one batch
    counters = {"PARCEL": 1, "BUILDING": 1, "ROAD": 1}
    parcel_docs = []
    now_utc = datetime.now(timezone.utc)

    for idx, item in enumerate(candidates):
        ftype = item["feature_type"]
        prefix = item["code_prefix"]
        poly = item["poly"]
        if not poly.is_valid or poly.is_empty:
            continue

        code = f"{prefix}-{counters[ftype]:04d}"
        counters[ftype] += 1

        parcel_docs.append(
            {
                "_id": str(uuid.uuid4()),
                "survey_id": sid,
                "parcel_code": code,
                "feature_type": ftype,
                "geometry": shapely.geometry.mapping(poly),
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

    parcels_created = len(parcel_docs)
    elapsed = time.perf_counter() - t0
    print(f"[AI Pipeline] Saved {parcels_created} polygons to MongoDB Atlas in {elapsed:.2f}s (insert_many).", flush=True)
    return parcels_created
