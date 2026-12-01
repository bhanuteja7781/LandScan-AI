"""
Django management command to generate a realistic 1024x1024 georeferenced
synthetic urban drone orthophoto GeoTIFF (media/sample_urban_drone.tif)
for end-to-end testing of the Cadastral AI pipeline.
"""

from pathlib import Path
import numpy as np
import cv2
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
import rasterio.warp
from django.conf import settings
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Generates a synthetic 1024x1024 georeferenced urban drone GeoTIFF in media/sample_urban_drone.tif"

    def handle(self, *args, **options):
        width, height = 1024, 1024
        gsd = 0.10  # 10 cm per pixel
        origin_easting = 570000.0
        origin_northing = 3460000.0
        crs = CRS.from_epsg(32643)  # UTM Zone 43N (India)
        transform = from_origin(origin_easting, origin_northing, gsd, gsd)

        rng = np.random.default_rng(42)

        # 1. Earthy / vegetated ground background with subtle texture noise
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:, :, 0] = 112  # R
        canvas[:, :, 1] = 128  # G
        canvas[:, :, 2] = 84   # B
        noise = rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 2. Define 10 urban cadastral plots (rectangles & L-shapes) across 4 blocks
        # Blocks are separated by 12m (120px) wide roads at x=452..572 and y=452..572
        plots = [
            # Top-Left Block (x: 20..440, y: 20..440)
            [(20, 20), (220, 20), (220, 220), (20, 220)],
            [(230, 20), (440, 20), (440, 220), (230, 220)],
            [(20, 230), (440, 230), (440, 440), (20, 440)],
            # Top-Right Block (x: 584..1004, y: 20..440)
            [(584, 20), (790, 20), (790, 220), (584, 220)],
            [(800, 20), (1004, 20), (1004, 440), (800, 440)],
            [(584, 230), (790, 230), (790, 440), (584, 440)],
            # Bottom-Left Block (x: 20..440, y: 584..1004) - includes L-shaped plot
            [(20, 584), (240, 584), (240, 780), (140, 780), (140, 1004), (20, 1004)],
            [(250, 584), (440, 584), (440, 1004), (150, 1004), (150, 790), (250, 790)],
            # Bottom-Right Block (x: 584..1004, y: 584..1004)
            [(584, 584), (790, 584), (790, 785), (584, 785)],
            [(800, 584), (1004, 584), (1004, 785), (800, 785)],
            [(584, 795), (1004, 795), (1004, 1004), (584, 1004)],
        ]

        # Fill plot interiors (sandy courtyard / parcel ground) and draw compound walls
        for idx, pts in enumerate(plots):
            poly_pts = np.array(pts, dtype=np.int32)
            tint = 138 + (idx % 3) * 8
            cv2.fillPoly(canvas, [poly_pts], (tint + 8, tint + 2, tint - 28))
            # Crisp concrete/masonry compound wall
            cv2.polylines(canvas, [poly_pts], isClosed=True, color=(225, 220, 210), thickness=5)

        # 3. Draw intersecting 12m (120px) wide asphalt roads
        road_color = (56, 58, 62)
        cv2.rectangle(canvas, (0, 452), (width, 572), road_color, -1)
        cv2.rectangle(canvas, (452, 0), (572, height), road_color, -1)

        # Add subtle asphalt grain
        road_mask = np.zeros((height, width), dtype=bool)
        road_mask[452:572, :] = True
        road_mask[:, 452:572] = True
        road_noise = rng.integers(-6, 7, size=(height, width, 3), dtype=np.int16)
        canvas[road_mask] = np.clip(canvas[road_mask].astype(np.int16) + road_noise[road_mask], 0, 255).astype(np.uint8)

        # Road dashed centerlines
        for x in range(10, width, 40):
            if not (452 <= x <= 572):
                cv2.line(canvas, (x, 512), (min(x + 20, width), 512), (220, 220, 210), 2)
        for y in range(10, height, 40):
            if not (452 <= y <= 572):
                cv2.line(canvas, (512, y), (512, min(y + 20, height)), (220, 220, 210), 2)

        # 4. Draw building rooftops inside plots (terracotta & concrete roofs)
        buildings = [
            # (x1, y1, x2, y2, style)
            (55, 55, 175, 165, "terracotta"),
            (270, 50, 400, 160, "concrete"),
            (80, 270, 250, 390, "concrete"),
            (290, 270, 400, 380, "terracotta"),
            (620, 55, 750, 175, "concrete"),
            (840, 80, 965, 240, "terracotta"),
            (620, 270, 745, 395, "terracotta"),
            (50, 620, 195, 740, "concrete"),
            (290, 630, 405, 760, "terracotta"),
            (620, 620, 750, 745, "concrete"),
            (840, 625, 965, 740, "terracotta"),
            (640, 835, 810, 965, "concrete"),
        ]

        for x1, y1, x2, y2, style in buildings:
            if style == "terracotta":
                # Sloped terracotta roof with central ridge
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (185, 82, 58), -1)
                mid_x = (x1 + x2) // 2
                cv2.rectangle(canvas, (mid_x, y1), (x2, y2), (158, 66, 46), -1)
                cv2.line(canvas, (mid_x, y1), (mid_x, y2), (210, 115, 85), 2)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 45, 32), 2)
            else:
                # Concrete flat roof with parapet & rooftop structure
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (214, 218, 222), -1)
                cv2.rectangle(canvas, (x1 + 12, y1 + 12), (x2 - 12, y2 - 12), (196, 200, 205), -1)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (150, 155, 162), 3)

        # 5. Save GeoTIFF to media/sample_urban_drone.tif
        media_root = Path(settings.MEDIA_ROOT)
        media_root.mkdir(parents=True, exist_ok=True)
        out_path = media_root / "sample_urban_drone.tif"

        # Rasterio expects (bands, height, width)
        raster_data = np.transpose(canvas, (2, 0, 1))

        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=3,
            dtype=raster_data.dtype,
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(raster_data)

        # Read back bounds for reporting
        with rasterio.open(out_path) as src:
            wgs84_bounds = rasterio.warp.transform_bounds(
                src.crs, "EPSG:4326", src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top
            )
            self.stdout.write(self.style.SUCCESS(f"Generated synthetic drone GeoTIFF: {out_path}"))
            self.stdout.write(f"CRS: {src.crs}")
            self.stdout.write(f"UTM Bounds: {src.bounds}")
            self.stdout.write(f"WGS84 Bounds (lon_min, lat_min, lon_max, lat_max): {wgs84_bounds}")
