"""
Django management command to fine-tune the DeepLabV3+ cadastral segmentation model
on GeoTIFF orthophotos paired with GeoJSON/Shapefile/GPKG vector annotations.
"""

import tempfile
from pathlib import Path

import geopandas as gpd
from shapely import wkt as shapely_wkt
from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError

from mapper.models import DroneSurvey, ExtractedParcel
from mapper.ai_pipeline.train_segmentation import prepare_tiles_from_gis, train_model
from mapper.ai_pipeline.inference import run_orthophoto_inference
from mapper.ai_pipeline.vectorizer import vectorize_and_save_parcels


class Command(BaseCommand):
    help = "Fine-tune DeepLabV3+ model on real drone orthophotos and vector GIS labels."

    def add_arguments(self, parser):
        parser.add_argument("--image", type=str, help="Path to training GeoTIFF orthophoto (.tif)")
        parser.add_argument("--labels", type=str, help="Path to ground-truth vector labels (.geojson / .shp / .gpkg)")
        parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
        parser.add_argument("--batch-size", type=int, default=4, help="Training batch size (default: 4)")
        parser.add_argument(
            "--demo-self-train",
            action="store_true",
            help="Run a quick self-training smoke test using media/sample_urban_drone.tif and extracted GeoJSON labels.",
        )

    def _export_demo_geojson(self, tif_path: Path, out_geojson: Path) -> None:
        """
        Exports ExtractedParcel records from Neon PostGIS (or generates them from
        sample_urban_drone.tif if none exist yet) into a GeoJSON file for demo training.
        """
        survey = DroneSurvey.objects.filter(parcels__isnull=False).distinct().first()
        if survey is None:
            self.stdout.write("No existing parcels found in DB; running pipeline on sample_urban_drone.tif...")
            survey = DroneSurvey.objects.create(
                title="Self-Train Sample Survey",
                orthophoto="sample_urban_drone.tif",
                status="PROCESSING",
            )
            class_mask, conf_map, tfm, crs = run_orthophoto_inference(survey)
            vectorize_and_save_parcels(survey, class_mask, conf_map, tfm, crs)
            survey.status = "COMPLETED"
            survey.save(update_fields=["status"])

        parcels = ExtractedParcel.objects.filter(survey=survey)
        records = [
            {
                "parcel_code": p.parcel_code,
                "feature_type": p.feature_type,
                "geometry": shapely_wkt.loads(p.geom.wkt),
            }
            for p in parcels
        ]
        gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
        gdf.to_file(out_geojson, driver="GeoJSON")
        self.stdout.write(f"Exported {len(records)} ground-truth polygons to {out_geojson}")

    def handle(self, *args, **options):
        epochs = options["epochs"]
        batch_size = options["batch_size"]
        demo_mode = options["demo_self_train"]

        if demo_mode:
            media_root = Path(settings.MEDIA_ROOT)
            sample_tif = media_root / "sample_urban_drone.tif"
            if not sample_tif.exists():
                call_command("generate_sample_tif")

            with tempfile.TemporaryDirectory() as tmp_dir:
                demo_labels = Path(tmp_dir) / "demo_labels.geojson"
                self._export_demo_geojson(sample_tif, demo_labels)
                self._run_training(sample_tif, demo_labels, epochs, batch_size)
        else:
            image_path = options.get("image")
            labels_path = options.get("labels")
            if not image_path or not labels_path:
                raise CommandError("Both --image and --labels are required unless --demo-self-train is specified.")
            self._run_training(Path(image_path), Path(labels_path), epochs, batch_size)

    def _run_training(self, image_path: Path, labels_path: Path, epochs: int, batch_size: int):
        self.stdout.write(f"Preparing 512x512 training tiles from {image_path} and {labels_path}...")
        train_tiles, val_tiles = prepare_tiles_from_gis([(image_path, labels_path)])
        self.stdout.write(
            self.style.SUCCESS(f"Tiles ready: {len(train_tiles)} train, {len(val_tiles)} validation.")
        )

        self.stdout.write(f"Starting DeepLabV3+ fine-tuning for {epochs} epoch(s) (batch_size={batch_size})...")
        result = train_model(
            train_tiles=train_tiles,
            val_tiles=val_tiles,
            epochs=epochs,
            batch_size=batch_size,
        )

        for entry in result["history"]:
            self.stdout.write(
                f"  Epoch {entry['epoch']}/{epochs} | "
                f"Train Loss: {entry['train_loss']:.4f} | "
                f"Val Loss: {entry['val_loss']:.4f} | "
                f"Val mIoU: {entry['val_miou']:.4f}"
            )

        self.stdout.write(
            self.style.SUCCESS(
                f"Training complete! Best Val mIoU: {result['best_miou']:.4f} | "
                f"Saved weights to: {result['weights_path']}"
            )
        )
