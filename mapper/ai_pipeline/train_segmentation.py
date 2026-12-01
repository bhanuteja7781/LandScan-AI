"""
Real-Dataset Fine-Tuning Pipeline for DeepLabV3+ Cadastral Segmentation.
Supports preparing 512x512 training tiles from GeoTIFF + GeoJSON/Shapefile/GPKG pairs,
synchronized geometric augmentations, CrossEntropy + Dice loss, CosineAnnealingLR,
validation mIoU checkpointing, and live singleton model reloading.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import rasterio
import rasterio.features
import geopandas as gpd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from django.conf import settings

from .model_loader import get_device, reload_segmentation_model

logger = logging.getLogger(__name__)

# Class mapping: 0=Background, 1=PARCEL, 2=BUILDING, 3=ROAD
FEATURE_TO_CLASS = {
    "PARCEL": 1,
    "BUILDING": 2,
    "ROAD": 3,
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _normalize_to_uint8(raster_chw: np.ndarray) -> np.ndarray:
    """Normalizes a (3, H, W) raster array to uint8 (H, W, 3) RGB."""
    if raster_chw.shape[0] == 1:
        raster_chw = np.repeat(raster_chw, 3, axis=0)
    elif raster_chw.shape[0] > 3:
        raster_chw = raster_chw[:3]

    hwc = np.transpose(raster_chw, (1, 2, 0))
    if hwc.dtype == np.uint8:
        return hwc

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


def prepare_tiles_from_gis(
    dataset_pairs: Union[Tuple[Union[str, Path], Union[str, Path]], List[Tuple[Union[str, Path], Union[str, Path]]]],
    tile_size: int = 512,
    stride: int = 256,
    max_bg_ratio: float = 0.95,
    val_split: float = 0.15,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Rasterizes ground-truth GIS vectors (GeoJSON/Shapefile/GPKG) onto matching
    orthophoto pixel grids and slices them into 512x512 train/val tile pairs.
    """
    if isinstance(dataset_pairs, tuple) and len(dataset_pairs) == 2 and not isinstance(dataset_pairs[0], (list, tuple)):
        dataset_pairs = [dataset_pairs]

    all_tiles: List[Tuple[np.ndarray, np.ndarray]] = []
    fallback_tiles: List[Tuple[np.ndarray, np.ndarray]] = []

    for tif_path, vector_path in dataset_pairs:
        tif_path = Path(tif_path)
        vector_path = Path(vector_path)
        if not tif_path.exists():
            raise FileNotFoundError(f"Training orthophoto not found: {tif_path}")
        if not vector_path.exists():
            raise FileNotFoundError(f"Training vector labels not found: {vector_path}")

        gdf = gpd.read_file(vector_path)
        if gdf.empty:
            logger.warning(f"Vector file {vector_path} is empty; skipping.")
            continue

        # Locate feature type column (supports feature_type, feat_type, or class)
        type_col = None
        for candidate in ("feature_type", "feat_type", "FEATURE_TYPE", "FEAT_TYPE", "class"):
            if candidate in gdf.columns:
                type_col = candidate
                break

        if type_col is None:
            raise ValueError(
                f"Vector file {vector_path} must contain a 'feature_type' (or 'feat_type') attribute."
            )

        with rasterio.open(tif_path) as src:
            if gdf.crs is not None and src.crs is not None and gdf.crs != src.crs:
                gdf = gdf.to_crs(src.crs)

            # Burn in priority order: PARCEL (1) -> ROAD (3) -> BUILDING (2)
            # so building footprints inside parcels retain class 2.
            mask_full = np.zeros((src.height, src.width), dtype=np.uint8)
            for feat_name, cls_id in [("PARCEL", 1), ("ROAD", 3), ("BUILDING", 2)]:
                subset = gdf[gdf[type_col].astype(str).str.upper() == feat_name]
                shapes = [(geom, cls_id) for geom in subset.geometry if geom is not None and not geom.is_empty]
                if shapes:
                    burned = rasterio.features.rasterize(
                        shapes=shapes,
                        out_shape=(src.height, src.width),
                        transform=src.transform,
                        fill=0,
                        dtype=np.uint8,
                    )
                    mask_full[burned == cls_id] = cls_id

            band_indices = [1, 2, 3] if src.count >= 3 else [1]
            rgb_full = _normalize_to_uint8(src.read(band_indices))

        h, w, _ = rgb_full.shape
        y_coords = list(range(0, max(1, h - tile_size + 1), stride))
        if not y_coords or y_coords[-1] + tile_size < h:
            y_coords.append(max(0, h - tile_size))

        x_coords = list(range(0, max(1, w - tile_size + 1), stride))
        if not x_coords or x_coords[-1] + tile_size < w:
            x_coords.append(max(0, w - tile_size))

        for y in y_coords:
            for x in x_coords:
                actual_h = min(tile_size, h - y)
                actual_w = min(tile_size, w - x)
                img_patch = rgb_full[y : y + actual_h, x : x + actual_w]
                msk_patch = mask_full[y : y + actual_h, x : x + actual_w]

                if actual_h < tile_size or actual_w < tile_size:
                    pad_h = tile_size - actual_h
                    pad_w = tile_size - actual_w
                    img_patch = np.pad(img_patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                    msk_patch = np.pad(msk_patch, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

                fallback_tiles.append((img_patch, msk_patch))
                bg_ratio = float(np.mean(msk_patch == 0))
                if bg_ratio <= max_bg_ratio:
                    all_tiles.append((img_patch, msk_patch))

    if not all_tiles:
        all_tiles = fallback_tiles

    if len(all_tiles) < 2:
        raise ValueError("Insufficient training tiles extracted (need at least 2 tiles for train/val split).")

    # Deterministic 85% / 15% split
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(all_tiles))
    val_count = max(1, int(round(len(all_tiles) * val_split)))
    if len(all_tiles) - val_count < 1:
        val_count = 1

    val_idx = set(indices[:val_count].tolist())
    train_tiles = [all_tiles[i] for i in range(len(all_tiles)) if i not in val_idx]
    val_tiles = [all_tiles[i] for i in range(len(all_tiles)) if i in val_idx]

    logger.info(f"Prepared {len(train_tiles)} training tiles and {len(val_tiles)} validation tiles.")
    return train_tiles, val_tiles


class CadastralTileDataset(Dataset):
    """
    PyTorch Dataset serving 512x512 RGB tiles and 4-class cadastral masks
    with synchronized geometric augmentations and ImageNet normalization.
    """

    def __init__(self, tiles: List[Tuple[np.ndarray, np.ndarray]], augment: bool = True):
        self.tiles = tiles
        self.augment = augment

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, mask = self.tiles[idx]
        img = img.copy()
        mask = mask.copy()

        if self.augment:
            if np.random.rand() < 0.5:
                img = np.fliplr(img)
                mask = np.fliplr(mask)
            if np.random.rand() < 0.5:
                img = np.flipud(img)
                mask = np.flipud(mask)
            k = np.random.randint(0, 4)
            if k > 0:
                img = np.rot90(img, k)
                mask = np.rot90(mask, k)

        img_norm = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_chw = np.ascontiguousarray(np.transpose(img_norm, (2, 0, 1)))
        mask_hw = np.ascontiguousarray(mask.astype(np.int64))

        return torch.from_numpy(img_chw), torch.from_numpy(mask_hw)


def compute_miou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 4) -> float:
    """Computes mean Intersection-over-Union across classes present in batch."""
    ious = []
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    for cls_id in range(num_classes):
        pred_c = preds_np == cls_id
        targ_c = targets_np == cls_id
        intersection = np.logical_and(pred_c, targ_c).sum()
        union = np.logical_or(pred_c, targ_c).sum()
        if union > 0:
            ious.append(float(intersection) / float(union))

    return float(np.mean(ious)) if ious else 0.0


def train_model(
    train_tiles: List[Tuple[np.ndarray, np.ndarray]],
    val_tiles: List[Tuple[np.ndarray, np.ndarray]],
    epochs: int = 15,
    batch_size: int = 4,
    lr: float = 1e-4,
) -> dict:
    """
    Fine-tunes DeepLabV3+ (ResNet34) using CrossEntropy + Dice loss,
    AdamW optimizer, and CosineAnnealingLR. Saves best validation mIoU
    checkpoint to BASE_DIR / 'weights' / 'parcel_seg_model.pth'.
    """
    device = get_device()
    base_dir = Path(getattr(settings, "BASE_DIR", Path.cwd()))
    weights_dir = base_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "parcel_seg_model.pth"

    train_dataset = CadastralTileDataset(train_tiles, augment=True)
    val_dataset = CadastralTileDataset(val_tiles, augment=False)

    # Avoid 1-sample trailing batch during training (BatchNorm2d requires >= 2 samples)
    effective_bs = max(2, min(batch_size, len(train_dataset))) if len(train_dataset) >= 2 else 1
    drop_last = len(train_dataset) > effective_bs and (len(train_dataset) % effective_bs == 1)

    train_loader = DataLoader(train_dataset, batch_size=effective_bs, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_dataset, batch_size=min(batch_size, len(val_dataset)), shuffle=False)

    try:
        model = smp.DeepLabV3Plus(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=4,
        )
    except Exception as exc:
        logger.warning(f"ImageNet weights unavailable ({exc}); initializing without pretrained encoder.")
        model = smp.DeepLabV3Plus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=4,
        )

    model.to(device)

    ce_loss_fn = nn.CrossEntropyLoss()
    dice_loss_fn = smp.losses.DiceLoss(mode="multiclass")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_miou = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_accum = 0.0
        train_batches = 0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            # Safety guard if a 1-sample batch occurs on tiny datasets
            if images.size(0) == 1:
                model.eval()

            optimizer.zero_grad()
            logits = model(images)
            loss = ce_loss_fn(logits, masks) + dice_loss_fn(logits, masks)
            loss.backward()
            optimizer.step()

            if images.size(0) == 1:
                model.train()

            train_loss_accum += float(loss.item())
            train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss_accum / max(1, train_batches)

        # Validation pass
        model.eval()
        val_loss_accum = 0.0
        val_preds_all = []
        val_masks_all = []

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                loss = ce_loss_fn(logits, masks) + dice_loss_fn(logits, masks)
                val_loss_accum += float(loss.item())
                val_preds_all.append(torch.argmax(logits, dim=1).cpu())
                val_masks_all.append(masks.cpu())

        avg_val_loss = val_loss_accum / max(1, len(val_loader))
        preds_cat = torch.cat(val_preds_all, dim=0)
        masks_cat = torch.cat(val_masks_all, dim=0)
        val_miou = compute_miou(preds_cat, masks_cat, num_classes=4)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(avg_val_loss, 4),
                "val_miou": round(val_miou, 4),
            }
        )

        logger.info(
            f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | Val mIoU: {val_miou:.4f}"
        )

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), weights_path)
            logger.info(f"Saved new best checkpoint to {weights_path} (mIoU={best_miou:.4f})")

    # Reload singleton model so inference uses newly trained weights
    reload_segmentation_model()

    return {
        "best_miou": round(best_miou, 4),
        "epochs": epochs,
        "weights_path": str(weights_path),
        "history": history,
    }
