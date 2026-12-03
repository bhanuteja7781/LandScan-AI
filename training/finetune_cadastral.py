"""
Fine-Tuning Suite for LandScan Cadastral AI (`training/finetune_cadastral.py`).
Trains a 4-class `smp.UnetPlusPlus` model:
  0: Background / Nodata
  1: Building
  2: Road / Pavement
  3: Open Land / Vegetation

Supports:
  - Standard benchmark tile directories (`--images-dir` + `--masks-dir`, e.g. Inria / Massachusetts)
  - Custom User-Corrected Surveys exported from LandScan AI (`--geotiff` + `--geojson` pairs)
  - Synthetic urban sample generation (`--demo-synthetic`) for quick pipeline verification
"""

import argparse
import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import rasterio
import rasterio.features
import segmentation_models_pytorch as smp
import shapely.geometry
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, random_split

FEATURE_TO_CLASS = {
    "BUILDING": 1,
    "ROAD": 2,
    "PARCEL": 3,
    "OPEN_LAND": 3,
}
CLASS_NAMES = ["Background", "Building", "Road", "OpenLand"]


def rasterize_landscan_export(tif_path: Path, geojson_path: Path, out_images_dir: Path, out_masks_dir: Path, tile_size: int = 512):
    """
    Rasterizes a LandScan verified GeoJSON export onto its matching GeoTIFF grid
    and slices non-empty 512x512 training tiles.
    """
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.mkdir(parents=True, exist_ok=True)

    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    with rasterio.open(tif_path) as src:
        rgb = np.transpose(src.read([1, 2, 3] if src.count >= 3 else [1, 1, 1]), (1, 2, 0)).astype(np.uint8)
        transform = src.transform
        src_crs = src.crs
        h, w = src.height, src.width

        import pyproj
        from shapely.ops import transform as shapely_transform

        if str(src_crs).upper() not in ("EPSG:4326", "4326"):
            to_src = pyproj.Transformer.from_crs("EPSG:4326", src_crs, always_xy=True).transform
            reproj = lambda g: shapely_transform(to_src, g)
        else:
            reproj = lambda g: g

        shapes_by_cls = {3: [], 2: [], 1: []}
        for feat in gj.get("features", []):
            ftype = feat.get("properties", {}).get("feature_type", "PARCEL")
            cls_id = FEATURE_TO_CLASS.get(ftype, 3)
            geom = reproj(shapely.geometry.shape(feat["geometry"]))
            if not geom.is_empty:
                shapes_by_cls[cls_id].append((shapely.geometry.mapping(geom), cls_id))

        mask = np.zeros((h, w), dtype=np.uint8)
        for cls_id in (3, 2, 1):  # Paint land first, then road, then building on top
            if shapes_by_cls[cls_id]:
                burned = rasterio.features.rasterize(
                    shapes_by_cls[cls_id],
                    out_shape=(h, w),
                    transform=transform,
                    fill=0,
                    dtype=np.uint8,
                )
                mask[burned > 0] = cls_id

    saved = 0
    stem = tif_path.stem
    for y in range(0, max(1, h - tile_size + 1), tile_size):
        for x in range(0, max(1, w - tile_size + 1), tile_size):
            img_tile = rgb[y : y + tile_size, x : x + tile_size]
            msk_tile = mask[y : y + tile_size, x : x + tile_size]
            if img_tile.shape[:2] != (tile_size, tile_size):
                continue
            if np.mean(msk_tile > 0) < 0.05:
                continue
            cv2.imwrite(str(out_images_dir / f"{stem}_{y}_{x}.png"), cv2.cvtColor(img_tile, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_masks_dir / f"{stem}_{y}_{x}.png"), msk_tile)
            saved += 1
    print(f"[Dataset] Sliced {saved} tiles from {tif_path.name} + {geojson_path.name}")


def generate_demo_synthetic_tiles(out_images_dir: Path, out_masks_dir: Path, num_tiles: int = 24, tile_size: int = 512):
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for i in range(num_tiles):
        img = np.full((tile_size, tile_size, 3), (110, 125, 95), dtype=np.uint8)
        msk = np.full((tile_size, tile_size), 3, dtype=np.uint8)
        # Road
        ry = int(rng.integers(120, 340))
        img[ry : ry + 48, :] = (75, 78, 82)
        msk[ry : ry + 48, :] = 2
        # Buildings
        for _ in range(4):
            bx, by = int(rng.integers(20, 400)), int(rng.integers(20, 400))
            bw, bh = int(rng.integers(45, 95)), int(rng.integers(45, 95))
            color = (185, 110, 85) if rng.random() > 0.5 else (205, 205, 200)
            img[by : by + bh, bx : bx + bw] = color
            msk[by : by + bh, bx : bx + bw] = 1
        cv2.imwrite(str(out_images_dir / f"demo_{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out_masks_dir / f"demo_{i:03d}.png"), msk)
    print(f"[Dataset] Generated {num_tiles} synthetic cadastral tiles.")


class CadastralTileDataset(Dataset):
    def __init__(self, image_paths: list[Path], mask_paths: list[Path], transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(str(self.image_paths[idx])), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            return aug["image"], aug["mask"].long()
        return torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0, torch.from_numpy(mask).long()


def compute_class_metrics(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 4):
    ious, f1s = {}, {}
    for cls_id in range(num_classes):
        p = preds == cls_id
        t = targets == cls_id
        inter = (p & t).sum().item()
        union = (p | t).sum().item()
        denom_f1 = p.sum().item() + t.sum().item()
        ious[CLASS_NAMES[cls_id]] = round(inter / union, 4) if union > 0 else 0.0
        f1s[CLASS_NAMES[cls_id]] = round((2.0 * inter) / denom_f1, 4) if denom_f1 > 0 else 0.0
    return ious, f1s


def train_cadastral_model(args):
    images_dir = Path(args.images_dir)
    masks_dir = Path(args.masks_dir)

    if args.geotiff and args.geojson:
        rasterize_landscan_export(Path(args.geotiff), Path(args.geojson), images_dir, masks_dir)
    elif args.demo_synthetic:
        generate_demo_synthetic_tiles(images_dir, masks_dir)

    image_paths = sorted(images_dir.glob("*.png"))
    mask_paths = [masks_dir / p.name for p in image_paths]
    valid_pairs = [(ip, mp) for ip, mp in zip(image_paths, mask_paths) if mp.exists()]
    if not valid_pairs:
        raise FileNotFoundError(f"No matching PNG image/mask pairs found in {images_dir} and {masks_dir}")

    train_tf = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    val_tf = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    ips, mps = zip(*valid_pairs)
    full_ds = CadastralTileDataset(list(ips), list(mps), transform=train_tf)
    n_val = max(1, int(0.15 * len(full_ds)))
    n_train = max(1, len(full_ds) - n_val)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    val_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.UnetPlusPlus(encoder_name=args.encoder, encoder_weights="imagenet", in_channels=3, classes=4).to(device)

    dice_loss = smp.losses.DiceLoss(mode="multiclass")
    ce_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_bldg_iou = -1.0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = 0.5 * dice_loss(logits, masks) + 0.5 * ce_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        all_preds, all_targets = [], []
        with torch.inference_mode():
            for imgs, masks in val_loader:
                logits = model(imgs.to(device))
                all_preds.append(torch.argmax(logits, dim=1).cpu())
                all_targets.append(masks)

        preds_cat = torch.cat(all_preds, dim=0)
        targets_cat = torch.cat(all_targets, dim=0)
        ious, f1s = compute_class_metrics(preds_cat, targets_cat)
        print(f"Epoch {epoch}/{args.epochs} | Loss={train_loss/len(train_loader):.4f} | IoU={ious} | F1={f1s}")

        if ious["Building"] >= best_bldg_iou:
            best_bldg_iou = ious["Building"]
            torch.save({"encoder_name": args.encoder, "state_dict": model.state_dict()}, out_path)
            print(f"  Saved best checkpoint -> {out_path} (Building IoU={best_bldg_iou})")

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hf_repo, exist_ok=True)
        api.upload_file(path_or_fileobj=str(out_path), path_in_repo=out_path.name, repo_id=args.hf_repo)
        print(f"Uploaded {out_path.name} to Hugging Face Hub: {args.hf_repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune LandScan 4-class Cadastral AI model.")
    parser.add_argument("--images-dir", default="training_data/images")
    parser.add_argument("--masks-dir", default="training_data/masks")
    parser.add_argument("--geotiff", default="", help="Optional GeoTIFF path for LandScan active-learning export")
    parser.add_argument("--geojson", default="", help="Optional verified GeoJSON path exported from LandScan")
    parser.add_argument("--demo-synthetic", action="store_true", help="Generate synthetic tiles for quick test training")
    parser.add_argument("--encoder", default="mit_b3", help="SMP encoder backbone (e.g. mit_b3, resnet34)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output", default="weights/landscan_cadastral_best.pt")
    parser.add_argument("--hf-repo", default="", help="Optional Hugging Face repo ID to upload weights")
    train_cadastral_model(parser.parse_args())
