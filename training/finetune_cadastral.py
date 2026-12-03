"""
Fine-Tuning Suite for LandScan Cadastral AI (`training/finetune_cadastral.py`).
Trains a 4-class `smp.UnetPlusPlus` (`mit_b3`) model:
  0: Background / Nodata
  1: Building
  2: Road / Pavement
  3: Land Plot / Open Ground

Supports:
  - `--dataset huggingface`: Automatic download of overhead building & road datasets
    (`hotosm/vhr-building-segmentation` -> `blanchon/INRIA-Aerial-Image-Labeling`,
     `hotosm/vhr-highway-segmentation` -> `lammtfkday/massachusetts-roads`)
    with synthetic GeoTIFF black-border nodata augmentation.
  - `--landscan-exports <dir>`: Mixes user-corrected `.tif` + `.geojson` pairs exported
    from LandScan AI with 5x oversampling.
  - `--demo-synthetic`: Quick synthetic tile generator for local dry-run testing.
"""

import argparse
import json
import random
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
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, random_split

FEATURE_TO_CLASS = {
    "BUILDING": 1,
    "ROAD": 2,
    "PARCEL": 3,
    "OPEN_LAND": 3,
}
CLASS_NAMES = ["Background", "Building", "Road", "Land Plot"]


def _extract_image_and_mask_from_hf_sample(sample: dict):
    img_obj = None
    for k in ("image", "img", "rgb", "pixel_values"):
        if k in sample and sample[k] is not None:
            img_obj = sample[k]
            break
    mask_obj = None
    for k in ("label", "mask", "segmentation", "ground_truth", "labels"):
        if k in sample and sample[k] is not None:
            mask_obj = sample[k]
            break
    if img_obj is None or mask_obj is None:
        return None, None

    img_np = np.array(img_obj.convert("RGB")) if hasattr(img_obj, "convert") else np.array(img_obj)
    if img_np.ndim == 2:
        img_np = np.stack([img_np] * 3, axis=-1)
    elif img_np.shape[-1] > 3:
        img_np = img_np[:, :, :3]

    mask_np = np.array(mask_obj)
    if mask_np.ndim == 3:
        mask_np = mask_np[:, :, 0]

    img_resized = cv2.resize(img_np.astype(np.uint8), (512, 512), interpolation=cv2.INTER_LINEAR)
    mask_resized = cv2.resize((mask_np > 0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
    return img_resized, mask_resized


def _load_hf_dataset_tiles(
    repo_candidates: list[str],
    positive_class_id: int,
    max_samples: int,
    out_images_dir: Path,
    out_masks_dir: Path,
    prefix: str,
):
    from datasets import load_dataset

    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.mkdir(parents=True, exist_ok=True)

    for repo in repo_candidates:
        saved_pairs = []
        try:
            print(f"[HF Dataset] Trying {repo} (streaming=True)...")
            ds = load_dataset(repo, split="train", streaming=True)

            # Strip auto-inferred ImageFolder ClassLabel column if present (keeps Image mask columns)
            features = getattr(ds, "features", None) or {}
            col_names = getattr(ds, "column_names", None) or []
            if "label" in col_names and "label" in features and type(features["label"]).__name__ == "ClassLabel":
                ds = ds.remove_columns(["label"])

            for idx, sample in enumerate(ds):
                if len(saved_pairs) >= max_samples:
                    break
                img_np, bin_mask = _extract_image_and_mask_from_hf_sample(sample)
                if img_np is None or np.mean(bin_mask > 0) < 0.01:
                    continue

                cls_mask = np.where(bin_mask > 0, positive_class_id, 3).astype(np.uint8)
                img_path = out_images_dir / f"{prefix}_{idx:05d}.png"
                msk_path = out_masks_dir / f"{prefix}_{idx:05d}.png"
                cv2.imwrite(str(img_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(msk_path), cls_mask)
                saved_pairs.append((img_path, msk_path))

            if saved_pairs:
                print(f"[HF Dataset] Loaded {len(saved_pairs)} tiles from {repo} ({CLASS_NAMES[positive_class_id]}).")
                return saved_pairs
            print(f"[HF Dataset] {repo} yielded 0 valid mask tiles; trying next candidate...")
        except Exception as exc:
            print(f"[HF Dataset] {repo} failed ({exc}); trying next candidate...")

    print(f"[HF Dataset] Warning: No dataset available for {prefix}; continuing with remaining sources.")
    return []


def rasterize_landscan_export(tif_path: Path, geojson_path: Path, out_images_dir: Path, out_masks_dir: Path, tile_size: int = 512):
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
        for cls_id in (3, 2, 1):
            if shapes_by_cls[cls_id]:
                burned = rasterio.features.rasterize(
                    shapes_by_cls[cls_id],
                    out_shape=(h, w),
                    transform=transform,
                    fill=0,
                    dtype=np.uint8,
                )
                mask[burned > 0] = cls_id

    pairs = []
    stem = tif_path.stem
    for y in range(0, max(1, h - tile_size + 1), tile_size):
        for x in range(0, max(1, w - tile_size + 1), tile_size):
            img_tile = rgb[y : y + tile_size, x : x + tile_size]
            msk_tile = mask[y : y + tile_size, x : x + tile_size]
            if img_tile.shape[:2] != (tile_size, tile_size) or np.mean(msk_tile > 0) < 0.05:
                continue
            ip = out_images_dir / f"export_{stem}_{y}_{x}.png"
            mp = out_masks_dir / f"export_{stem}_{y}_{x}.png"
            cv2.imwrite(str(ip), cv2.cvtColor(img_tile, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mp), msk_tile)
            pairs.append((ip, mp))
    print(f"[LandScan Export] Sliced {len(pairs)} tiles from {tif_path.name}.")
    return pairs


def generate_demo_synthetic_tiles(out_images_dir: Path, out_masks_dir: Path, num_tiles: int = 12, tile_size: int = 512):
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pairs = []
    for i in range(num_tiles):
        img = np.full((tile_size, tile_size, 3), (110, 125, 95), dtype=np.uint8)
        msk = np.full((tile_size, tile_size), 3, dtype=np.uint8)
        ry = int(rng.integers(120, 340))
        img[ry : ry + 48, :] = (75, 78, 82)
        msk[ry : ry + 48, :] = 2
        for _ in range(4):
            bx, by = int(rng.integers(20, 400)), int(rng.integers(20, 400))
            bw, bh = int(rng.integers(45, 95)), int(rng.integers(45, 95))
            color = (185, 110, 85) if rng.random() > 0.5 else (205, 205, 200)
            img[by : by + bh, bx : bx + bw] = color
            msk[by : by + bh, bx : bx + bw] = 1
        ip = out_images_dir / f"demo_{i:03d}.png"
        mp = out_masks_dir / f"demo_{i:03d}.png"
        cv2.imwrite(str(ip), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mp), msk)
        pairs.append((ip, mp))
    print(f"[Dataset] Generated {len(pairs)} synthetic cadastral tiles.")
    return pairs


def apply_synthetic_nodata_border(img: np.ndarray, mask: np.ndarray, prob: float = 0.35):
    """
    Randomly masks out L-shaped or rotated edge strips as Class 0 (Background/Nodata)
    with pure black RGB (0, 0, 0) so the model learns to ignore clipped GeoTIFF borders.
    """
    if random.random() > prob:
        return img, mask
    h, w, _ = img.shape
    out_img = img.copy()
    out_msk = mask.copy()

    if random.random() < 0.5:
        # L-shaped border padding
        pad_x = random.randint(24, w // 4)
        pad_y = random.randint(24, h // 4)
        if random.random() < 0.5:
            out_img[:pad_y, :] = 0
            out_msk[:pad_y, :] = 0
            out_img[:, :pad_x] = 0
            out_msk[:, :pad_x] = 0
        else:
            out_img[-pad_y:, :] = 0
            out_msk[-pad_y:, :] = 0
            out_img[:, -pad_x:] = 0
            out_msk[:, -pad_x:] = 0
    else:
        # Diagonal rotated corner wedge
        pts = np.array([[0, 0], [random.randint(w // 3, w), 0], [0, random.randint(h // 3, h)]], dtype=np.int32)
        cv2.fillPoly(out_img, [pts], (0, 0, 0))
        cv2.fillPoly(out_msk, [pts], 0)
    return out_img, out_msk


class CadastralTileDataset(Dataset):
    def __init__(self, pairs: list[tuple[Path, Path]], transform=None, nodata_aug: bool = False):
        self.pairs = pairs
        self.transform = transform
        self.nodata_aug = nodata_aug

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_p, msk_p = self.pairs[idx]
        img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if self.nodata_aug:
            img, mask = apply_synthetic_nodata_border(img, mask)
        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            return aug["image"], aug["mask"].long()
        return torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0, torch.from_numpy(mask).long()


class BoundaryAwareCadastralLoss(nn.Module):
    """
    Combines CrossEntropy + Multi-Class Dice + Morphological Edge Loss
    (2.5x weight on Building/Road boundary pixels for crisp architectural walls).
    """

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(reduction="none")
        self.dice = smp.losses.DiceLoss(mode="multiclass")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        fg = ((targets == 1) | (targets == 2)).float().unsqueeze(1)
        dilated = F.max_pool2d(fg, kernel_size=5, stride=1, padding=2)
        eroded = -F.max_pool2d(-fg, kernel_size=5, stride=1, padding=2)
        edges = (dilated - eroded).squeeze(1) > 0.5

        ce_map = self.ce(logits, targets)
        weights = torch.where(edges, torch.tensor(2.5, device=logits.device), torch.tensor(1.0, device=logits.device))
        weighted_ce = (ce_map * weights).mean()
        return 0.5 * weighted_ce + 0.5 * self.dice(logits, targets)


def compute_class_metrics(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 4):
    ious = {}
    for cls_id in range(num_classes):
        p = preds == cls_id
        t = targets == cls_id
        inter = (p & t).sum().item()
        union = (p | t).sum().item()
        ious[CLASS_NAMES[cls_id]] = round(inter / union, 4) if union > 0 else 0.0
    return ious


def train_cadastral_model(args):
    images_dir = Path(args.images_dir)
    masks_dir = Path(args.masks_dir)
    all_pairs: list[tuple[Path, Path]] = []

    if args.dataset == "huggingface":
        bldg_pairs = _load_hf_dataset_tiles(
            ["hotosm/vhr-building-segmentation", "blanchon/INRIA-Aerial-Image-Labeling"],
            positive_class_id=1,
            max_samples=args.max_buildings,
            out_images_dir=images_dir,
            out_masks_dir=masks_dir,
            prefix="hf_bldg",
        )
        road_pairs = _load_hf_dataset_tiles(
            [
                "hotosm/vhr-highway-segmentation",
                "blanchon/Massachusetts_Roads",
                "dgural/massachusetts-roads",
                "nateraw/massachusetts-roads",
                "lammtfkday/massachusetts-roads",
            ],
            positive_class_id=2,
            max_samples=args.max_roads,
            out_images_dir=images_dir,
            out_masks_dir=masks_dir,
            prefix="hf_road",
        )
        all_pairs.extend(bldg_pairs + road_pairs)
    elif args.demo_synthetic:
        all_pairs.extend(generate_demo_synthetic_tiles(images_dir, masks_dir, num_tiles=args.max_buildings))
    else:
        ips = sorted(images_dir.glob("*.png"))
        all_pairs.extend([(ip, masks_dir / ip.name) for ip in ips if (masks_dir / ip.name).exists()])

    if args.landscan_exports:
        exp_dir = Path(args.landscan_exports)
        for tif_p in sorted(exp_dir.glob("*.tif*")):
            gj_p = tif_p.with_suffix(".geojson")
            if gj_p.exists():
                exp_pairs = rasterize_landscan_export(tif_p, gj_p, images_dir, masks_dir)
                all_pairs.extend(exp_pairs * 5)  # 5x oversampling for user-corrected exports

    if not all_pairs:
        raise RuntimeError("No training samples found. Pass --dataset huggingface, --demo-synthetic, or --images-dir.")

    train_tf = A.Compose([
        A.RandomResizedCrop(size=(512, 512), scale=(0.75, 1.0), p=0.5),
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

    random.shuffle(all_pairs)
    n_val = max(1, int(0.15 * len(all_pairs)))
    n_train = max(1, len(all_pairs) - n_val)
    train_pairs, val_pairs = all_pairs[:n_train], all_pairs[n_train:] if n_val < len(all_pairs) else all_pairs[:1]

    train_ds = CadastralTileDataset(train_pairs, transform=train_tf, nodata_aug=True)
    val_ds = CadastralTileDataset(val_pairs, transform=val_tf, nodata_aug=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_weights = None if args.no_pretrained_encoder else "imagenet"
    model = smp.UnetPlusPlus(encoder_name=args.encoder, encoder_weights=encoder_weights, in_channels=3, classes=4).to(device)

    criterion = BoundaryAwareCadastralLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / "landscan_cadastral_best.pt"
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        scheduler.step()

        model.eval()
        all_preds, all_targets = [], []
        with torch.inference_mode():
            for imgs, masks in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs.to(device))
                all_preds.append(torch.argmax(logits, dim=1).cpu())
                all_targets.append(masks)

        ious = compute_class_metrics(torch.cat(all_preds, dim=0), torch.cat(all_targets, dim=0))
        mean_fg_iou = round((ious["Building"] + ious["Road"] + ious["Land Plot"]) / 3.0, 4)
        print(f"Epoch {epoch}/{args.epochs} | Loss={train_loss/len(train_loader):.4f} | IoU={ious}")

        if mean_fg_iou >= best_score:
            best_score = mean_fg_iou
            torch.save({"encoder_name": args.encoder, "state_dict": model.state_dict(), "val_iou": ious}, out_path)
            print(f"  Saved best checkpoint -> {out_path} (Mean FG IoU={best_score})")

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hf_repo, exist_ok=True)
        api.upload_file(path_or_fileobj=str(out_path), path_in_repo=out_path.name, repo_id=args.hf_repo)
        print(f"Uploaded {out_path.name} to Hugging Face Hub: {args.hf_repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune LandScan 4-class Cadastral AI model.")
    parser.add_argument("--dataset", default="local", choices=["huggingface", "local"])
    parser.add_argument("--max-buildings", type=int, default=2500)
    parser.add_argument("--max-roads", type=int, default=1500)
    parser.add_argument("--images-dir", default="training_data/images")
    parser.add_argument("--masks-dir", default="training_data/masks")
    parser.add_argument("--landscan-exports", default="", help="Dir of .tif + .geojson exports (5x oversampled)")
    parser.add_argument("--demo-synthetic", action="store_true")
    parser.add_argument("--no-pretrained-encoder", action="store_true")
    parser.add_argument("--encoder", default="mit_b3")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-dir", default="weights")
    parser.add_argument("--hf-repo", default="")
    train_cadastral_model(parser.parse_args())
