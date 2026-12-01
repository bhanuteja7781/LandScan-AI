"""
Thread-safe singleton model loader for PyTorch Semantic Segmentation.
Architecture: DeepLabV3+ with ResNet-34 backbone.
Classes: 0=Background, 1=PARCEL, 2=BUILDING, 3=ROAD.
"""

import logging
import threading
from pathlib import Path
import torch
import segmentation_models_pytorch as smp
from django.conf import settings

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_SEG_MODEL = None
_SAM_MODEL = None
_DEVICE = None
HAS_CUSTOM_WEIGHTS = False


def get_device() -> torch.device:
    """
    Returns the primary compute device (CUDA GPU if available, else CPU).
    """
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE


def get_segmentation_model():
    """
    Thread-safe singleton accessor that returns (model, device).
    Initializes DeepLabV3Plus with ResNet34 encoder.
    If custom weights (weights/parcel_seg_model.pth) exist, loads them and sets HAS_CUSTOM_WEIGHTS=True.
    """
    global _SEG_MODEL, HAS_CUSTOM_WEIGHTS

    if _SEG_MODEL is not None:
        return _SEG_MODEL, get_device()

    with _MODEL_LOCK:
        if _SEG_MODEL is not None:
            return _SEG_MODEL, get_device()

        device = get_device()
        base_dir = getattr(settings, "BASE_DIR", Path.cwd())
        weights_path = Path(base_dir) / "weights" / "parcel_seg_model.pth"

        logger.info(f"Initializing DeepLabV3Plus model on device: {device}")

        # Initialize DeepLabV3+ model
        try:
            model = smp.DeepLabV3Plus(
                encoder_name="resnet34",
                encoder_weights="imagenet" if not weights_path.exists() else None,
                in_channels=3,
                classes=4,
            )
        except Exception as e:
            logger.warning(
                f"Failed to load ImageNet encoder weights ({e}). Initializing with uninitialized encoder."
            )
            model = smp.DeepLabV3Plus(
                encoder_name="resnet34",
                encoder_weights=None,
                in_channels=3,
                classes=4,
            )

        # Check for custom fine-tuned weights
        if weights_path.exists() and weights_path.is_file():
            try:
                state_dict = torch.load(weights_path, map_location=device, weights_only=True)
                model.load_state_dict(state_dict)
                HAS_CUSTOM_WEIGHTS = True
                logger.info(f"Loaded custom cadastral weights from {weights_path}")
            except Exception as e:
                logger.error(f"Failed to load custom weights from {weights_path}: {e}")
                HAS_CUSTOM_WEIGHTS = False
        else:
            HAS_CUSTOM_WEIGHTS = False
            logger.info("Custom weights not found. Using pretrained neural backbone with adaptive CV feature blending.")

        model.to(device)
        model.eval()
        _SEG_MODEL = model
        return _SEG_MODEL, device


def reload_segmentation_model():
    """
    Clears the cached singleton model and reloads from disk (picking up newly trained weights).
    """
    global _SEG_MODEL, HAS_CUSTOM_WEIGHTS
    with _MODEL_LOCK:
        _SEG_MODEL = None
        HAS_CUSTOM_WEIGHTS = False
    return get_segmentation_model()


def get_sam_model():
    """
    Thread-safe singleton loader for Ultralytics SAM 2.1 Tiny (sam2.1_t.pt)
    used for crisp zero-shot object isolation when custom weights are not active.
    """
    global _SAM_MODEL
    if _SAM_MODEL is not None:
        return _SAM_MODEL

    with _MODEL_LOCK:
        if _SAM_MODEL is not None:
            return _SAM_MODEL

        from ultralytics import SAM

        base_dir = getattr(settings, "BASE_DIR", Path.cwd())
        sam_weights = Path(base_dir) / "weights" / "sam2.1_t.pt"
        model_arg = str(sam_weights) if sam_weights.exists() else "sam2.1_t.pt"
        logger.info(f"Initializing SAM 2.1 Tiny model from {model_arg}")
        _SAM_MODEL = SAM(model_arg)
        return _SAM_MODEL
