"""
AI Pipeline package for Cadastral AI.
Handles deep learning semantic segmentation, sliding-window inference,
edge/morphological feature refinement, and geospatial vectorization.
"""

from .model_loader import get_segmentation_model, get_device, HAS_CUSTOM_WEIGHTS
from .inference import run_orthophoto_inference
from .vectorizer import vectorize_and_save_parcels
from .runner import process_survey_async

__all__ = [
    "get_segmentation_model",
    "get_device",
    "HAS_CUSTOM_WEIGHTS",
    "run_orthophoto_inference",
    "vectorize_and_save_parcels",
    "process_survey_async",
]
