"""
AI Pipeline package for LandScan AI.
Uses lazy module-level __getattr__ imports so lightweight web servers (e.g. Render)
can import `mapper.ai_pipeline.runner` without loading PyTorch, Ultralytics, Rasterio, or OpenCV.
"""

__all__ = [
    "get_segmentation_model",
    "get_device",
    "HAS_CUSTOM_WEIGHTS",
    "run_orthophoto_inference",
    "vectorize_and_save_parcels",
    "process_survey_async",
    "process_survey_sync",
]


def __getattr__(name):
    if name in ("get_segmentation_model", "get_device", "HAS_CUSTOM_WEIGHTS"):
        from . import model_loader
        return getattr(model_loader, name)
    if name == "run_orthophoto_inference":
        from .inference import run_orthophoto_inference
        return run_orthophoto_inference
    if name == "vectorize_and_save_parcels":
        from .vectorizer import vectorize_and_save_parcels
        return vectorize_and_save_parcels
    if name in ("process_survey_async", "process_survey_sync"):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
