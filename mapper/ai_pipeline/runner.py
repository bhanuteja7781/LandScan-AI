"""
Asynchronous and Synchronous Pipeline Execution Runner.
Resolves the AI worker URL in priority order:
  1. MongoDB `db.system_config.find_one({"_id": "ai_worker"})["url"]` (dynamic Colab/Cloudflare tunnel)
  2. `settings.AI_WORKER_URL` (or `settings.HF_WORKER_URL`) from environment
  3. Local SAM 2.1 inference fallback (if PyTorch/Ultralytics/Rasterio are installed)
"""

import logging
import threading
import traceback
from pathlib import Path

import requests
from django.conf import settings

from mapper.mongo import get_db

logger = logging.getLogger(__name__)


def _resolve_worker_url(db) -> str:
    try:
        cfg = db.system_config.find_one({"_id": "ai_worker"})
        if cfg and cfg.get("url"):
            return str(cfg["url"]).strip().rstrip("/")
    except Exception as exc:
        logger.warning(f"Could not read ai_worker config from MongoDB: {exc}")

    return (
        getattr(settings, "AI_WORKER_URL", "")
        or getattr(settings, "HF_WORKER_URL", "")
    ).strip().rstrip("/")


def _dispatch_to_worker(survey_id: str, survey_doc: dict, base_worker_url: str):
    ortho_path = Path(settings.MEDIA_ROOT) / survey_doc["orthophoto_path"]
    if not ortho_path.exists():
        raise FileNotFoundError(f"Orthophoto not found at {ortho_path}")

    worker_url = f"{base_worker_url}/process-survey"
    headers = {}
    if getattr(settings, "WORKER_SECRET_KEY", ""):
        headers["X-Worker-Secret"] = settings.WORKER_SECRET_KEY

    logger.info(f"Dispatching survey {survey_id} to remote AI worker: {worker_url}")
    with open(ortho_path, "rb") as f:
        resp = requests.post(
            worker_url,
            data={"survey_id": survey_id},
            files={"orthophoto": (ortho_path.name, f, "image/tiff")},
            headers=headers,
            timeout=300,
        )

    if resp.status_code != 200:
        raise RuntimeError(f"AI Worker returned HTTP {resp.status_code}: {resp.text[:300]}")

    logger.info(f"Remote AI worker completed survey {survey_id}: {resp.text[:200]}")


def _run_survey_task(survey_id):
    sid = str(survey_id)
    db = get_db()
    try:
        survey_doc = db.surveys.find_one({"_id": sid})
        if not survey_doc:
            raise ValueError(f"Survey {sid} not found in MongoDB.")

        db.surveys.update_one(
            {"_id": sid},
            {"$set": {"status": "PROCESSING", "error_message": ""}},
        )

        worker_url = _resolve_worker_url(db)
        if worker_url:
            try:
                _dispatch_to_worker(sid, survey_doc, worker_url)
                return
            except requests.exceptions.RequestException as net_exc:
                logger.warning(f"Remote AI worker unreachable ({net_exc}); checking local fallback...")
                try:
                    from ai_worker.cadastral_engine import process_geotiff_cadastral  # noqa: F401
                except ImportError:
                    raise RuntimeError(
                        "AI Worker is currently offline or its tunnel expired. "
                        "Re-run Cell 3 in LandScan_Colab_Worker.ipynb and click Retry."
                    )

        # Local fallback (only available when full AI dependencies are installed)
        try:
            from ai_worker.cadastral_engine import process_geotiff_cadastral
        except ImportError:
            raise RuntimeError(
                "AI Worker is currently offline. Start the Colab worker cell and retry."
            )

        logger.info(f"Started local Cadastral AI processing for survey {sid}")
        ortho_path = Path(settings.MEDIA_ROOT) / survey_doc["orthophoto_path"]
        bounds, preview_url, parcel_docs = process_geotiff_cadastral(ortho_path, sid)

        db.parcels.delete_many({"survey_id": sid})
        if parcel_docs:
            db.parcels.insert_many(parcel_docs)

        db.surveys.update_one(
            {"_id": sid},
            {
                "$set": {
                    "status": "COMPLETED",
                    "error_message": "",
                    "bounds": bounds,
                    "preview_url": preview_url,
                }
            },
        )
        print(f"[AI Pipeline] COMPLETED survey {sid}: {len(parcel_docs)} features extracted.", flush=True)

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {str(exc)}\n{traceback.format_exc()}"
        print(f"[AI Pipeline] FAILED survey {sid}: {err_msg}", flush=True)
        logger.error(f"Error processing survey {sid}: {err_msg}")
        try:
            db.surveys.update_one(
                {"_id": sid},
                {"$set": {"status": "FAILED", "error_message": str(exc)}},
            )
        except Exception as inner_exc:
            logger.critical(f"Failed to record FAILED status for survey {sid}: {inner_exc}")


def process_survey_async(survey_id) -> threading.Thread:
    sid = str(survey_id)
    thread = threading.Thread(
        target=_run_survey_task,
        args=(sid,),
        name=f"SurveyWorker-{sid}",
        daemon=True,
    )
    thread.start()
    return thread


def process_survey_sync(survey_id):
    _run_survey_task(str(survey_id))
