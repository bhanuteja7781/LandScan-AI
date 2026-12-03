"""
FastAPI AI Inference Worker using `ai_worker/cadastral_engine.py`
(Domain Aerial Segmentation + Prompted SAM 2.1 + CAD Regularization + Topological Parcels).
"""

import logging
import os
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pymongo import MongoClient

from cadastral_engine import process_geotiff_cadastral

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("landscan_ai_worker")

app = FastAPI(title="LandScan Cadastral AI Worker", version="2.0.0")

_LOCK = threading.Lock()
_MONGO_CLIENT = None


def get_db():
    global _MONGO_CLIENT
    uri = os.environ.get("MONGODB_URI", "")
    if not uri:
        raise RuntimeError("MONGODB_URI environment variable is not configured.")
    db_name = os.environ.get("MONGODB_DB_NAME", "landscan_ai")
    if _MONGO_CLIENT is None:
        with _LOCK:
            if _MONGO_CLIENT is None:
                _MONGO_CLIENT = MongoClient(uri, serverSelectionTimeoutMS=5000)
    return _MONGO_CLIENT[db_name]


@app.get("/health")
def health_check():
    return {"status": "ok", "worker": "landscan-cadastral-v2"}


@app.post("/process-survey")
async def process_survey(
    survey_id: str = Form(...),
    orthophoto: UploadFile = File(...),
    x_worker_secret: str = Header(default=""),
):
    expected_secret = os.environ.get("WORKER_SECRET_KEY", "")
    if expected_secret and x_worker_secret != expected_secret:
        raise HTTPException(status_code=401, detail="Invalid worker secret.")

    db = get_db()
    db.surveys.update_one(
        {"_id": survey_id},
        {"$set": {"status": "PROCESSING", "error_message": ""}},
    )

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tif_path = Path(tmpdir) / f"{survey_id}.tif"
            with open(tif_path, "wb") as f:
                while chunk := await orthophoto.read(1024 * 1024):
                    f.write(chunk)

            t0 = time.perf_counter()
            bounds, preview_data_url, parcel_docs = process_geotiff_cadastral(tif_path, survey_id)

            db.parcels.delete_many({"survey_id": survey_id})
            if parcel_docs:
                db.parcels.insert_many(parcel_docs)

            db.surveys.update_one(
                {"_id": survey_id},
                {
                    "$set": {
                        "status": "COMPLETED",
                        "error_message": "",
                        "bounds": bounds,
                        "preview_url": preview_data_url,
                    }
                },
            )
            elapsed = round(time.perf_counter() - t0, 2)
            return {
                "status": "COMPLETED",
                "survey_id": survey_id,
                "features": len(parcel_docs),
                "elapsed_s": elapsed,
            }

    except Exception as exc:
        logger.exception(f"Worker failed for survey {survey_id}")
        db.surveys.update_one(
            {"_id": survey_id},
            {"$set": {"status": "FAILED", "error_message": str(exc)}},
        )
        raise HTTPException(status_code=500, detail=str(exc))
