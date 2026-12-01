"""
MongoDB Atlas client singleton for LandScan AI spatial documents.
Stores DroneSurveys (`surveys`) and ExtractedParcels (`parcels`) with native GeoJSON
and a 2dsphere geospatial index.
"""

import threading
from django.conf import settings
from pymongo import MongoClient

_MONGO_LOCK = threading.Lock()
_MONGO_CLIENT = None


def get_db():
    """
    Returns the cached PyMongo database handle (`settings.MONGODB_DB_NAME`).
    """
    global _MONGO_CLIENT
    if _MONGO_CLIENT is None:
        with _MONGO_LOCK:
            if _MONGO_CLIENT is None:
                _MONGO_CLIENT = MongoClient(
                    settings.MONGODB_URI,
                    serverSelectionTimeoutMS=5000,
                )
    return _MONGO_CLIENT[settings.MONGODB_DB_NAME]
