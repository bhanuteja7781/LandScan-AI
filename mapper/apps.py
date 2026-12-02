import logging
import sys
from django.apps import AppConfig

logger = logging.getLogger(__name__)


class MapperConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "mapper"

    def ready(self):
        # Skip MongoDB initialization during management commands like makemigrations/migrate
        if any(cmd in sys.argv for cmd in ("makemigrations", "migrate", "collectstatic")):
            return

        try:
            from .mongo import get_db

            db = get_db()
            db.users.create_index([("username", 1)])
            db.users.create_index([("email", 1)])
            db.surveys.create_index([("owner_id", 1), ("created_at", -1)])
            db.parcels.create_index([("survey_id", 1), ("feature_type", 1)])
            db.parcels.create_index([("geometry", "2dsphere")])

            # Recover any scans left in PROCESSING if the server restarted
            stuck = list(db.surveys.find({"status": "PROCESSING"}, {"_id": 1}))
            for doc in stuck:
                sid = doc["_id"]
                has_parcels = db.parcels.find_one({"survey_id": sid}, {"_id": 1}) is not None
                if has_parcels:
                    db.surveys.update_one(
                        {"_id": sid},
                        {"$set": {"status": "COMPLETED", "error_message": ""}},
                    )
                else:
                    db.surveys.update_one(
                        {"_id": sid},
                        {
                            "$set": {
                                "status": "FAILED",
                                "error_message": "Server restarted while scan was processing. Click Retry.",
                            }
                        },
                    )
        except Exception as e:
            logger.debug(f"MongoDB startup index/cleanup skipped: {e}")
