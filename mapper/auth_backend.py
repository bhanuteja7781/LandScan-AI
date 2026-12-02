"""
Permanent MongoDB Atlas Authentication Backend.
Authenticates users against `db.users` in MongoDB Atlas and lazily provisions/syncs
the local Django SQLite `User` row so user accounts survive Render container restarts.
"""

import re
from django.contrib.auth.backends import BaseBackend
from django.contrib.auth.hashers import check_password
from django.contrib.auth.models import User

from .models import SurveyorProfile
from .mongo import get_db


class MongoAuthBackend(BaseBackend):
    def authenticate(self, request, username=None, password=None, **kwargs):
        if not username or not password:
            return None

        identifier = username.strip()
        if not identifier:
            return None

        try:
            db = get_db()
            pattern = re.compile(f"^{re.escape(identifier)}$", re.IGNORECASE)
            mongo_user = db.users.find_one(
                {"$or": [{"username": pattern}, {"email": pattern}]}
            )
        except Exception:
            return None

        if not mongo_user:
            return None

        password_hash = mongo_user.get("password_hash", "")
        if not password_hash or not check_password(password, password_hash):
            return None

        canonical_username = mongo_user["username"]
        email = mongo_user.get("email", "")
        full_name = (mongo_user.get("full_name") or "").strip()
        name_parts = full_name.split(None, 1)
        first_name = name_parts[0] if len(name_parts) > 0 else ""
        last_name = name_parts[1] if len(name_parts) > 1 else ""

        user, _ = User.objects.get_or_create(
            username=canonical_username,
            defaults={
                "email": email,
                "first_name": first_name,
                "last_name": last_name,
            },
        )
        # Keep local SQLite User synced with MongoDB
        changed = False
        if user.password != password_hash:
            user.password = password_hash
            changed = True
        if email and user.email != email:
            user.email = email
            changed = True
        if full_name and (user.first_name != first_name or user.last_name != last_name):
            user.first_name = first_name
            user.last_name = last_name
            changed = True
        if changed:
            user.save()

        org = mongo_user.get("organization", "")
        if org:
            profile, _ = SurveyorProfile.objects.get_or_create(user=user)
            if profile.organization != org:
                profile.organization = org
                profile.save(update_fields=["organization"])

        return user

    def get_user(self, user_id):
        return User.objects.filter(pk=user_id).first()
