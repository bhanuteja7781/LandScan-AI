"""
Views and REST API endpoints for LandScan AI.
- Authentication & User Profiles: Django SQLite (`User`, `SurveyorProfile`).
- Drone Surveys & Extracted Parcels: MongoDB Atlas (`db.surveys`, `db.parcels` with 2dsphere).
"""

import json
import math
import os
import re
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pyproj
import shapely.geometry
from shapely.ops import transform as shapely_transform

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout, update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from rest_framework import status
from rest_framework.decorators import api_view, parser_classes, permission_classes
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from .ai_pipeline.runner import process_survey_async
from .models import SurveyorProfile
from .mongo import get_db

VALID_FEATURE_TYPES = {"PARCEL", "BUILDING", "ROAD", "OPEN_LAND"}


def _compute_utm_metrics_geojson(geom_dict: dict):
    """
    Computes accurate area (m^2) and perimeter (m) from a GeoJSON Polygon dict
    by projecting into its local UTM zone via PyProj.
    """
    poly_4326 = shapely.geometry.shape(geom_dict)
    centroid = poly_4326.centroid
    lon, lat = centroid.x, centroid.y
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
    utm_epsg = 32600 + zone if lat >= 0 else 32700 + zone
    transformer = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    poly_utm = shapely_transform(transformer.transform, poly_4326)
    return round(float(poly_utm.area), 2), round(float(poly_utm.length), 2)


def _parcel_doc_to_geojson_feature(doc: dict) -> dict:
    updated_at = doc.get("updated_at")
    updated_iso = updated_at.isoformat() if hasattr(updated_at, "isoformat") else str(updated_at or "")
    return {
        "id": doc["_id"],
        "type": "Feature",
        "geometry": doc["geometry"],
        "properties": {
            "parcel_code": doc.get("parcel_code", ""),
            "feature_type": doc.get("feature_type", "PARCEL"),
            "area_sqm": doc.get("area_sqm", 0.0),
            "perimeter_m": doc.get("perimeter_m", 0.0),
            "confidence_score": doc.get("confidence_score", 0.0),
            "has_topology_error": doc.get("has_topology_error", False),
            "is_verified": doc.get("is_verified", False),
            "updated_at": updated_iso,
        },
    }


# -----------------------------------------------------------------------------
# Public Landing & Authentication Views
# -----------------------------------------------------------------------------
def landing_view(request):
    """
    Flagship public landing page at /.
    Authenticated users go straight to /workspace/.
    """
    if request.user.is_authenticated:
        return redirect("mapper:dashboard")
    return render(request, "mapper/landing.html")


def _upsert_mongo_user(user: User, organization: str = ""):
    """
    Syncs a Django User into MongoDB `db.users` so accounts survive Render SQLite resets.
    """
    try:
        db = get_db()
        pattern = re.compile(f"^{re.escape(user.username)}$", re.IGNORECASE)
        full_name = user.get_full_name().strip()
        update_doc = {
            "username": user.username,
            "email": user.email or "",
            "full_name": full_name,
            "password_hash": user.password,
        }
        if organization is not None:
            update_doc["organization"] = organization
        db.users.update_one(
            {"username": pattern},
            {
                "$set": update_doc,
                "$setOnInsert": {
                    "_id": str(uuid.uuid4()),
                    "created_at": datetime.now(timezone.utc),
                },
            },
            upsert=True,
        )
    except Exception:
        pass


def demo_login_view(request):
    """
    One-click demo workspace entry.
    """
    user = authenticate(request, username="demo", password="Demo@1234")
    if user is not None:
        login(request, user)
        return redirect("mapper:dashboard")
    return redirect("mapper:login")


def login_view(request):
    """
    Login page supporting username or email login.
    """
    if request.user.is_authenticated:
        return redirect("mapper:dashboard")

    error = None
    if request.method == "POST":
        identifier = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")

        user = authenticate(request, username=identifier, password=password)
        if user is None and "@" in identifier:
            matched_user = User.objects.filter(email__iexact=identifier).first()
            if matched_user:
                user = authenticate(request, username=matched_user.username, password=password)

        if user is not None:
            profile, _ = SurveyorProfile.objects.get_or_create(user=user)
            _upsert_mongo_user(user, profile.organization)
            login(request, user)
            next_url = request.GET.get("next") or "mapper:dashboard"
            return redirect(next_url)
        else:
            error = "Invalid username/email or password."

    return render(request, "mapper/login.html", {"error": error})


def register_view(request):
    """
    Sign-up page creating a User + SurveyorProfile and auto-logging in.
    """
    if request.user.is_authenticated:
        return redirect("mapper:dashboard")

    error = None
    form_data = {}
    if request.method == "POST":
        full_name = request.POST.get("full_name", "").strip()
        username = request.POST.get("username", "").strip()
        email = request.POST.get("email", "").strip()
        organization = request.POST.get("organization", "").strip()
        password = request.POST.get("password", "")
        confirm_password = request.POST.get("confirm_password", "")

        form_data = {
            "full_name": full_name,
            "username": username,
            "email": email,
            "organization": organization,
        }

        db = get_db()
        uname_exists = User.objects.filter(username__iexact=username).exists() or (
            db.users.find_one({"username": re.compile(f"^{re.escape(username)}$", re.IGNORECASE)}, {"_id": 1}) is not None
        )
        email_exists = bool(email) and (
            User.objects.filter(email__iexact=email).exists()
            or db.users.find_one({"email": re.compile(f"^{re.escape(email)}$", re.IGNORECASE)}, {"_id": 1}) is not None
        )

        if not username or not password:
            error = "Username and password are required."
        elif password != confirm_password:
            error = "Passwords do not match."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif uname_exists:
            error = "That username is already taken."
        elif email_exists:
            error = "An account with this email already exists."
        else:
            name_parts = full_name.split(None, 1)
            first_name = name_parts[0] if len(name_parts) > 0 else ""
            last_name = name_parts[1] if len(name_parts) > 1 else ""

            user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
                first_name=first_name,
                last_name=last_name,
            )
            profile, _ = SurveyorProfile.objects.get_or_create(user=user)
            profile.organization = organization
            profile.save()

            _upsert_mongo_user(user, organization)

            login(request, user)
            return redirect("mapper:dashboard")

    return render(request, "mapper/register.html", {"error": error, "form_data": form_data})


def logout_view(request):
    """
    Logs out the current user and redirects to the public landing page.
    """
    logout(request)
    return redirect("mapper:landing")


@login_required
def account_view(request):
    """
    My Scans & Profile page: edit profile details and manage user's MongoDB surveys.
    """
    profile, _ = SurveyorProfile.objects.get_or_create(user=request.user)
    db = get_db()

    if request.method == "POST":
        action = request.POST.get("action", "update_profile")

        if action == "delete_survey":
            survey_id = request.POST.get("survey_id", "").strip()
            survey = db.surveys.find_one({"_id": survey_id, "owner_id": request.user.id})
            if not survey:
                raise Http404("Survey not found.")
            title = survey.get("title", "Survey")
            db.parcels.delete_many({"survey_id": survey_id})
            db.surveys.delete_one({"_id": survey_id, "owner_id": request.user.id})
            messages.success(request, f"Deleted survey '{title}'.")
            return redirect(f"{reverse('mapper:account')}#scans")

        if action == "change_password":
            current_password = request.POST.get("current_password", "")
            new_password = request.POST.get("new_password", "")
            confirm_new_password = request.POST.get("confirm_new_password", "")

            if not request.user.check_password(current_password):
                messages.error(request, "Current password is incorrect.")
            elif len(new_password) < 6:
                messages.error(request, "New password must be at least 6 characters.")
            elif new_password != confirm_new_password:
                messages.error(request, "New passwords do not match.")
            else:
                request.user.set_password(new_password)
                request.user.save()
                _upsert_mongo_user(request.user, profile.organization)
                update_session_auth_hash(request, request.user)
                messages.success(request, "Password updated successfully.")
            return redirect(f"{reverse('mapper:account')}#security")

        # Update profile
        full_name = request.POST.get("full_name", "").strip()
        email = request.POST.get("email", "").strip()
        organization = request.POST.get("organization", "").strip()

        name_parts = full_name.split(None, 1)
        request.user.first_name = name_parts[0] if len(name_parts) > 0 else ""
        request.user.last_name = name_parts[1] if len(name_parts) > 1 else ""
        request.user.email = email
        request.user.save(update_fields=["first_name", "last_name", "email"])

        profile.organization = organization
        profile.save()
        _upsert_mongo_user(request.user, organization)
        messages.success(request, "Workspace profile updated.")
        return redirect(f"{reverse('mapper:account')}#profile")

    surveys = list(db.surveys.find({"owner_id": request.user.id}).sort("created_at", -1))
    survey_ids = [s["_id"] for s in surveys]
    counts_map = {}
    if survey_ids:
        agg = db.parcels.aggregate(
            [
                {"$match": {"survey_id": {"$in": survey_ids}}},
                {"$group": {"_id": "$survey_id", "count": {"$sum": 1}}},
            ]
        )
        counts_map = {row["_id"]: row["count"] for row in agg}

    for s in surveys:
        s["id"] = s["_id"]
        s["feature_count"] = counts_map.get(s["_id"], 0)

    return render(
        request,
        "mapper/account.html",
        {
            "profile": profile,
            "surveys": surveys,
        },
    )


# -----------------------------------------------------------------------------
# Web-GIS Workspace Dashboard
# -----------------------------------------------------------------------------
@login_required
def dashboard_view(request):
    """
    Renders the interactive Leaflet Web-GIS workspace for the logged-in user.
    """
    profile, _ = SurveyorProfile.objects.get_or_create(user=request.user)
    db = get_db()
    surveys = list(db.surveys.find({"owner_id": request.user.id}).sort("created_at", -1))
    for s in surveys:
        s["id"] = s["_id"]

    selected_survey_id = request.GET.get("survey", "")

    return render(
        request,
        "mapper/dashboard.html",
        {
            "surveys": surveys,
            "profile": profile,
            "selected_survey_id": selected_survey_id,
        },
    )


# -----------------------------------------------------------------------------
# Protected REST APIs (MongoDB Atlas)
# -----------------------------------------------------------------------------
@api_view(["POST"])
@permission_classes([IsAuthenticated])
@parser_classes([MultiPartParser, FormParser])
def upload_survey_api(request):
    """
    Accepts orthophoto GeoTIFF (.tif / .tiff) and title.
    Creates a survey document in MongoDB Atlas and triggers async AI pipeline.
    """
    title = request.data.get("title", "").strip()
    orthophoto = request.FILES.get("orthophoto")

    if not title:
        return Response(
            {"error": "Survey title is required."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    if not orthophoto:
        return Response(
            {"error": "GeoTIFF orthophoto file (.tif / .tiff) is required."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    file_name = orthophoto.name.lower()
    if not (file_name.endswith(".tif") or file_name.endswith(".tiff")):
        return Response(
            {"error": "Uploaded file must be a valid GeoTIFF image (.tif or .tiff)."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    survey_id = str(uuid.uuid4())
    safe_filename = re.sub(r"[^A-Za-z0-9._-]+", "_", orthophoto.name)
    rel_ortho_path = f"surveys/orthophotos/{survey_id}_{safe_filename}"
    abs_ortho_path = Path(settings.MEDIA_ROOT) / rel_ortho_path
    abs_ortho_path.parent.mkdir(parents=True, exist_ok=True)

    with open(abs_ortho_path, "wb+") as dest:
        for chunk in orthophoto.chunks():
            dest.write(chunk)

    db = get_db()
    db.surveys.insert_one(
        {
            "_id": survey_id,
            "owner_id": request.user.id,
            "title": title,
            "orthophoto_path": rel_ortho_path,
            "preview_url": "",
            "bounds": None,
            "status": "PENDING",
            "error_message": "",
            "created_at": datetime.now(timezone.utc),
        }
    )

    process_survey_async(survey_id)

    return Response(
        {
            "id": survey_id,
            "title": title,
            "status": "PENDING",
        },
        status=status.HTTP_201_CREATED,
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def survey_status_api(request, pk):
    """
    Returns survey status, error_message, preview_url, Leaflet bounds, and summary metrics.
    """
    db = get_db()
    sid = str(pk)
    survey = db.surveys.find_one({"_id": sid, "owner_id": request.user.id})
    if not survey:
        return Response({"error": "Survey not found."}, status=status.HTTP_404_NOT_FOUND)

    agg = list(
        db.parcels.aggregate(
            [
                {"$match": {"survey_id": sid}},
                {
                    "$group": {
                        "_id": None,
                        "total_parcels": {"$sum": {"$cond": [{"$eq": ["$feature_type", "PARCEL"]}, 1, 0]}},
                        "total_buildings": {"$sum": {"$cond": [{"$eq": ["$feature_type", "BUILDING"]}, 1, 0]}},
                        "total_roads": {"$sum": {"$cond": [{"$eq": ["$feature_type", "ROAD"]}, 1, 0]}},
                        "verified_parcels": {"$sum": {"$cond": [{"$eq": ["$is_verified", True]}, 1, 0]}},
                        "topology_conflicts": {"$sum": {"$cond": [{"$eq": ["$has_topology_error", True]}, 1, 0]}},
                        "total_parcel_area_sqm": {
                            "$sum": {"$cond": [{"$eq": ["$feature_type", "PARCEL"]}, "$area_sqm", 0]}
                        },
                    }
                },
            ]
        )
    )
    m = agg[0] if agg else {}

    created_at = survey.get("created_at")
    created_iso = created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at or "")

    return Response(
        {
            "id": sid,
            "title": survey.get("title", ""),
            "status": survey.get("status", "PENDING"),
            "error_message": survey.get("error_message", ""),
            "preview_url": survey.get("preview_url") or None,
            "bounds": survey.get("bounds"),
            "created_at": created_iso,
            "metrics": {
                "total_parcels": int(m.get("total_parcels", 0)),
                "total_buildings": int(m.get("total_buildings", 0)),
                "total_roads": int(m.get("total_roads", 0)),
                "verified_parcels": int(m.get("verified_parcels", 0)),
                "topology_conflicts": int(m.get("topology_conflicts", 0)),
                "total_parcel_area_sqm": round(float(m.get("total_parcel_area_sqm", 0.0)), 2),
            },
        }
    )


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def retry_survey_api(request, pk):
    """
    Re-triggers the AI pipeline for a FAILED or stuck survey.
    """
    db = get_db()
    sid = str(pk)
    survey = db.surveys.find_one({"_id": sid, "owner_id": request.user.id})
    if not survey:
        return Response({"error": "Survey not found."}, status=status.HTTP_404_NOT_FOUND)

    db.surveys.update_one(
        {"_id": sid},
        {"$set": {"status": "PENDING", "error_message": ""}},
    )
    process_survey_async(sid)

    return Response({"id": sid, "status": "PENDING"})


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def survey_parcels_api(request, pk):
    """
    Returns a GeoJSON FeatureCollection of all extracted parcels for the survey.
    """
    db = get_db()
    sid = str(pk)
    survey = db.surveys.find_one({"_id": sid, "owner_id": request.user.id}, {"_id": 1})
    if not survey:
        return Response({"error": "Survey not found."}, status=status.HTTP_404_NOT_FOUND)

    docs = db.parcels.find({"survey_id": sid})
    features = [_parcel_doc_to_geojson_feature(doc) for doc in docs]
    return JsonResponse({"type": "FeatureCollection", "features": features})


@api_view(["GET", "PATCH", "DELETE"])
@permission_classes([IsAuthenticated])
@parser_classes([JSONParser])
def parcel_detail_api(request, pk):
    """
    GET: Returns single parcel GeoJSON Feature.
    PATCH: Updates edited vertex geometry and/or feature_type, recalculates
           area_sqm & perimeter_m via Shapely/PyProj, marks is_verified=True.
    DELETE: Removes false detection from MongoDB.
    """
    db = get_db()
    pid = str(pk)
    parcel = db.parcels.find_one({"_id": pid})
    if not parcel:
        return Response({"error": "Parcel not found."}, status=status.HTTP_404_NOT_FOUND)

    survey = db.surveys.find_one(
        {"_id": parcel["survey_id"], "owner_id": request.user.id},
        {"_id": 1},
    )
    if not survey:
        return Response({"error": "Parcel not found."}, status=status.HTTP_404_NOT_FOUND)

    if request.method == "GET":
        return Response(_parcel_doc_to_geojson_feature(parcel))

    if request.method == "DELETE":
        db.parcels.delete_one({"_id": pid})
        return Response(status=status.HTTP_204_NO_CONTENT)

    # PATCH update
    updates = {
        "is_verified": bool(request.data.get("is_verified", True)),
        "updated_at": datetime.now(timezone.utc),
    }

    geom_payload = request.data.get("geometry")
    if geom_payload:
        try:
            if isinstance(geom_payload, str):
                geom_payload = json.loads(geom_payload)
            poly = shapely.geometry.shape(geom_payload)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.geom_type != "Polygon":
                return Response(
                    {"error": "Edited geometry must be a valid Polygon."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            clean_geojson = shapely.geometry.mapping(poly)
            area_sqm, perim_m = _compute_utm_metrics_geojson(clean_geojson)
            updates["geometry"] = clean_geojson
            updates["area_sqm"] = area_sqm
            updates["perimeter_m"] = perim_m
        except Exception as e:
            return Response(
                {"error": f"Invalid GeoJSON geometry: {str(e)}"},
                status=status.HTTP_400_BAD_REQUEST,
            )

    feature_type = request.data.get("feature_type")
    if feature_type and feature_type in VALID_FEATURE_TYPES:
        updates["feature_type"] = feature_type

    db.parcels.update_one({"_id": pid}, {"$set": updates})
    updated_doc = db.parcels.find_one({"_id": pid})
    return Response(_parcel_doc_to_geojson_feature(updated_doc))


@api_view(["DELETE"])
@permission_classes([IsAuthenticated])
def delete_parcel_api(request, pk):
    """
    Deletes a false-positive or unwanted parcel polygon.
    """
    db = get_db()
    pid = str(pk)
    parcel = db.parcels.find_one({"_id": pid})
    if not parcel:
        return Response({"error": "Parcel not found."}, status=status.HTTP_404_NOT_FOUND)

    survey = db.surveys.find_one(
        {"_id": parcel["survey_id"], "owner_id": request.user.id},
        {"_id": 1},
    )
    if not survey:
        return Response({"error": "Parcel not found."}, status=status.HTTP_404_NOT_FOUND)

    db.parcels.delete_one({"_id": pid})
    return Response(status=status.HTTP_204_NO_CONTENT)


@csrf_exempt
@require_POST
def register_worker_api(request):
    """
    Protected by X-Worker-Secret: registers a dynamic AI worker tunnel URL
    (e.g. Google Colab + Cloudflare Tunnel) in MongoDB `db.system_config`.
    """
    expected_secret = getattr(settings, "WORKER_SECRET_KEY", "")
    provided_secret = request.headers.get("X-Worker-Secret", "")
    if expected_secret and provided_secret != expected_secret:
        return JsonResponse({"error": "Invalid worker secret."}, status=401)

    try:
        payload = json.loads(request.body.decode("utf-8")) if request.body else {}
    except Exception:
        payload = {}

    worker_url = (payload.get("url") or request.POST.get("url") or "").strip().rstrip("/")
    if not (worker_url.startswith("https://") or worker_url.startswith("http://")):
        return JsonResponse({"error": "Valid http(s) worker URL is required."}, status=400)

    db = get_db()
    db.system_config.update_one(
        {"_id": "ai_worker"},
        {"$set": {"url": worker_url, "updated_at": datetime.now(timezone.utc)}},
        upsert=True,
    )
    return JsonResponse({"status": "ok", "url": worker_url})


@login_required
def export_survey_gis(request, pk):
    """
    Exports all mapped polygons for a survey as GeoJSON (.geojson)
    or a zipped ESRI Shapefile archive (.zip).
    """
    db = get_db()
    sid = str(pk)
    survey = db.surveys.find_one({"_id": sid, "owner_id": request.user.id})
    if not survey:
        raise Http404("Survey not found.")

    export_format = request.GET.get("format", "geojson").lower()
    safe_title = re.sub(r"[^A-Za-z0-9_-]+", "_", survey.get("title", "survey")).strip("_") or "survey"

    docs = list(db.parcels.find({"survey_id": sid}))

    if export_format == "geojson":
        features = [_parcel_doc_to_geojson_feature(doc) for doc in docs]
        payload = {"type": "FeatureCollection", "features": features}
        response = HttpResponse(json.dumps(payload, indent=2), content_type="application/geo+json")
        response["Content-Disposition"] = f'attachment; filename="{safe_title}_parcels.geojson"'
        return response

    elif export_format in ("shp", "shapefile"):
        if not docs:
            return JsonResponse(
                {"error": "No extracted parcels found to export as Shapefile."},
                status=400,
            )

        rows = []
        geoms = []
        for p in docs:
            geoms.append(shapely.geometry.shape(p["geometry"]))
            rows.append(
                {
                    "parcel_id": str(p["_id"]),
                    "code": p.get("parcel_code", ""),
                    "feat_type": p.get("feature_type", "PARCEL"),
                    "area_sqm": float(p.get("area_sqm", 0.0)),
                    "perim_m": float(p.get("perimeter_m", 0.0)),
                    "conf": float(p.get("confidence_score", 0.0)),
                    "topo_err": int(bool(p.get("has_topology_error", False))),
                    "verified": int(bool(p.get("is_verified", False))),
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            shp_base = os.path.join(tmpdir, f"{safe_title}_parcels")
            try:
                import geopandas as gpd

                gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
                gdf.to_file(f"{shp_base}.shp", driver="ESRI Shapefile")
            except ImportError:
                import shapefile  # pyshp pure-Python fallback for lightweight Render web dyno

                with shapefile.Writer(shp_base) as writer:
                    writer.field("parcel_id", "C", size=40)
                    writer.field("code", "C", size=20)
                    writer.field("feat_type", "C", size=20)
                    writer.field("area_sqm", "N", decimal=2)
                    writer.field("perim_m", "N", decimal=2)
                    writer.field("conf", "N", decimal=3)
                    writer.field("topo_err", "N", decimal=0)
                    writer.field("verified", "N", decimal=0)

                    for row, geom in zip(rows, geoms):
                        rings = [list(geom.exterior.coords)] + [list(r.coords) for r in geom.interiors]
                        writer.poly(rings)
                        writer.record(
                            row["parcel_id"],
                            row["code"],
                            row["feat_type"],
                            row["area_sqm"],
                            row["perim_m"],
                            row["conf"],
                            row["topo_err"],
                            row["verified"],
                        )

                wgs84_wkt = (
                    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
                    'SPHEROID["WGS_1984",6378137,298.257223563]],'
                    'PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]]'
                )
                with open(f"{shp_base}.prj", "w", encoding="utf-8") as prj_f:
                    prj_f.write(wgs84_wkt)

            zip_path = os.path.join(tmpdir, f"{safe_title}_shapefile.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for fname in os.listdir(tmpdir):
                    if fname.endswith((".shp", ".shx", ".dbf", ".prj", ".cpg")):
                        zf.write(os.path.join(tmpdir, fname), arcname=fname)

            with open(zip_path, "rb") as f:
                zip_bytes = f.read()

        response = HttpResponse(zip_bytes, content_type="application/zip")
        response["Content-Disposition"] = f'attachment; filename="{safe_title}_shapefile.zip"'
        return response

    return JsonResponse({"error": f"Unsupported export format: {export_format}"}, status=400)
