"""
Django settings for cadastral_ai project.
AI-Based Automated Urban Parcel Mapping and Cadastral Feature Extraction System
Using Drone Imagery (Smart India Hackathon SIH26012).
"""

import os
import sys
import glob
from pathlib import Path
from dotenv import load_dotenv

try:
    import dj_database_url
except ImportError:
    dj_database_url = None

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# -----------------------------------------------------------------------------
# Cross-Platform GDAL & GEOS Library Auto-Detection (Windows / Linux / macOS)
# -----------------------------------------------------------------------------
if os.name == "nt":
    # 1. Check existing environment variables first
    gdal_path = os.getenv("GDAL_LIBRARY_PATH")
    geos_path = os.getenv("GEOS_LIBRARY_PATH")

    # 2. Check active Conda prefix if present
    conda_prefix = os.getenv("CONDA_PREFIX")
    if conda_prefix and os.path.isdir(conda_prefix):
        conda_bin = os.path.join(conda_prefix, "Library", "bin")
        if os.path.isdir(conda_bin):
            try:
                os.add_dll_directory(conda_bin)
            except (AttributeError, OSError):
                pass
            if not gdal_path:
                matches = glob.glob(os.path.join(conda_bin, "gdal*.dll"))
                if matches:
                    gdal_path = matches[0]
            if not geos_path:
                matches = glob.glob(os.path.join(conda_bin, "geos_c*.dll"))
                if matches:
                    geos_path = matches[0]

    # 3. Check OSGeo4W installation roots
    if not gdal_path or not geos_path:
        osgeo4w_root = os.getenv("OSGEO4W_ROOT", r"C:\OSGeo4W")
        for candidate_root in [osgeo4w_root, r"C:\OSGeo4W64", r"C:\OSGeo4W"]:
            candidate_bin = os.path.join(candidate_root, "bin")
            if os.path.isdir(candidate_bin):
                try:
                    os.add_dll_directory(candidate_bin)
                except (AttributeError, OSError):
                    pass
                if not gdal_path:
                    matches = glob.glob(os.path.join(candidate_bin, "gdal*.dll"))
                    if matches:
                        gdal_path = matches[0]
                if not geos_path:
                    matches = glob.glob(os.path.join(candidate_bin, "geos_c*.dll"))
                    if matches:
                        geos_path = matches[0]
                if gdal_path and geos_path:
                    break

    # 4. Fallback: Auto-detect bundled C-libraries from installed geospatial wheels
    # (e.g., rasterio.libs, pyogrio.libs, shapely.libs inside the Python environment)
    if not gdal_path or not geos_path:
        site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
        for lib_subpkg in ["rasterio.libs", "pyogrio.libs", "shapely.libs"]:
            candidate_dir = os.path.join(site_packages, lib_subpkg)
            if os.path.isdir(candidate_dir):
                try:
                    os.add_dll_directory(candidate_dir)
                except (AttributeError, OSError):
                    pass
                if not gdal_path:
                    matches = glob.glob(os.path.join(candidate_dir, "*gdal*.dll"))
                    if matches:
                        gdal_path = matches[0]
                if not geos_path:
                    matches = glob.glob(os.path.join(candidate_dir, "*geos_c*.dll"))
                    if matches:
                        geos_path = matches[0]

    if gdal_path and os.path.isfile(gdal_path):
        GDAL_LIBRARY_PATH = gdal_path
        dll_dir = os.path.dirname(gdal_path)
        try:
            os.add_dll_directory(dll_dir)
        except (AttributeError, OSError):
            pass

    if geos_path and os.path.isfile(geos_path):
        GEOS_LIBRARY_PATH = geos_path
        dll_dir = os.path.dirname(geos_path)
        try:
            os.add_dll_directory(dll_dir)
        except (AttributeError, OSError):
            pass

    # Ensure PROJ data files are located if pyproj is available
    if "PROJ_LIB" not in os.environ and "PROJ_DATA" not in os.environ:
        try:
            import pyproj
            os.environ["PROJ_LIB"] = pyproj.datadir.get_data_dir()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# Core Django Security & Hosts
# -----------------------------------------------------------------------------
SECRET_KEY = os.getenv(
    "SECRET_KEY",
    "django-insecure-@q+x17$)ylz1ys&k&^x8z(99y$14@g&)67r21vq@uba^yd2mla",
)

DEBUG = os.getenv("DEBUG", "True").lower() in ("true", "1", "yes")

ALLOWED_HOSTS = [h.strip() for h in os.getenv("ALLOWED_HOSTS", "*,.onrender.com").split(",") if h.strip()]
if ".onrender.com" not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append(".onrender.com")
CSRF_TRUSTED_ORIGINS = [
    o.strip() for o in os.getenv("CSRF_TRUSTED_ORIGINS", "https://*.onrender.com").split(",") if o.strip()
]
if "https://*.onrender.com" not in CSRF_TRUSTED_ORIGINS:
    CSRF_TRUSTED_ORIGINS.append("https://*.onrender.com")
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")


# -----------------------------------------------------------------------------
# Application Definition
# -----------------------------------------------------------------------------
INSTALLED_APPS = [
    # Django core apps
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",

    # Django REST Framework
    "rest_framework",

    # LandScan AI App
    "mapper",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "cadastral_ai.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "cadastral_ai.wsgi.application"
ASGI_APPLICATION = "cadastral_ai.asgi.application"


# -----------------------------------------------------------------------------
# Database Configuration (SQLite for Auth/Sessions + MongoDB Atlas for Spatial)
# -----------------------------------------------------------------------------
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "landscan_ai")

# Remote AI Worker URL (Google Colab + Cloudflare Tunnel; empty = local fallback)
AI_WORKER_URL = (os.getenv("AI_WORKER_URL") or os.getenv("HF_WORKER_URL", "")).strip().rstrip("/")
HF_WORKER_URL = AI_WORKER_URL
WORKER_SECRET_KEY = os.getenv("WORKER_SECRET_KEY", "")


# -----------------------------------------------------------------------------
# REST Framework Configuration
# -----------------------------------------------------------------------------
REST_FRAMEWORK = {
    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.IsAuthenticated",
    ],
    "DEFAULT_PAGINATION_CLASS": "rest_framework.pagination.PageNumberPagination",
    "PAGE_SIZE": 100,
}

LOGIN_URL = "/login/"
LOGIN_REDIRECT_URL = "/workspace/"
LOGOUT_REDIRECT_URL = "/"

AUTHENTICATION_BACKENDS = [
    "mapper.auth_backend.MongoAuthBackend",
    "django.contrib.auth.backends.ModelBackend",
]

SESSION_ENGINE = "django.contrib.sessions.backends.signed_cookies"
SESSION_COOKIE_AGE = 1209600  # 14 days
SESSION_COOKIE_HTTPONLY = True


# -----------------------------------------------------------------------------
# Password Validation
# -----------------------------------------------------------------------------
AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]


# -----------------------------------------------------------------------------
# Internationalization
# -----------------------------------------------------------------------------
LANGUAGE_CODE = "en-us"

TIME_ZONE = "Asia/Kolkata"

USE_I18N = True

USE_TZ = True


# -----------------------------------------------------------------------------
# Static & Media Files
# -----------------------------------------------------------------------------
STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [
    BASE_DIR / "static",
]
STORAGES = {
    "default": {
        "BACKEND": "django.core.files.storage.FileSystemStorage",
    },
    "staticfiles": {
        "BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage",
    },
}

MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"


# -----------------------------------------------------------------------------
# Default Primary Key Field Type
# -----------------------------------------------------------------------------
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
