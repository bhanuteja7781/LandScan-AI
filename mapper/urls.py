"""
URL routing for mapper app.
"""

from django.urls import path
from . import views

app_name = "mapper"

urlpatterns = [
    # Public Landing & Authentication
    path("", views.landing_view, name="landing"),
    path("demo/", views.demo_login_view, name="demo_login"),
    path("login/", views.login_view, name="login"),
    path("register/", views.register_view, name="register"),
    path("logout/", views.logout_view, name="logout"),
    path("account/", views.account_view, name="account"),

    # Web-GIS Workspace Dashboard
    path("workspace/", views.dashboard_view, name="dashboard"),

    # Survey APIs
    path("api/surveys/upload/", views.upload_survey_api, name="api_survey_upload"),
    path("api/surveys/<str:pk>/status/", views.survey_status_api, name="api_survey_status"),
    path("api/surveys/<str:pk>/retry/", views.retry_survey_api, name="api_survey_retry"),
    path("api/surveys/<str:pk>/parcels/", views.survey_parcels_api, name="api_survey_parcels"),
    path("api/surveys/<str:pk>/export/", views.export_survey_gis, name="api_survey_export"),

    # Parcel Inspection & Modification APIs
    path("api/parcels/<str:pk>/", views.parcel_detail_api, name="api_parcel_detail"),
    path("api/parcels/<str:pk>/delete/", views.delete_parcel_api, name="api_parcel_delete"),

    # Dynamic AI Worker Registration (Colab / HF)
    path("api/worker/register/", views.register_worker_api, name="api_worker_register"),
]
