"""
Django Admin configuration for LandScan AI user profiles.
"""

from django.contrib import admin
from .models import SurveyorProfile


@admin.register(SurveyorProfile)
class SurveyorProfileAdmin(admin.ModelAdmin):
    list_display = ("user", "organization", "created_at")
    search_fields = ("user__username", "user__email", "organization")
