"""
Database Models for LandScan AI user authentication & profiles (SQLite).
Spatial survey & parcel documents are stored in MongoDB Atlas (see mapper/mongo.py).
"""

from django.conf import settings
from django.db import models
from django.db.models.signals import post_save
from django.dispatch import receiver


class SurveyorProfile(models.Model):
    """
    Extended profile for LandScan AI users.
    Automatically created via post_save signal when a User is created.
    """

    ROLE_CHOICES = [
        ("SURVEYOR", "Field Surveyor"),
        ("VERIFIER", "Cadastral Verifier"),
        ("ADMIN", "Administrator"),
    ]

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
    )
    organization = models.CharField(max_length=150, blank=True, default="")
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default="SURVEYOR")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "Surveyor Profile"
        verbose_name_plural = "Surveyor Profiles"

    def __str__(self):
        return f"{self.user.username}"


@receiver(post_save, sender=settings.AUTH_USER_MODEL)
def create_or_update_surveyor_profile(sender, instance, created, **kwargs):
    if created:
        SurveyorProfile.objects.get_or_create(user=instance)
