from pathlib import Path
import uuid

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models


def analysis_upload_path(instance, filename):
    extension = Path(filename).suffix.lower()
    return f"analyses/{instance.user_id}/{uuid.uuid4().hex}{extension}"


def analysis_heatmap_path(instance, filename):
    return f"analysis-results/{instance.user_id}/{instance.pk}/localization.png"


class ImageAnalysis(models.Model):
    class Status(models.TextChoices):
        ORIGINAL = "original", "Original"
        FORGED = "forged", "Forged"
        INCONCLUSIVE = "inconclusive", "Inconclusive"

    class ForgeryType(models.TextChoices):
        COPY_MOVE = "copy_move", "Copy-move"
        SPLICING = "splicing", "Splicing"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="image_analyses",
    )
    image = models.ImageField(upload_to=analysis_upload_path)
    original_filename = models.CharField(max_length=255)
    file_size = models.PositiveBigIntegerField()
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.INCONCLUSIVE,
    )
    model_available = models.BooleanField(default=False)
    forgery_type = models.CharField(max_length=20, choices=ForgeryType.choices, blank=True)
    confidence_score = models.FloatField(
        null=True,
        blank=True,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
    )
    heatmap = models.ImageField(upload_to=analysis_heatmap_path, blank=True)
    model_version = models.CharField(max_length=80, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["user", "-created_at"])]

    def __str__(self):
        return f"{self.original_filename} ({self.get_status_display()})"
