from pathlib import Path

from django.conf import settings


def integration_status(request):
    """Expose configuration presence without loading weights on every page."""
    model_path = Path(settings.FORGERY_MODEL_PATH)
    if not model_path.is_absolute():
        model_path = settings.BASE_DIR / model_path
    casia_path = Path(settings.CASIA_MOBILENETV2_MODEL_PATH)
    if not casia_path.is_absolute():
        casia_path = settings.BASE_DIR / casia_path
    joint_path = Path(getattr(settings, "JOINT_FORGERY_MODEL_PATH", "") or "__not_configured__")
    if not joint_path.is_absolute():
        joint_path = settings.BASE_DIR / joint_path
    return {
        "forgery_checkpoint_configured": casia_path.is_file() or model_path.is_file() or joint_path.is_file(),
        "google_login_enabled": settings.GOOGLE_LOGIN_ENABLED,
    }
