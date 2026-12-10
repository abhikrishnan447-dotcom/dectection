from django.contrib.auth.backends import ModelBackend
from django.contrib.auth import get_user_model


class EmailOrUsernameBackend(ModelBackend):
    """Authenticate with the email presented by the registration form."""

    def authenticate(self, request, username=None, password=None, **kwargs):
        identifier = kwargs.get("email") or username
        if not identifier or password is None:
            return None
        user_model = get_user_model()
        user = user_model.objects.filter(email__iexact=identifier).first()
        if user is None:
            user = user_model.objects.filter(username__iexact=identifier).first()
        if user and user.check_password(password) and self.user_can_authenticate(user):
            return user
        return None
