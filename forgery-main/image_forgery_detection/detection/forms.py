from django import forms
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError as DjangoValidationError
from django.utils.text import slugify
from PIL import Image, UnidentifiedImageError
from hashlib import sha256

User = get_user_model()


class RegistrationForm(forms.Form):
    full_name = forms.CharField(max_length=150, label="Full name")
    email = forms.EmailField(max_length=254)
    password1 = forms.CharField(
        label="Password",
        strip=False,
        widget=forms.PasswordInput,
    )
    password2 = forms.CharField(
        label="Confirm password",
        strip=False,
        widget=forms.PasswordInput,
    )

    def clean_full_name(self):
        name = " ".join(self.cleaned_data["full_name"].split())
        if not name:
            raise forms.ValidationError("Enter your full name.")
        return name

    def clean_email(self):
        email = self.cleaned_data["email"].strip().lower()
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email already exists.")
        return email

    def clean(self):
        cleaned = super().clean()
        password = cleaned.get("password1")
        confirmation = cleaned.get("password2")
        if password and confirmation and password != confirmation:
            self.add_error("password2", "The passwords do not match.")
        elif password:
            full_name = cleaned.get("full_name", "")
            email = cleaned.get("email", "")
            try:
                validate_password(
                    password,
                    User(
                        username=email,
                        email=email,
                        first_name=full_name.split(" ")[0] if full_name else "",
                    ),
                )
            except DjangoValidationError as error:
                self.add_error("password1", error)
        return cleaned

    def save(self):
        email = self.cleaned_data["email"]
        full_name = self.cleaned_data["full_name"]
        first_name, _, last_name = full_name.partition(" ")
        local_part = email.partition("@")[0]
        username_base = slugify(local_part)[:136] or "user"
        suffix = sha256(email.encode("utf-8")).hexdigest()[:12]
        username = f"{username_base}-{suffix}"
        collision = 0
        while User.objects.filter(username=username).exists():
            collision += 1
            suffix = sha256(f"{email}:{collision}".encode("utf-8")).hexdigest()[:12]
            username = f"{username_base}-{suffix}"
        return User.objects.create_user(
            username=username,
            email=email,
            first_name=first_name,
            last_name=last_name,
            password=self.cleaned_data["password1"],
        )


class ProfileForm(forms.Form):
    full_name = forms.CharField(max_length=150, label="Full name")
    email = forms.EmailField(max_length=254)

    def __init__(self, *args, user, **kwargs):
        self.user = user
        super().__init__(*args, **kwargs)

    def clean_email(self):
        email = self.cleaned_data["email"].strip().lower()
        if User.objects.filter(email__iexact=email).exclude(pk=self.user.pk).exists():
            raise forms.ValidationError("That email is already linked to another account.")
        return email

    def save(self):
        full_name = " ".join(self.cleaned_data["full_name"].split())
        first_name, _, last_name = full_name.partition(" ")
        self.user.first_name = first_name
        self.user.last_name = last_name
        self.user.email = self.cleaned_data["email"]
        self.user.save(update_fields=["first_name", "last_name", "email"])
        return self.user


class ImageUploadForm(forms.Form):
    image = forms.ImageField(label="Image file")

    def clean_image(self):
        image = self.cleaned_data["image"]
        max_size = settings.MAX_IMAGE_UPLOAD_SIZE
        allowed_extensions = settings.ALLOWED_IMAGE_EXTENSIONS
        extension = "." + image.name.rsplit(".", 1)[-1].lower() if "." in image.name else ""
        if extension not in allowed_extensions:
            raise forms.ValidationError("Choose a JPG, JPEG, or PNG image.")
        if image.size > max_size:
            limit_mb = max_size // (1024 * 1024)
            raise forms.ValidationError(f"The image must be no larger than {limit_mb} MB.")
        try:
            image_object = Image.open(image)
            if image_object.format not in {"JPEG", "PNG"}:
                raise forms.ValidationError("The file content must be a JPEG or PNG image.")
            image_object.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            raise forms.ValidationError("This file does not appear to be a valid image.")
        finally:
            image.seek(0)
        return image


def analysis_upload_form_context():
    return {
        "max_upload_mb": settings.MAX_IMAGE_UPLOAD_SIZE // (1024 * 1024),
        "max_upload_bytes": settings.MAX_IMAGE_UPLOAD_SIZE,
        "allowed_extensions": settings.ALLOWED_IMAGE_EXTENSIONS,
    }
