from pathlib import Path
import mimetypes

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login as auth_login, logout as auth_logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.staticfiles import finders
from django.contrib.auth.views import (
    PasswordResetCompleteView,
    PasswordResetConfirmView,
    PasswordResetDoneView,
    PasswordResetView,
)
from django.db.models import Count, Q
from django.http import FileResponse, Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_POST

from .forms import ImageUploadForm, ProfileForm, RegistrationForm, analysis_upload_form_context
from .ai.inference import run_analysis
from .models import ImageAnalysis
from .utils import build_analysis_pdf


def home(request):
    return render(request, "pages/home.html")


def favicon(request):
    logo_path = finders.find("images/neon-forensic-shield-logo.png")
    if logo_path is None:
        raise Http404("The project logo is not available.")
    response = FileResponse(
        open(logo_path, "rb"),
        content_type="image/png",
    )
    response["Cache-Control"] = "public, max-age=86400"
    return response


def about(request):
    return render(request, "pages/about.html")


def how_it_works(request):
    return render(request, "pages/how_it_works.html")


def login_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    form = AuthenticationForm(request, data=request.POST or None)
    form.fields["username"].label = "Email address"
    form.fields["username"].max_length = 254
    form.fields["username"].widget.attrs.update({"autocomplete": "email", "placeholder": "you@example.com"})
    form.fields["username"].widget.attrs["maxlength"] = 254
    form.fields["password"].widget.attrs.update({"autocomplete": "current-password", "placeholder": "Enter your password"})
    if request.method == "POST" and form.is_valid():
        user = form.get_user()
        auth_login(request, user)
        destination = request.POST.get("next") or request.GET.get("next") or ""
        if not url_has_allowed_host_and_scheme(destination, allowed_hosts={request.get_host()}):
            destination = "dashboard"
        return redirect(destination)
    return render(
        request,
        "auth/login.html",
        {"form": form, "google_login_enabled": settings.GOOGLE_LOGIN_ENABLED},
    )


def register(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    form = RegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        auth_login(request, user, backend="detection.backends.EmailOrUsernameBackend")
        messages.success(request, "Your account is ready. Welcome to DOCTORED IMAGE.")
        return redirect("dashboard")
    return render(
        request,
        "auth/register.html",
        {"form": form, "google_login_enabled": settings.GOOGLE_LOGIN_ENABLED},
    )


@require_POST
def logout_view(request):
    auth_logout(request)
    messages.info(request, "You have been signed out.")
    return redirect("home")


@login_required
def dashboard(request):
    records = ImageAnalysis.objects.filter(user=request.user)
    stats = records.aggregate(
        total=Count("id"),
        original=Count("id", filter=Q(status=ImageAnalysis.Status.ORIGINAL)),
        forged=Count("id", filter=Q(status=ImageAnalysis.Status.FORGED)),
        inconclusive=Count("id", filter=Q(status=ImageAnalysis.Status.INCONCLUSIVE)),
    )
    return render(
        request,
        "app/dashboard.html",
        {
            "dashboard_layout": True,
            "active_page": "overview",
            "stats": stats,
            "recent_analyses": records[:5],
        },
    )


@login_required
def analyze(request):
    form = ImageUploadForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        image = form.cleaned_data["image"]
        analysis = ImageAnalysis.objects.create(
            user=request.user,
            image=image,
            original_filename=Path(image.name).name[:255],
            file_size=image.size,
            status=ImageAnalysis.Status.INCONCLUSIVE,
            model_available=False,
        )
        run_analysis(analysis)
        if not analysis.model_available:
            messages.info(request, "Image saved. The trained detection model is unavailable, so this result is inconclusive.")
        elif analysis.status == ImageAnalysis.Status.INCONCLUSIVE:
            messages.info(request, "The model could not make a confident classification; review the inconclusive result.")
        else:
            messages.success(request, "Image analysis is complete. Review the result and its confidence score.")
        return redirect("analysis_result", pk=analysis.pk)
    return render(
        request,
        "app/analyze.html",
        {
            "dashboard_layout": True,
            "active_page": "analyze",
            "form": form,
            **analysis_upload_form_context(),
        },
    )


@login_required
def history(request):
    records = ImageAnalysis.objects.filter(user=request.user)
    query = request.GET.get("q", "").strip()
    selected_status = request.GET.get("status", "")
    if query:
        records = records.filter(original_filename__icontains=query)
    valid_statuses = {value for value, _ in ImageAnalysis.Status.choices}
    if selected_status in valid_statuses:
        records = records.filter(status=selected_status)
    else:
        selected_status = ""
    return render(
        request,
        "app/history.html",
        {
            "dashboard_layout": True,
            "active_page": "history",
            "analyses": records,
            "query": query,
            "selected_status": selected_status,
            "status_choices": ImageAnalysis.Status.choices,
        },
    )


@login_required
def reports(request):
    return render(
        request,
        "app/reports.html",
        {
            "dashboard_layout": True,
            "active_page": "reports",
            "analyses": ImageAnalysis.objects.filter(user=request.user),
        },
    )


@login_required
def profile(request):
    initial = {
        "full_name": request.user.get_full_name() or request.user.email,
        "email": request.user.email,
    }
    form = ProfileForm(request.POST or None, user=request.user, initial=initial)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Your profile has been updated.")
        return redirect("profile")
    initials = "".join(part[0] for part in request.user.get_full_name().split()[:2]).upper()
    if not initials:
        initials = (request.user.email[:1] or "D").upper()
    return render(
        request,
        "app/profile.html",
        {
            "dashboard_layout": True,
            "active_page": "profile",
            "form": form,
            "initials": initials,
            "account_date": request.user.date_joined,
        },
    )


@login_required
def analysis_result(request, pk):
    analysis = get_object_or_404(ImageAnalysis, pk=pk, user=request.user)
    return render(
        request,
        "app/result.html",
        {
            "dashboard_layout": True,
            "active_page": "history",
            "analysis": analysis,
            "binary_classifier": analysis.model_version.startswith((
                "casia1-mobilenetv2", "casia1-comofod-mobilenetv2"
            )),
            "joint_localizer": analysis.model_version.startswith("casia1-comofod-mobilenetv2"),
            "image_format": Path(analysis.original_filename).suffix.upper().lstrip("."),
        },
    )


@login_required
def analysis_image(request, pk):
    analysis = get_object_or_404(ImageAnalysis, pk=pk, user=request.user)
    try:
        image = analysis.image.open("rb")
    except (FileNotFoundError, OSError):
        raise Http404("The uploaded image is no longer available.")
    response = FileResponse(
        image,
        content_type=mimetypes.guess_type(analysis.original_filename)[0] or "application/octet-stream",
    )
    response["Cache-Control"] = "private, no-store"
    return response


@login_required
def analysis_heatmap(request, pk):
    analysis = get_object_or_404(ImageAnalysis, pk=pk, user=request.user)
    if not analysis.heatmap:
        raise Http404("No localization map is available for this analysis.")
    try:
        heatmap = analysis.heatmap.open("rb")
    except (FileNotFoundError, OSError):
        raise Http404("The localization map is no longer available.")
    response = FileResponse(heatmap, content_type="image/png")
    response["Cache-Control"] = "private, no-store"
    return response


@login_required
def download_report(request, pk):
    analysis = get_object_or_404(ImageAnalysis, pk=pk, user=request.user)
    filename = f"doctored-image-report-{analysis.pk}.pdf"
    response = HttpResponse(build_analysis_pdf(analysis), content_type="application/pdf")
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    response["Cache-Control"] = "private, no-store"
    return response


class ProjectPasswordResetView(PasswordResetView):
    template_name = "auth/password_reset.html"
    email_template_name = "auth/password_reset_email.html"
    subject_template_name = "auth/password_reset_subject.txt"
    success_url = "/password-reset/sent/"


class ProjectPasswordResetDoneView(PasswordResetDoneView):
    template_name = "auth/password_reset_done.html"


class ProjectPasswordResetConfirmView(PasswordResetConfirmView):
    template_name = "auth/password_reset_confirm.html"
    success_url = "/password-reset/complete/"


class ProjectPasswordResetCompleteView(PasswordResetCompleteView):
    template_name = "auth/password_reset_complete.html"
