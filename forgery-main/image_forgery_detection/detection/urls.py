from django.urls import path
from . import views

urlpatterns = [
    path("favicon.ico", views.favicon, name="favicon"),
    path("", views.home, name="home"),
    path("about/", views.about, name="about"),
    path("how-it-works/", views.how_it_works, name="how_it_works"),
    path("login/", views.login_view, name="login"),
    path("register/", views.register, name="register"),
    path("logout/", views.logout_view, name="logout"),
    path("password-reset/", views.ProjectPasswordResetView.as_view(), name="password_reset"),
    path("password-reset/sent/", views.ProjectPasswordResetDoneView.as_view(), name="password_reset_done"),
    path("reset/<uidb64>/<token>/", views.ProjectPasswordResetConfirmView.as_view(), name="password_reset_confirm"),
    path("password-reset/complete/", views.ProjectPasswordResetCompleteView.as_view(), name="password_reset_complete"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("analyze/", views.analyze, name="analyze"),
    path("history/", views.history, name="history"),
    path("reports/", views.reports, name="reports"),
    path("profile/", views.profile, name="profile"),
    path("analysis/<int:pk>/", views.analysis_result, name="analysis_result"),
    path("analysis/<int:pk>/image/", views.analysis_image, name="analysis_image"),
    path("analysis/<int:pk>/heatmap/", views.analysis_heatmap, name="analysis_heatmap"),
    path("analysis/<int:pk>/report.pdf", views.download_report, name="download_report"),
]
