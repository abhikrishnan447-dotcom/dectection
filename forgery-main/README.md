# DOCTORED IMAGE

AI-powered image forgery detection project built with Django templates.

## Run locally

From `image_forgery_detection/`:

```bash
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open `http://127.0.0.1:8000/` in a browser. The migration step creates the built-in Django authentication tables and the private image-analysis record table.

## Pages

- Public: home, about, how it works, login, registration, and password reset.
- Account workspace: overview, image upload, result, history, reports, profile, and logout.

## Current integration status

- Registration, email sign-in, profile updates, and password reset use Django's existing user model. Password-reset email is written to the console until an email service is configured.
- Image uploads accept JPEG and PNG files up to 10 MB. Each record and image is scoped to its owner; images are served through an authenticated view.
- Dashboard counts and history are backed by the database. PDF reports include the saved upload details and status.
- The repository does not contain trained model weights or an inference service. New uploads are therefore marked **Inconclusive**. Confidence, forgery type, and localization are shown as unavailable; no heatmap or prediction is fabricated.
- Google sign-in uses django-allauth and is enabled only when `GOOGLE_OAUTH_CLIENT_ID` and `GOOGLE_OAUTH_CLIENT_SECRET` are set in the local environment. Register `http://127.0.0.1:8000/accounts/google/login/callback/` as an authorized redirect URI in the Google OAuth web client. Never commit or paste the client secret into chat or source files.
- A PyTorch multi-task training pipeline is included under `detection/ai/` for original/copy-move/splicing classification and mask localization. See [AI_TRAINING.md](image_forgery_detection/AI_TRAINING.md) for GPU setup, DEFACTO manifest format, group-safe splits, training, and checkpoint activation. The dataset and checkpoint stay out of Git.
- Google OAuth Console and local environment setup steps are documented in [GOOGLE_OAUTH_SETUP.md](image_forgery_detection/GOOGLE_OAUTH_SETUP.md).

The model code is ready, but no trained weights have been produced yet. DEFACTO access, a compatible GPU run, and review of held-out evaluation metrics are still required before the system can make authenticity predictions.
