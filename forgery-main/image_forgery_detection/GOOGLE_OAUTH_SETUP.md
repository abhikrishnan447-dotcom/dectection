# Google sign-in setup

Google sign-in is wired through django-allauth. It remains disabled until both
OAuth values are present in the local environment; the client secret does not
belong in source control or chat.

1. In Google Cloud Console, create or select a project, configure the OAuth
   consent screen, and create an OAuth client with application type **Web**.
2. Add the exact callback URL for the Django origin to **Authorized redirect
   URIs**. For local development this is:
   `http://127.0.0.1:8000/accounts/google/login/callback/`
3. In Windows, search for **Edit environment variables for your account** and
   add user variables named `GOOGLE_OAUTH_CLIENT_ID` and
   `GOOGLE_OAUTH_CLIENT_SECRET`. Close and reopen the terminal afterward so
   Django can read them. This avoids putting the secret in shell history. Never
   put either value in source code, logs, or chat.
4. From `image_forgery_detection/`, start Django with `python manage.py
   runserver`. The Google button is enabled only when both
   variables are present. Complete the Google consent flow and verify the user
   returns to the authenticated dashboard.

To confirm configuration without printing either credential, run:

```powershell
python manage.py shell -c "from django.conf import settings; print(bool(settings.GOOGLE_LOGIN_ENABLED))"
```

Run `python manage.py migrate` after installing dependencies so allauth's
account and social-account tables are available. For deployment, use HTTPS and
the deployment's exact callback origin, and set credentials through its secret
manager rather than a checked-in `.env` file.
