"""
Law Lens AI — Flask application entry point.

Routes: registration/login (username+password auth backed by
models.py), the document dashboard, and the PDF upload/analysis
pipeline (extraction -> language detection -> simplification,
risk-flagging, summarization, and narration in utils/), plus a
per-user document history (/history) of past analyses.
"""

from __future__ import annotations

import logging
import sys

from flask import Flask, render_template, request, redirect, url_for, session, Response, abort
from models import init_db, User, PasswordResetToken, Document
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from werkzeug.utils import secure_filename


def _load_dotenv(path: str = ".env") -> None:
    """
    Minimal, dependency-free .env loader: reads KEY=VALUE lines from
    `path` (if it exists) into os.environ, skipping blank lines and
    '#' comments. Real environment variables always win -- this only
    fills in keys that aren't already set -- so a value exported by
    your shell or set by a production host always takes priority over
    whatever's in the file.

    This exists so local dev doesn't need a third-party package
    (python-dotenv) just to avoid re-exporting SECRET_KEY etc. by hand
    every session; see .env.example for the variables it looks for.
    """
    # Look next to app.py (not the shell's current folder), so it works no
    # matter where you launch it from.
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if not os.path.exists(path):
        return

    # utf-8-sig: Windows Notepad's "UTF-8" option adds an invisible BOM that
    # would otherwise corrupt the first key name (SECRET_KEY).
    with open(path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv()

from utils.pdf_reader import extract_text, PDFReadError
from utils.ai_summary import summarize_text
from utils.ai_voice import text_to_speech, AUDIO_DIR
from utils.i18n import t, SUPPORTED_UI_LANGUAGES
from utils.lang_detect import detect_document_language
from utils.retention import start_background_cleanup
from utils.mailer import send_password_reset_email

from utils.nlp_processor import (
    clean_text,
    simplify_text,
    extract_key_sections,
    detect_risk
)

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

# When deployed behind a reverse proxy (nginx, Render, Railway, etc.),
# set TRUST_PROXY=1 so Flask sees the real host/scheme -- otherwise
# links built with url_for(..., _external=True), like the password
# reset link, can point at 127.0.0.1 or http:// instead of your domain.
if os.environ.get("TRUST_PROXY") == "1":
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

_app_logger = logging.getLogger("lawlens.app")


# ===============================
# Security Configuration
# ===============================

# FLASK_DEBUG defaults to "0" (off). Debug mode enables Flask's
# interactive debugger, which lets anyone who can trigger an
# unhandled exception run arbitrary Python in the browser -- it must
# never be on by accident in production, so it requires an explicit
# opt-in rather than an explicit opt-out.
debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"

_secret_key = os.environ.get("SECRET_KEY")
if not _secret_key:
    if debug_mode:
        # A random, process-local key is fine for local development --
        # it just means sessions won't survive a restart -- but this
        # must never happen in production, hence the hard failure below.
        _secret_key = os.urandom(32)
        print(
            "WARNING: SECRET_KEY is not set. Using a random key for this "
            "process only; everyone will be logged out on the next "
            "restart. Set SECRET_KEY before deploying.",
            file=sys.stderr,
        )
    else:
        raise RuntimeError(
            "SECRET_KEY environment variable must be set when FLASK_DEBUG "
            "is not '1'. Generate one with:\n"
            '    python3 -c "import secrets; print(secrets.token_hex(32))"'
        )
app.secret_key = _secret_key

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

MAX_UPLOAD_MB = 15
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ===============================
# Upload Configuration
# ===============================

UPLOAD_FOLDER = "uploads"

ALLOWED_EXTENSIONS = {"pdf"}


app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

os.makedirs(AUDIO_DIR, exist_ok=True)


# ===============================
# Database
# ===============================

init_db()


# ===============================
# Disk retention (uploads / audio)
# ===============================

# Uploaded PDFs and generated audio can contain sensitive personal or
# financial data, so they don't sit on disk indefinitely: uploaded
# PDFs are deleted right after text extraction in /upload below, and
# this background sweep catches generated audio (needed after the
# request, for playback) once it's older than the retention window,
# plus anything left behind by a request that crashed mid-upload.
start_background_cleanup(AUDIO_DIR, UPLOAD_FOLDER)


# ===============================
# Localization (interface language)
# ===============================

def get_ui_lang():
    """The interface language for the current visitor, from their
    session (set via /set-language/<code>), defaulting to English."""
    lang = session.get("ui_lang", "en")
    return lang if lang in SUPPORTED_UI_LANGUAGES else "en"


@app.context_processor
def inject_i18n():
    """Makes `t('some_key')` and the current language available in
    every template without passing them into each render_template()
    call by hand."""
    ui_lang = get_ui_lang()
    return {
        "t": lambda key, **kwargs: t(key, ui_lang, **kwargs),
        "ui_lang": ui_lang,
        "ui_languages": SUPPORTED_UI_LANGUAGES,
    }


@app.route("/set-language/<lang_code>", methods=["GET", "POST"])
def set_language(lang_code):
    if lang_code in SUPPORTED_UI_LANGUAGES:
        session["ui_lang"] = lang_code

    # The result page (rendered by POST /upload) has no GET-accessible
    # URL to redirect back to -- /upload only accepts POST, and the
    # analysis was never written to disk/DB for GET to look up. So the
    # language pills on that page POST the in-page analysis payload
    # here instead of doing a plain GET-and-redirect-to-referrer, and
    # we just re-render the result page directly with the new language.
    if request.method == "POST":
        raw_payload = request.form.get("payload", "")
        if raw_payload:
            try:
                data = json.loads(raw_payload)
            except (ValueError, TypeError):
                data = None
            if data:
                return _render_result(data, get_ui_lang())

    # Every other page (dashboard, login, etc.) is a normal GET route,
    # so bouncing back to wherever the request came from works fine.
    return redirect(request.referrer or url_for("home"))



# ===============================
# Password-reset request cooldown
# ===============================

# In-memory, single-process cooldown so a visitor can't trigger
# repeated reset emails to the same account back-to-back. Keyed by the
# raw identifier they typed (username or email) rather than the
# resolved user id, so it works the same whether or not that
# identifier turns out to match a real account -- which matters, since
# this route must respond identically either way (see forgot_password
# below). Not a substitute for real infrastructure-level rate
# limiting in a multi-worker deployment -- see the README.
_forgot_password_cooldown: dict[str, float] = {}
_FORGOT_PASSWORD_COOLDOWN_SECONDS = 60


# ===============================
# Username Validation
# ===============================

# A username must look like an actual name/handle, not just satisfy
# minimal character rules. Requiring at least 3 consecutive letters at
# the start blocks keyboard-noise usernames like "l7t" or "a1b2c3",
# which pass a naive "starts with a letter, alphanumeric only" check
# but aren't something a real person would recognize as their own.
_USERNAME_CHARSET_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_USERNAME_NAME_PREFIX_RE = re.compile(r"^[A-Za-z]{3,}")

USERNAME_MAX_LENGTH = 20


def validate_username(username: str) -> tuple[bool, str | None]:
    """
    Validate a candidate username.

    Returns (True, None) if valid, otherwise (False, error_key) where
    error_key is an i18n key suitable for t(error_key, lang).
    """
    if len(username) < 3:
        return False, "err_username_min"

    if len(username) > USERNAME_MAX_LENGTH:
        return False, "err_username_max"

    if not _USERNAME_CHARSET_RE.match(username):
        return False, "err_username_format"

    if not _USERNAME_NAME_PREFIX_RE.match(username):
        return False, "err_username_nameformat"

    return True, None


# ===============================
# Password Validation
# ===============================

def validate_password(password: str) -> tuple[bool, str | None]:
    """
    Validate a candidate password against the site's complexity rules.

    Returns (True, None) if valid, otherwise (False, error_key) where
    error_key is an i18n key suitable for t(error_key, lang).
    """
    if len(password) < 8:
        return False, "err_password_min"

    if not re.search(r"[A-Z]", password):
        return False, "err_password_upper"

    if not re.search(r"[a-z]", password):
        return False, "err_password_lower"

    if not re.search(r"[0-9]", password):
        return False, "err_password_number"

    if not re.search(r"[@#$%&*!]", password):
        return False, "err_password_symbol"

    if " " in password:
        return False, "err_password_space"

    return True, None


# ===============================
# Email Validation
# ===============================

# Deliberately simple format check (not a full RFC 5322 parser) -- the
# only thing that matters here is catching obvious typos before we
# store the address and later try to send a reset link to it.
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(email))


# ===============================
# File Validation
# ===============================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ===============================
# Home
# ===============================

@app.route("/")
def home():
    return redirect("/login")


# ===============================
# Register
# ===============================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        email = request.form.get("email", "").strip().lower()
        ui_lang = get_ui_lang()

        valid_username, username_error_key = validate_username(username)
        if not valid_username:
            return render_template("register.html", error=t(username_error_key, ui_lang), username=username, email=email)

        valid_password, password_error_key = validate_password(password)
        if not valid_password:
            return render_template("register.html", error=t(password_error_key, ui_lang), username=username, email=email)

        if not validate_email(email):
            return render_template("register.html", error=t("err_email_invalid", ui_lang), username=username, email=email)

        existing_user = User.get_by_username(username)
        if existing_user:
            return render_template("register.html", error=t("err_username_taken", ui_lang), username=username, email=email)

        existing_email = User.get_by_email(email)
        if existing_email:
            return render_template("register.html", error=t("err_email_taken", ui_lang), username=username, email=email)

        User.create(username, password, email)

        return redirect(url_for("login", registered="1"))

    return render_template("register.html")


# ===============================
# Login
# ===============================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        ui_lang = get_ui_lang()

        # Reject malformed usernames before ever touching the database.
        # A username that doesn't pass the same format rules enforced
        # at registration could never have been registered, so there's
        # no point spending a database lookup on it. The error message
        # stays generic ("incorrect username or password") rather than
        # naming the specific format problem, so a login attempt never
        # reveals the site's username policy to someone probing it.
        valid_username, _ = validate_username(username)
        if not valid_username:
            return render_template("login.html", error=t("err_login_invalid", ui_lang), username=username)

        user = User.get_by_username(username)

        if user and user.check_password(password):
            session["user"] = username
            return redirect(url_for("dashboard"))

        return render_template("login.html", error=t("err_login_invalid", ui_lang), username=username)

    just_registered = request.args.get("registered") == "1"
    just_reset = request.args.get("reset") == "1"
    return render_template("login.html", just_registered=just_registered, just_reset=just_reset)


# ===============================
# Dashboard
# ===============================

def _current_user():
    """The logged-in User row, or None. The session only stores the
    username, so history queries resolve it to a user id here. If the
    account no longer exists, the stale session is cleared."""
    username = session.get("user")
    if not username:
        return None
    user = User.get_by_username(username)
    if user is None:
        session.pop("user", None)
    return user


def _render_dashboard(error=None):
    """Render the dashboard with the document counters. Shared by the
    dashboard route and by the upload/report error paths."""
    user = _current_user()
    total, completed = Document.counts_for_user(user.id) if user else (0, 0)
    return render_template(
        "dashboard.html",
        username=session.get("user"),
        error=error,
        total_documents=total,
        completed_documents=completed,
    )


@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect("/login")

    return _render_dashboard()


# ===============================
# Result page rendering (shared by /upload and language switching)
# ===============================

def _render_result(data: dict, ui_lang: str):
    """
    Render result.html from an analysis dict, shared by the initial
    /upload POST and by /set-language re-rendering the same page in a
    different UI language. `data` matches the JSON structure embedded
    as the hidden `payload` field on result.html, so a round trip
    through that field (either to /report or back to /set-language)
    always carries everything needed to redraw the page. Saved
    analyses (see /history) are rebuilt into the same dict, so old
    reports reuse this exact page.
    """
    doc_lang = data.get("doc_lang") if data.get("doc_lang") in SUPPORTED_UI_LANGUAGES else "en"
    risk = data.get("risk") or {"level": "Low", "score": 0, "flags": []}
    full_payload = json.dumps(data)

    return render_template(
        "result.html",
        filename=data.get("filename") or "document.pdf",
        text=data.get("text") or "",
        simplified=data.get("simplified") or "",
        summary=data.get("summary") or "",
        clauses=data.get("clauses") or [],
        risk=risk,
        audio_path=data.get("audio_path"),
        doc_lang=doc_lang,
        report_payload=full_payload,
        lang_switch_payload=full_payload,
    )


# ===============================
# PDF Upload + AI Processing
# ===============================

@app.route("/upload", methods=["POST"])
def upload():

    if "user" not in session:
        return redirect("/login")

    user = _current_user()
    if user is None:
        return redirect("/login")

    ui_lang = get_ui_lang()

    if "pdf" not in request.files:
        return _render_dashboard(t("err_no_pdf", ui_lang))

    file = request.files["pdf"]

    if file.filename == "":
        return _render_dashboard(t("err_choose_pdf", ui_lang))

    if not allowed_file(file.filename):
        return _render_dashboard(t("err_pdf_only", ui_lang))

    # Prefix with a short unique id so two people uploading
    # "lease.pdf" at the same time don't overwrite each other.
    original_name = secure_filename(file.filename)
    filename = f"{uuid.uuid4().hex[:8]}_{original_name}"

    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(path)

    # Record the upload in this user's history as 'processing'; it is
    # flipped to 'completed' (or 'failed') below.
    doc_id = Document.create_pending(user.id, original_name)

    # Extract PDF text, then delete the uploaded file immediately --
    # nothing past this point needs it again, and it can contain
    # sensitive personal/financial data (loan numbers, salaries,
    # addresses...) that shouldn't sit on disk any longer than
    # necessary. The background retention sweep (utils/retention.py)
    # is a backstop for files left behind if a request crashes before
    # reaching this point, not the primary cleanup mechanism.
    try:
        try:
            text = extract_text(path)
        except PDFReadError as exc:
            Document.fail(doc_id, user.id)
            return _render_dashboard(str(exc))
        except Exception:
            Document.fail(doc_id, user.id)
            raise
    finally:
        try:
            os.remove(path)
        except OSError:
            logging.getLogger("lawlens.app").exception("Could not remove uploaded file %s", path)

    # Detect the *document's* language (independent of the UI language
    # the visitor has selected) so a Hindi lease gets a Hindi analysis
    # even if someone's browsing the app in English, and vice versa.
    try:
        cleaned_text = clean_text(text)
        doc_lang = detect_document_language(cleaned_text)

        # NLP processing, all driven by the detected document language
        simplified_text = simplify_text(cleaned_text, lang=doc_lang)
        clauses = extract_key_sections(cleaned_text, lang=doc_lang)
        risk = detect_risk(cleaned_text, lang=doc_lang)
        summary = summarize_text(cleaned_text, lang=doc_lang)

        # Narrate in the document's language too, so the audio matches the summary
        audio_path = text_to_speech(summary, lang=doc_lang) if summary else None
    except Exception:
        # Don't leave a row stuck on 'processing' if the analysis blows up.
        Document.fail(doc_id, user.id)
        raise

    # Save the analysis to this user's history. The uploaded PDF is
    # already gone; only the extracted text and the analysis are kept.
    # audio_path is deliberately not saved: audio files are swept from
    # disk by the retention job, so an old path would point at nothing.
    Document.complete(
        doc_id, user.id,
        doc_lang=doc_lang,
        extracted_text=cleaned_text,
        summary=summary,
        risk=risk,
        simplified_text=simplified_text,
        clauses=clauses,
    )

    # Bundled up as JSON and tucked into a hidden field on the result
    # page (see result.html) so both the "Download report" button and
    # the language switcher can post it straight back to the server
    # (/report and /set-language respectively).
    data = {
        "filename": original_name,
        "doc_lang": doc_lang,
        "summary": summary,
        "simplified": simplified_text,
        "text": cleaned_text,
        "clauses": clauses,
        "risk": risk,
        "audio_path": audio_path,
        "generated_at": int(time.time()),
    }

    # Switch the interface to the document's language so the whole result
    # page (labels, buttons, headings) matches the PDF. The visitor can
    # still change it afterwards with the language menu.
    if doc_lang in SUPPORTED_UI_LANGUAGES:
        session["ui_lang"] = doc_lang
        ui_lang = doc_lang

    return _render_result(data, ui_lang)


# ===============================
# Downloadable / shareable report
# ===============================

@app.route("/report", methods=["POST"])
def report():
    """
    Re-render a completed analysis as a standalone, self-contained
    HTML file the person can save, email, or print to PDF -- so the
    analysis survives past the browser tab it was generated in (to
    show a family member, or to reference again at signing time).

    Deliberately stateless: the full analysis is round-tripped through
    a hidden form field on result.html (see `report_payload` above)
    rather than looked up from server-side storage, consistent with
    the rest of the app not persisting document contents anywhere.
    """
    if "user" not in session:
        return redirect("/login")

    ui_lang = get_ui_lang()

    raw_payload = request.form.get("payload", "")
    try:
        data = json.loads(raw_payload)
    except (ValueError, TypeError):
        return _render_dashboard(t("err_report_invalid", ui_lang))

    filename = data.get("filename") or "document.pdf"
    doc_lang = data.get("doc_lang") if data.get("doc_lang") in SUPPORTED_UI_LANGUAGES else "en"
    risk = data.get("risk") or {"level": "Low", "score": 0, "flags": []}

    html = render_template(
        "report_download.html",
        filename=filename,
        doc_lang=doc_lang,
        summary=data.get("summary") or "",
        simplified=data.get("simplified") or "",
        clauses=data.get("clauses") or [],
        risk=risk,
        generated_at=data.get("generated_at"),
    )

    download_name = f"lawlens-report-{secure_filename(os.path.splitext(filename)[0]) or 'document'}.html"

    return Response(
        html,
        mimetype="text/html",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


# ===============================
# Document history
# ===============================

@app.route("/history")
def history():
    user = _current_user()
    if user is None:
        return redirect("/login")

    total, completed = Document.counts_for_user(user.id)
    return render_template(
        "history.html",
        username=user.username,
        documents=Document.list_for_user(user.id),
        total_documents=total,
        completed_documents=completed,
        notice=request.args.get("notice"),
    )


@app.route("/history/<int:doc_id>")
def history_view(doc_id):
    """Reopen a saved report in the normal result page."""
    user = _current_user()
    if user is None:
        return redirect("/login")

    doc = Document.get_for_user(doc_id, user.id)
    # 404 (not 403) for someone else's document, so ids can't be probed.
    if doc is None or doc["status"] != "completed":
        abort(404)

    # created_at is a UTC "YYYY-MM-DD HH:MM:SS" string; the result and
    # download templates expect the epoch seconds that /upload produces.
    try:
        generated_at = int(
            datetime.strptime(doc["created_at"], "%Y-%m-%d %H:%M:%S")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
    except (TypeError, ValueError):
        generated_at = None

    data = {
        "filename": doc["filename"],
        "doc_lang": doc["doc_lang"],
        "summary": doc["summary"],
        "simplified": doc["simplified_text"],
        "text": doc["extracted_text"],
        "clauses": doc["clauses"],
        "risk": doc["risk"],
        "audio_path": None,  # narration files are temporary; not kept in history
        "generated_at": generated_at,
    }
    return _render_result(data, get_ui_lang())


@app.route("/history/<int:doc_id>/delete", methods=["POST"])
def history_delete(doc_id):
    user = _current_user()
    if user is None:
        return redirect("/login")

    deleted = Document.delete_for_user(doc_id, user.id)
    return redirect(url_for("history", notice="deleted" if deleted else "missing"))


@app.route("/history/delete-all", methods=["POST"])
def history_delete_all():
    user = _current_user()
    if user is None:
        return redirect("/login")

    Document.delete_all_for_user(user.id)
    return redirect(url_for("history", notice="cleared"))


# ===============================
# Logout
# ===============================

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/login")


@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    """
    Real (unauthenticated) account recovery: given a username or
    email, send a one-time reset link to the email on file for that
    account. This is the real fix for the gap the previous version of
    this route had -- that version required knowing the *current*
    password, so it couldn't help someone who'd actually forgotten
    theirs. This one only requires proving control of the account's
    email address, via the token in the link.

    Always shows the same generic "if that account exists..." message
    regardless of whether the identifier matched a real account, has
    an email on file, or the send itself succeeded -- so this route
    can't be used to enumerate which usernames/emails are registered
    (same reasoning as /login), and a transient mail-server failure
    doesn't leak anything either.

    A minimal in-memory cooldown (60s per identifier) keeps a single
    visitor from triggering repeated sends to the same account. This
    is a single-process safeguard, not a substitute for real rate
    limiting at the infrastructure level -- see the README note on
    /login and /forgot_password for what's still worth adding before
    a public launch.
    """

    ui_lang = get_ui_lang()

    if request.method == "POST":

        identifier = request.form.get("identifier", "").strip()
        # Emails are stored lowercased at registration, and the cooldown
        # must not be bypassable by changing capitalization.
        cooldown_key = identifier.lower()

        now = time.time()
        last_request = _forgot_password_cooldown.get(cooldown_key)
        on_cooldown = last_request is not None and (now - last_request) < _FORGOT_PASSWORD_COOLDOWN_SECONDS

        if identifier and not on_cooldown:
            _forgot_password_cooldown[cooldown_key] = now

            user = User.get_by_username_or_email(identifier)
            if user and user.email:
                raw_token = PasswordResetToken.create(user.id)
                public_base = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
                if public_base:
                    reset_url = public_base + url_for("reset_password", token=raw_token)
                else:
                    reset_url = url_for("reset_password", token=raw_token, _external=True)
                subject = t("reset_email_subject", ui_lang)
                body_template = t("reset_email_body", ui_lang)
                sent = send_password_reset_email(user.email, reset_url, subject, body_template)
                if not sent:
                    # Server-side only -- the page still shows the same
                    # generic message so accounts can't be enumerated.
                    _app_logger.warning(
                        "Password reset requested but no email was sent for user id %s "
                        "(SMTP not configured, or the send failed -- see lawlens.mailer log).",
                        user.id,
                    )
            elif user:
                _app_logger.warning(
                    "Password reset requested for user id %s, but that account has no "
                    "email on file, so no reset link was sent.", user.id,
                )
            else:
                _app_logger.info("Password reset requested for an unknown username/email.")

        if identifier and on_cooldown:
            _app_logger.info("Password reset request ignored: 60s cooldown still active.")

        # Same response whether or not `identifier` matched anything.
        # In local development only (no SMTP configured), also tell the
        # developer where the link went -- shown for every request, so it
        # reveals nothing about which accounts exist.
        dev_hint = None
        if debug_mode and not os.environ.get("SMTP_HOST"):
            dev_hint = "DEV MODE: SMTP is not set, so no email is sent. The reset link is printed in the server console."
        return render_template(
            "forgot_password.html",
            success=t("forgot_request_success", ui_lang),
            dev_hint=dev_hint,
        )

    return render_template("forgot_password.html")


@app.route("/reset_password/<token>", methods=["GET", "POST"])
def reset_password(token):
    """
    The other half of account recovery: the page a person lands on
    after clicking the emailed link. Sets a new password once the
    token is verified as valid, unused, and unexpired.
    """

    ui_lang = get_ui_lang()

    reset_token = PasswordResetToken.get_valid(token)
    if reset_token is None:
        return render_template("reset_password.html", token_invalid=True)

    if request.method == "POST":

        new_password = request.form.get("new_password", "")

        valid_password, password_error_key = validate_password(new_password)
        if not valid_password:
            return render_template(
                "reset_password.html",
                token=token,
                error=t(password_error_key, ui_lang),
            )

        User.update_password(reset_token.user_id, new_password)
        PasswordResetToken.mark_used(reset_token.id)

        return redirect(url_for("login", reset="1"))

    return render_template("reset_password.html", token=token)


# ===============================
# Run Application
# ===============================

if __name__ == "__main__":

    app.run(
        debug=debug_mode,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
    )