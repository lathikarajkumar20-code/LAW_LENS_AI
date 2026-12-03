"""
Outbound email, used only for the password-reset flow.

Uses `smtplib` from the standard library -- no extra dependency
needed. Configuration comes from environment variables (see
.env.example), following the same pattern as the rest of the app:
sensible local-dev behavior with no setup required, real behavior
once configured for production.

If SMTP isn't configured (no SMTP_HOST set), `send_email()` doesn't
attempt a network call -- it logs the message (including the reset
link) to the console instead, so a developer running the app locally
can copy the link out of their terminal and test the full recovery
flow without standing up a mail server. This mirrors how ai_voice.py
and ai_summary.py degrade when their optional dependencies aren't
available.
"""

from __future__ import annotations

import logging
import os
import smtplib
from email.message import EmailMessage

logger = logging.getLogger("lawlens.mailer")


def _smtp_configured() -> bool:
    return bool(os.environ.get("SMTP_HOST"))


def send_email(to_addr: str, subject: str, body: str) -> bool:
    """
    Send a plain-text email. Returns True if a real send was
    attempted and succeeded, False otherwise (including the
    not-configured dev-mode case).

    Callers should NOT treat a False return as something to show the
    user -- the password-reset route always shows the same generic
    "if that account exists..." message regardless of whether an
    email actually went out, both to avoid account enumeration and
    because a transient SMTP failure shouldn't tell an attacker
    anything either.
    """
    if not _smtp_configured():
        logger.warning(
            "SMTP is not configured (SMTP_HOST unset) -- not sending a "
            "real email. For local development, here is what would "
            "have been sent:\n--- to: %s ---\n--- subject: %s ---\n%s\n"
            "--- end message ---",
            to_addr, subject, body,
        )
        return False

    host = os.environ.get("SMTP_HOST")
    port = int(os.environ.get("SMTP_PORT", "587"))
    username = os.environ.get("SMTP_USERNAME")
    # Gmail displays app passwords in 4-character groups with spaces;
    # the spaces aren't part of the password, so strip them.
    password = (os.environ.get("SMTP_PASSWORD") or "").replace(" ", "")
    use_tls = os.environ.get("SMTP_USE_TLS", "1") == "1"
    # Implicit SSL (port 465) instead of STARTTLS (port 587).
    use_ssl = os.environ.get("SMTP_USE_SSL", "0") == "1" or port == 465
    from_addr = os.environ.get("SMTP_FROM", "Law Lens AI <no-reply@lawlens.local>")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg.set_content(body)

    try:
        if use_ssl:
            server_ctx = smtplib.SMTP_SSL(host, port, timeout=15)
        else:
            server_ctx = smtplib.SMTP(host, port, timeout=15)
        with server_ctx as server:
            if use_tls and not use_ssl:
                server.starttls()
            if username and password:
                server.login(username, password)
            server.send_message(msg)
        return True
    except Exception:
        # Never let a mail-server hiccup surface as a 500 to the user,
        # and never let it reveal (via timing or an error page)
        # whether the account existed -- just log it for an operator
        # to notice and move on.
        logger.exception("Failed to send email to %s", to_addr)
        return False


def send_password_reset_email(to_addr: str, reset_url: str, subject: str, body_template: str) -> bool:
    """
    Thin convenience wrapper: fills `{reset_url}` into an already
    localized subject/body pair and sends it.
    """
    body = body_template.format(reset_url=reset_url)
    return send_email(to_addr, subject, body)
