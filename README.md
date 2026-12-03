# Law Lens AI

Upload a PDF contract (lease, ToS, NDA, freelance agreement...) and get:

- **A plain-language rewrite** — legal boilerplate swapped for everyday words
- **Key clauses** — the sentences that actually carry obligations, pulled out of the surrounding filler
- **Risk flags** — clauses matching common red-flag patterns (non-refundable fees, automatic renewal, "without notice" termination, arbitration, indemnification, etc.), each labeled with a severity (High/Medium/Low), the exact phrase that triggered it, and a plain-English reason — sorted most-severe-first so the clauses most worth your attention surface before the minor ones
- **An audio summary** you can listen to instead of reading
- **A downloadable/shareable report** — a self-contained HTML file (or a print-to-PDF via the browser's print dialog) so the analysis survives past the tab it was generated in

Built mobile-first — the whole UI is designed for a phone screen first, and scales up from there.

**Languages:** the interface and the document analysis both work in **English, Hindi, Tamil, Telugu, and Kannada**. Switch the interface language with the pills in the top bar. Document language is detected automatically from the uploaded PDF's script — you don't need to tell it what language the contract is in, and the interface language and document language are independent (e.g. you can browse the app in Tamil while analyzing an English lease).

> **Before this reaches real users:** the Hindi/Tamil/Telugu/Kannada text throughout this app (UI labels, error messages, and the legal-jargon glossaries used for simplification/risk detection) was hand-written by someone who is not a native speaker of any of the four. It's a solid first pass, not a verified translation — please have a native speaker review it, especially the legal terminology, before people make real decisions based on it.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The NLP/summarization/voice features are written to **degrade gracefully**:
if `nltk`, `transformers`/`torch`, or `edge-tts` aren't installed (or can't
reach the network to download a model/voice), the app falls back to
lightweight rule-based logic instead of crashing the request. So a minimal
install (`flask`, `werkzeug`, `pdfplumber`, `PyPDF2`) is
enough to run the app — the heavier packages just improve English summary
quality and unlock audio narration. Hindi/Tamil/Telugu/Kannada summarization always
uses the lightweight extractive method (see `utils/ai_summary.py` for why);
audio narration for all four languages needs `edge-tts` and network access
to Microsoft's voice service.

## Environment variables

Copy `.env.example` to `.env` and fill in real values — `app.py` loads it
automatically at startup (a small built-in loader, no extra package
required), so you don't need to `export` these by hand every session.
Real environment variables (e.g. set by your production host) always
take priority over `.env`, and `.env` itself is gitignored, so it's safe
to put real secrets in it.

```bash
cp .env.example .env
# then edit .env
```

`SECRET_KEY` is **required** unless `FLASK_DEBUG=1` — the app refuses to
start without it in anything other than explicit local-dev mode, rather
than silently generating a throwaway key that would log everyone out on
every restart:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

- `PORT` — port to listen on (default `5000`)
- `FLASK_DEBUG` — set to `1` for local dev only (default `0`). Debug mode
  enables Flask's interactive debugger, which allows arbitrary code
  execution from the browser on any unhandled exception — it must never
  be on in production.

### Disk retention

- `AUDIO_RETENTION_HOURS` — how long generated audio narrations are kept
  before a background sweep deletes them (default `24`). Uploaded PDFs
  are deleted immediately after text extraction, regardless of this
  setting — see "Notes" below.

### Outbound email (password reset)

`utils/mailer.py` sends the password-reset link and degrades gracefully
if unconfigured: with `SMTP_HOST` unset, reset links are logged to the
console instead of emailed, so local development works with zero setup.

- `SMTP_HOST` — mail server hostname. Leave empty for local dev.
- `SMTP_PORT` — default `587`
- `SMTP_USERNAME` / `SMTP_PASSWORD` — credentials, if your server needs them
- `SMTP_FROM` — the From address (default `Law Lens AI <no-reply@lawlens.local>`)
- `SMTP_USE_TLS` — set to `0` to disable STARTTLS (default `1`)

## Run (development)

```bash
python3 app.py
```

Visit `http://localhost:5000`.

## Run (production)

```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

## Project structure

```
app.py                  Flask routes (auth, upload, analysis pipeline, language switcher, password reset, report download)
models.py               User + PasswordResetToken models (stdlib sqlite3, no ORM dependency)
utils/
  pdf_reader.py          PDF -> text (pdfplumber, falls back to PyPDF2)
  lang_detect.py           Detects document language (en/hi/ta/te) from Unicode script
  i18n.py                  UI text translations + t() helper
  nlp_processor.py          clean_text / simplify_text / extract_key_sections / detect_risk (per language)
  ai_summary.py              summarize_text (transformer model for English, extractive fallback for all languages)
  ai_voice.py                text_to_speech (edge-tts narration, voice picked per language)
  mailer.py                   send_password_reset_email (stdlib smtplib, logs to console if unconfigured)
  retention.py                Background sweep that deletes stale generated audio (and any orphaned uploads)
templates/               Mobile-first HTML (login, register, dashboard, result, forgot/reset password, downloadable report), fully translated
static/css/style.css     Shared design system, includes Indic web fonts (Noto Sans Devanagari/Tamil/Telugu/Kannada) and print styles
test_*.py                Standalone scripts for exercising each utils module directly
```

## Notes on what's here vs. a production-hardened version

This is a solid working app, but a few things are worth knowing before
putting real user data through it:

- **Passwords/auth** are hashed with Werkzeug's `generate_password_hash`
  (good). `/forgot_password` is real, unauthenticated account recovery:
  given a username or email, it looks up the account's email on file and
  sends a one-time link (`utils/mailer.py` + `PasswordResetToken` in
  `models.py`) to `/reset_password/<token>`. Tokens are sha256-hashed at
  rest, single-use, expire after 1 hour, and any older outstanding token
  for that user is invalidated when a new one is issued. The request step
  always returns the same generic "if that account exists..." message
  regardless of whether the identifier matched a real account or had an
  email on file, so it can't be used to enumerate valid accounts (same
  reasoning as `/login`). A basic in-memory 60-second-per-identifier
  cooldown keeps a single visitor from triggering repeated sends, but
  it's single-process and not a substitute for real rate limiting at the
  infrastructure level — that (and rate limiting `/login`) is still worth
  adding before a public launch, since both remain guessable via brute
  force given enough attempts. Usernames must start with at least 3
  consecutive letters (like a real name — `raj123` is fine, `l7t` is
  rejected) to keep out keyboard-noise accounts; login checks this same
  format before ever touching the database, and always returns a generic
  "incorrect username or password" message rather than confirming which
  part was wrong, so a login attempt can't be used to probe the username
  policy or enumerate valid accounts.
- **Risk/clause detection is rule-based** (keyword and pattern matching),
  not a trained legal-NLP model — it's a good first pass, not a substitute
  for a lawyer, and the UI says so. Each flag carries a severity
  (High/Medium/Low, derived from the same weight used for the document's
  overall risk score) and the literal phrase that triggered it, and flags
  are sorted most-severe-first — since this is deterministic pattern
  matching rather than a probabilistic model, there's no meaningful
  numeric "confidence score" to fabricate, so showing the exact trigger
  text is the honest way to let someone verify a flag rather than take it
  on faith.
- **The Hindi/Tamil/Telugu/Kannada glossaries have been substantially
  expanded** and are now close to (jargon) or exceed (risk patterns)
  English's coverage: jargon substitutions went from ~18 to 39-48 entries
  per language (English has 50), and risk patterns from 14 to 24-29 per
  language (English has 17). A document that uses very unusual phrasing
  for a concept may still not get flagged — expanding further is a matter
  of adding more entries to the `_JARGON_MAP_*` and `_RISK_PATTERNS_*`
  lists in `utils/nlp_processor.py` — but the biggest known gap called out
  in earlier versions of this README is largely closed.
- **Document language detection is script-based, not dialect-aware** — it
  identifies Devanagari/Tamil/Telugu/Kannada/Latin script reliably, but can't tell
  (for example) Hindi from Marathi if both were ever added, since they'd
  share a script. Not an issue for the four languages currently supported.
- **Uploaded PDFs and generated audio files** are stored on local disk
  under `uploads/` and `static/audio/`, but neither persists indefinitely
  any more: uploaded PDFs are deleted immediately after text extraction
  (the request never needs the file again), and a background thread
  (`utils/retention.py`) sweeps `static/audio/` every 30 minutes,
  removing anything older than `AUDIO_RETENTION_HOURS` (default 24h). For
  a multi-process production deployment (multiple gunicorn workers),
  run exactly one cleanup process — e.g. a cron job calling the same
  sweep — rather than relying on each worker's own thread. For real
  scale you'd also want this storage moved to something like S3 with a
  bucket-level expiry policy instead of local disk. The downloadable
  report follows the same philosophy: `/report` is stateless — the
  analysis is round-tripped through a hidden form field on the result
  page rather than looked up from server-side storage, so no completed
  analysis is ever written to disk or the database either.
- **SQLite** (`database.db`) is used directly via the standard library and is fine for a single-server deployment. For multi-server or high-concurrency
  production use, you'd want to move `models.py` to a real client/server
  database (Postgres/MySQL).

## Scanned PDFs (OCR)

If a PDF is only images (a scan or phone photo), the app falls back to OCR.

1. `pip install pymupdf pytesseract pillow`
2. Install Tesseract on Windows: https://github.com/UB-Mannheim/tesseract/wiki
   (default path `C:\Program Files\Tesseract-OCR`). During setup, tick the extra
   languages: Hindi, Tamil, Telugu, Kannada.
3. Restart the app. OCR reads the first 15 pages.
