"""
Disk retention/cleanup for uploaded PDFs and generated audio.

Both can contain sensitive personal or financial data (lease terms,
loan numbers, salaries...), so they shouldn't sit on disk forever:

- Uploaded PDFs are deleted by app.py right after text extraction --
  the request never needs the file again once it has the text out of
  it, so there's no reason to keep it at all.
- Generated audio files ARE needed after the request (the result page
  plays them back), so they can't be deleted immediately. Instead a
  background thread sweeps both folders periodically and removes
  anything older than AUDIO_RETENTION_HOURS. Sweeping the uploads
  folder too catches anything left behind by a request that crashed
  before its own cleanup ran.

This is a simple threading-based sweep rather than a task queue or
cron job, to match the rest of the app's "no extra infra required"
philosophy -- for a multi-process production deployment (e.g. several
gunicorn workers), you'd want exactly one of these running (a cron
job or a dedicated worker) rather than one per process.
"""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger("lawlens.retention")

AUDIO_RETENTION_HOURS = float(os.environ.get("AUDIO_RETENTION_HOURS", "24"))
_SWEEP_INTERVAL_SECONDS = 30 * 60  # twice an hour is plenty for a 24h window


def _sweep_once(folder: str, max_age_hours: float, keep_files=(".gitkeep",)) -> None:
    if not os.path.isdir(folder):
        return

    cutoff = time.time() - max_age_hours * 3600

    for name in os.listdir(folder):
        if name in keep_files:
            continue

        path = os.path.join(folder, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
                logger.info("Retention sweep removed stale file: %s", path)
        except OSError:
            logger.exception("Retention sweep could not remove %s", path)


def start_background_cleanup(
    audio_folder: str,
    upload_folder: str,
    audio_retention_hours: float = AUDIO_RETENTION_HOURS,
) -> threading.Thread:
    """Start a daemon thread that periodically deletes files older
    than `audio_retention_hours` from `audio_folder` and
    `upload_folder`. Safe to call once at app startup."""

    def _loop():
        while True:
            _sweep_once(audio_folder, audio_retention_hours)
            _sweep_once(upload_folder, audio_retention_hours)
            time.sleep(_SWEEP_INTERVAL_SECONDS)

    thread = threading.Thread(target=_loop, daemon=True, name="lawlens-retention-sweep")
    thread.start()
    logger.info(
        "Started retention sweep thread (retention=%.1fh, interval=%ds)",
        audio_retention_hours,
        _SWEEP_INTERVAL_SECONDS,
    )
    return thread
