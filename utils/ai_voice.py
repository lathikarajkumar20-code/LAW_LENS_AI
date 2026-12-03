"""
Text-to-speech narration for the 5 supported languages (English, Hindi,
Tamil, Telugu, Kannada).

Engines are tried in order, so one service being down or blocking you
doesn't mean "no audio":

  1. Microsoft Edge neural voices via `edge-tts` (best quality). Every
     language has 2-3 candidate voices; if one is retired or rejected the
     next is tried.
  2. Google Translate TTS via `gTTS` (works for all 5 languages, simple
     and independent of edge-tts's websocket protocol).
  3. If both fail, text_to_speech() returns None and result.html shows the
     browser's built-in speech button instead.

Every failure is logged with a plain-English cause (see _diagnose), so
"no audio" is never a silent mystery.
"""

import asyncio
import logging
import os
import threading
import uuid

logger = logging.getLogger("lawlens.voice")

AUDIO_DIR = os.path.join("static", "audio")

# Candidate edge-tts voices per language, best first.
VOICES_BY_LANGUAGE = {
    "en": ["en-US-AriaNeural", "en-IN-NeerjaNeural", "en-US-GuyNeural"],
    "hi": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
    "ta": ["ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"],
    "te": ["te-IN-ShrutiNeural", "te-IN-MohanNeural"],
    "kn": ["kn-IN-SapnaNeural", "kn-IN-GaganNeural"],
}

# Kept for backwards compatibility with older imports.
VOICE = VOICES_BY_LANGUAGE["en"][0]

GTTS_LANG = {"en": "en", "hi": "hi", "ta": "ta", "te": "te", "kn": "kn"}

# Very long text makes synthesis slow and increases failure odds.
MAX_TTS_CHARS = 1500


def _diagnose(exc):
    """Turn a raw exception into a plain-English hint."""
    text = repr(exc)
    if "403" in text:
        return "Microsoft rejected the request (403). Run: pip install -U edge-tts"
    if isinstance(exc, ImportError) or "ModuleNotFoundError" in text:
        return "A TTS package is not installed. Run: pip install -r requirements.txt"
    if any(k in text for k in ("DNS", "Name or service", "Connect", "Timeout", "timed out", "Max retries")):
        return "This machine cannot reach the TTS service (no internet / firewall / host blocks it)."
    if "NoAudioReceived" in text:
        return "No audio returned: the voice may be retired or the text unsupported."
    return "Unknown -- see the full error."


def _run_async(coro_factory):
    """Run an async job to completion in its own thread + event loop.

    Works whether or not the calling thread already has a running loop
    (Flask dev server, gunicorn gthread/gevent, Jupyter...), which the old
    asyncio.run()/RuntimeError dance did not reliably handle.
    """
    result = {}

    def _worker():
        try:
            asyncio.run(coro_factory())
        except BaseException as exc:  # noqa: BLE001 - reported to caller
            result["error"] = exc

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=45)
    if thread.is_alive():
        raise TimeoutError("edge-tts timed out after 45s")
    if "error" in result:
        raise result["error"]


async def _synthesize(text, output_path, voice):
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def _edge_tts(text, output_path, lang, voice=None):
    """Try each candidate edge voice. Returns True on success."""
    voices = [voice] if voice else VOICES_BY_LANGUAGE.get(lang, VOICES_BY_LANGUAGE["en"])
    for v in voices:
        for attempt in range(2):  # edge-tts sometimes drops the first connection
            try:
                _run_async(lambda v=v: _synthesize(text, output_path, v))
                if _valid_file(output_path):
                    return True
                raise RuntimeError("edge-tts produced an empty file")
            except Exception as exc:  # network, 403, bad voice...
                _remove(output_path)
                logger.warning("edge-tts voice=%s attempt=%d failed: %r -- %s", v, attempt + 1, exc, _diagnose(exc))
                print(f"[ai_voice] edge-tts voice={v} failed: {exc!r}\n[ai_voice] Likely cause: {_diagnose(exc)}")
                # A network-level failure won't be fixed by another voice.
                if "DNS" in repr(exc) or "Name or service" in repr(exc):
                    return False
    return False


def _gtts(text, output_path, lang):
    """Second engine: Google Translate TTS. Returns True on success."""
    try:
        from gtts import gTTS

        gTTS(text=text, lang=GTTS_LANG.get(lang, "en")).save(output_path)
        if _valid_file(output_path):
            return True
        raise RuntimeError("gTTS produced an empty file")
    except Exception as exc:
        _remove(output_path)
        logger.warning("gTTS failed: %r -- %s", exc, _diagnose(exc))
        print(f"[ai_voice] gTTS failed: {exc!r}\n[ai_voice] Likely cause: {_diagnose(exc)}")
        return False


def _valid_file(path):
    return os.path.exists(path) and os.path.getsize(path) > 0


def _remove(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def text_to_speech(text, filename=None, lang="en", voice=None):
    """
    Convert `text` to an mp3 and return its path relative to the app root
    (e.g. "static/audio/abc123.mp3"), or None if every engine failed.

    `voice` forces one specific edge-tts voice (skips the candidate list).
    """
    if not text or not text.strip():
        return None

    text = text.strip()
    if len(text) > MAX_TTS_CHARS:
        cut = text[:MAX_TTS_CHARS]
        # End on a sentence boundary where possible.
        for stop in ("। ", ". ", "! ", "? ", "।", "."):
            idx = cut.rfind(stop)
            if idx > MAX_TTS_CHARS // 2:
                cut = cut[: idx + len(stop)]
                break
        text = cut

    os.makedirs(AUDIO_DIR, exist_ok=True)
    if filename is None:
        filename = f"{uuid.uuid4().hex}.mp3"
    output_path = os.path.join(AUDIO_DIR, filename)

    if _edge_tts(text, output_path, lang, voice) or _gtts(text, output_path, lang):
        # Forward slashes: this value becomes a URL (Windows os.path.join uses \).
        return output_path.replace(os.sep, "/")

    logger.error("All TTS engines failed for lang=%s; the browser voice fallback will be used.", lang)
    return None
