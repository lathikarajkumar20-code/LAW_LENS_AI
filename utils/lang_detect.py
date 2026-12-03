"""
Language detection for documents, based on Unicode script ranges.

Script-range detection is more reliable here than a statistical
language-ID library: legal documents are short on the kind of common
words statistical detectors lean on, but Tamil/Telugu/Devanagari/Latin
scripts occupy completely disjoint Unicode blocks, so counting
characters per block is unambiguous and needs no extra dependency or
downloaded model.
"""

import re

# (language code, human name, Unicode block range)
_SCRIPT_RANGES = [
    ("hi", "Hindi", (0x0900, 0x097F)),   # Devanagari
    ("ta", "Tamil", (0x0B80, 0x0BFF)),   # Tamil
    ("te", "Telugu", (0x0C00, 0x0C7F)),  # Telugu
    ("kn", "Kannada", (0x0C80, 0x0CFF)), # Kannada
]

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
}


def detect_document_language(text, default="en"):
    """
    Return the language code ('en', 'hi', 'ta', 'te', or 'kn') whose script
    accounts for the most letters in `text`. Falls back to `default`
    if the text is empty or has no letters in a recognized script
    (i.e. it's presumed to be Latin-script / English).
    """
    if not text:
        return default

    counts = {code: 0 for code, _, _ in _SCRIPT_RANGES}

    for ch in text:
        cp = ord(ch)
        for code, _, (lo, hi) in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[code] += 1
                break

    best_code = max(counts, key=counts.get)
    best_count = counts[best_code]

    # Require a reasonable amount of script-specific text before
    # concluding it's not English -- a stray Tamil word in an
    # otherwise-English document shouldn't flip the whole pipeline.
    latin_letters = len(re.findall(r"[A-Za-z]", text))

    if best_count > 20 and best_count > latin_letters * 0.15:
        return best_code

    return default
