"""
Document summarization.

For English, a small distilled BART model is used via `transformers`
when it's available and its weights can be loaded (pulled from
Hugging Face Hub on first run, which needs network access). If that
fails -- no internet, no torch installed, low memory -- we fall back
to a dependency-light extractive summary.

For Hindi, Tamil, and Telugu there's no bundled multilingual model
(adding one would mean a second multi-hundred-MB download and a much
heavier install for what's meant to be a lightweight app), so those
always use the extractive summarizer. It's frequency-based and works
reasonably well across languages once tokenization is Unicode-aware,
which was the main thing that needed fixing to support non-Latin
scripts at all.
"""

import re

_summarizer = None
_summarizer_load_failed = False


def _get_summarizer():
    global _summarizer, _summarizer_load_failed

    if _summarizer is not None:
        return _summarizer
    if _summarizer_load_failed:
        return None

    try:
        from transformers import pipeline
        _summarizer = pipeline(
            "summarization",
            model="sshleifer/distilbart-cnn-12-6",
        )
        return _summarizer
    except Exception:
        _summarizer_load_failed = True
        return None


# Matches a run of "letter" characters in any script (Unicode-aware),
# excluding digits/punctuation/marks -- used for word tokenization
# instead of the old Latin-only [a-zA-Z']+ pattern.
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for",
    "is", "are", "was", "were", "be", "by", "with", "as", "at",
    "this", "that", "shall", "will", "any", "such", "may", "it",
}


def _extractive_fallback(text, sentence_count=4, lang="en"):
    """
    Frequency-based extractive summary: score sentences by how many
    "important" tokens they contain, return the highest-scoring ones
    in their original order. Tokenization is Unicode-aware so this
    works for Hindi/Tamil/Telugu as well as English.
    """
    sentences = re.split(r"(?<=[.!?।॥])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) <= sentence_count:
        return " ".join(sentences)

    stopwords = _STOPWORDS_EN if lang == "en" else set()

    word_freq = {}
    for sentence in sentences:
        for word in _WORD_RE.findall(sentence.lower() if lang == "en" else sentence):
            if word not in stopwords:
                word_freq[word] = word_freq.get(word, 0) + 1

    scored = []
    for idx, sentence in enumerate(sentences):
        words = _WORD_RE.findall(sentence.lower() if lang == "en" else sentence)
        score = sum(word_freq.get(w, 0) for w in words) / (len(words) or 1)
        scored.append((score, idx, sentence))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:sentence_count]
    top.sort(key=lambda x: x[1])  # restore original order
    return " ".join(s for _, _, s in top)


def _chunk_text(text, size):
    """Split `text` into pieces of at most ~`size` chars, on sentence ends."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks or [text[:size]]


def summarize_text(text, lang="en", max_length=150, min_length=40):
    """
    Return a short summary of `text`. For English, tries the
    transformer model first and falls back to extractive summarization.
    For Hindi/Tamil/Telugu, always uses extractive summarization (see
    module docstring for why).
    """
    if not text or not text.strip():
        return ""

    if lang == "en":
        summarizer = _get_summarizer()
        if summarizer is not None:
            try:
                # Summarize the WHOLE document in chunks (the model only
                # accepts ~2000 chars at a time), so clauses near the end
                # of a contract aren't silently ignored. Capped at 4 chunks
                # to keep the request fast.
                chunks = _chunk_text(text, 1800)[:4]
                per_chunk_max = max(40, max_length // len(chunks))
                per_chunk_min = min(min_length, max(10, per_chunk_max // 2))
                parts = []
                for chunk in chunks:
                    out = summarizer(
                        chunk,
                        max_length=per_chunk_max,
                        min_length=per_chunk_min,
                        do_sample=False,
                    )
                    parts.append(out[0]["summary_text"].strip())
                return " ".join(parts)
            except Exception:
                pass  # fall through to extractive summary

    return _extractive_fallback(text, lang=lang)
