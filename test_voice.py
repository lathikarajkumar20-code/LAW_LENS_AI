"""Run: python test_voice.py  -- tests every supported language and prints WHY it fails."""
from utils.ai_voice import text_to_speech

SAMPLES = {
    "en": "Welcome to Law Lens AI. Your document has been analyzed.",
    "hi": "लॉ लेंस एआई में आपका स्वागत है।",
    "ta": "லா லென்ஸ் ஏஐ-க்கு வரவேற்கிறோம்.",
    "te": "లా లెన్స్ ఏఐకి స్వాగతం.",
    "kn": "ಲಾ ಲೆನ್ಸ್ ಎಐಗೆ ಸ್ವಾಗತ.",
}

for lang, text in SAMPLES.items():
    path = text_to_speech(text, lang=lang)
    print(f"{lang}: {'OK -> ' + path if path else 'FAILED (see [ai_voice] lines above)'}")
