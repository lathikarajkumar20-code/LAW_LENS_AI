"""
Rule-based NLP for turning legal text into something a non-lawyer can
read in one pass, now in English, Hindi, Tamil, Telugu, and Kannada:

- clean_text          -> normalize whitespace / PDF extraction artifacts (language-agnostic)
- simplify_text        -> swap legalese for plain-language equivalents, per language
- extract_key_sections -> pull out the clauses that actually matter, per language
- detect_risk          -> flag clauses worth a second look, with why, per language

IMPORTANT CAVEAT: the Hindi, Tamil, Telugu, and Kannada glossaries
below were hand-written by someone who is not a native speaker of any
of the four. They cover common contract-risk vocabulary reasonably
well, but have not been reviewed by a native speaker. Treat the
non-English output as a solid first pass, not a verified translation
-- get it checked before relying on it for anything consequential.

All functions take an optional `lang` argument ('en', 'hi', 'ta',
'te', 'kn'), defaulting to English if omitted or unrecognized.
"""

import re


# ---------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------

def _split_sentences(text, lang="en"):
    if lang == "en":
        try:
            import nltk
            try:
                nltk.data.find("tokenizers/punkt_tab")
            except LookupError:
                nltk.download("punkt_tab", quiet=True)
            from nltk.tokenize import sent_tokenize
            return [s.strip() for s in sent_tokenize(text) if s.strip()]
        except Exception:
            raw = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)
            return [s.strip() for s in raw if s.strip()]

    # Hindi/Tamil/Telugu: split on Latin sentence punctuation (common in
    # digitally-typed Indian documents) as well as the Devanagari danda
    # ("।") and double danda ("॥") used in traditional Hindi prose.
    raw = re.split(r"(?<=[.!?।॥])\s+", text)
    return [s.strip() for s in raw if s.strip()]


# ---------------------------------------------------------------------
# clean_text (language-agnostic)
# ---------------------------------------------------------------------

def clean_text(text):
    """
    Normalize whitespace and strip common PDF-extraction artifacts
    (stray page numbers, hyphenated line breaks, repeated blank lines).
    Works the same regardless of script/language.
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"(?m)^\s*(Page\s+)?\d+(\s+of\s+\d+)?\s*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------
# simplify_text -- per-language jargon glossaries
# ---------------------------------------------------------------------

_JARGON_MAP_EN = [
    (r"\bshall not\b", "must not"),
    (r"\bshall\b", "must"),
    (r"\bhereinafter referred to as\b", "called"),
    (r"\bhereinafter\b", "from here on"),
    (r"\bherein\b", "in this document"),
    (r"\bhereof\b", "of this document"),
    (r"\bhereby\b", ""),
    (r"\bhereto\b", "to this agreement"),
    (r"\bthereof\b", "of that"),
    (r"\bwhereas\b", "given that"),
    (r"\bnotwithstanding\b", "despite"),
    (r"\bprior to\b", "before"),
    (r"\bsubsequent to\b", "after"),
    (r"\bin the event that\b", "if"),
    (r"\bin the event of\b", "if there is"),
    (r"\bpursuant to\b", "under"),
    (r"\bin accordance with\b", "following"),
    (r"\bindemnify and hold harmless\b", "cover any losses for"),
    (r"\bindemnify\b", "cover the losses of"),
    (r"\bliable for\b", "responsible for"),
    (r"\bliability\b", "responsibility"),
    (r"\bterminated\b", "ended"),
    (r"\bterminate\b", "end"),
    (r"\btermination\b", "ending"),
    (r"\bmaintain confidentiality of\b", "keep private"),
    (r"\bat its sole discretion\b", "however it decides, with no obligation to explain"),
    (r"\bnull and void\b", "cancelled"),
    (r"\bwaive\b", "give up the right to"),
    (r"\bwaiver\b", "giving up a right"),
    (r"\bforce majeure\b", "events outside anyone's control (like disasters)"),
    (r"\bconfidentiality\b", "keeping information private"),
    (r"\bconfidential\b", "private"),
    (r"\bthe parties\b", "both sides"),
    (r"\ba party\b", "one of the people signing this"),
    (r"\bexecute this agreement\b", "sign this agreement"),
    (r"\bexecuted\b", "signed"),
    (r"\bgoverning law\b", "which state/country's laws apply"),
    (r"\bjurisdiction\b", "which court handles disputes"),
    (r"\bremedy\b", "way to fix the problem"),
    (r"\bbreach\b", "violation"),
    (r"\bin breach of\b", "breaking"),
    (r"\bconstrued\b", "interpreted"),
    (r"\baforementioned\b", "mentioned above"),
    (r"\bsaid tenant\b", "the tenant"),
    (r"\bsaid landlord\b", "the landlord"),
    (r"\bupon\b", "on"),
    (r"\butilize\b", "use"),
    (r"\bcommence\b", "start"),
    (r"\bin lieu of\b", "instead of"),
    (r"\bnull\b", "invalid"),
]

_JARGON_MAP_HI = [
    ("क्षतिपूर्ति देगा", "नुकसान की भरपाई करेगा"),
    ("क्षतिपूर्ति करेगा", "नुकसान की भरपाई करेगा"),
    ("उत्तरदायी होगा", "जिम्मेदार होगा"),
    ("दायित्व", "जिम्मेदारी"),
    ("समाप्त कर सकता है", "रद्द कर सकता है"),
    ("समाप्ति", "रद्द होना"),
    ("स्वतः नवीनीकरण", "अपने आप जारी"),
    ("पूर्व सूचना के बिना", "बिना पहले बताए"),
    ("बिना सूचना के", "बिना बताए"),
    ("एतद्द्वारा", ""),
    ("उपरोक्त", "ऊपर बताया गया"),
    ("यथाशीघ्र", "जल्द से जल्द"),
    ("पक्षकार", "दोनों पक्ष"),
    ("निष्पादित", "हस्ताक्षरित"),
    ("गोपनीयता बनाए रखेगा", "जानकारी को निजी रखेगा"),
    ("न्यायक्षेत्र", "कौन सी अदालत मामला देखेगी"),
    ("शासित होगा", "के अनुसार चलेगा"),
    ("अपने विवेक पर", "अपनी मर्जी से, बिना कारण बताए"),
    # --- expanded set (see README note on glossary coverage) ---
    ("इसके पश्चात", "इसके बाद"),
    ("इसके बावजूद", "फिर भी"),
    ("इसके होते हुए भी", "फिर भी"),
    ("से पूर्व", "से पहले"),
    ("के पश्चात", "के बाद"),
    ("उस स्थिति में जब", "यदि"),
    ("की स्थिति में", "अगर ऐसा हो तो"),
    ("के अनुपालन में", "के मुताबिक"),
    ("के अनुसरण में", "के तहत"),
    ("शून्य और अमान्य", "पूरी तरह रद्द"),
    ("अप्रत्याशित घटना", "अनियंत्रित परिस्थितियाँ (जैसे प्राकृतिक आपदा)"),
    ("दैवीय आपदा", "प्राकृतिक आपदा"),
    ("एक पक्ष", "हस्ताक्षरकर्ताओं में से एक"),
    ("करार निष्पादित करेगा", "करार पर हस्ताक्षर करेगा"),
    ("समझौता निष्पादित करेगा", "समझौते पर हस्ताक्षर करेगा"),
    ("शासी कानून", "कौन सा कानून लागू होगा"),
    ("उपचार का अधिकार", "समस्या ठीक करवाने का अधिकार"),
    ("उल्लंघन में", "तोड़ने पर"),
    ("व्याख्या की जाएगी", "समझा जाएगा"),
    ("उक्त किरायेदार", "किरायेदार"),
    ("उक्त मकान मालिक", "मकान मालिक"),
    ("प्रारंभ करेगा", "शुरू करेगा"),
    ("के स्थान पर", "की जगह"),
    ("शून्य", "अमान्य"),
    ("उपयोग करेगा", "इस्तेमाल करेगा"),
    ("प्रतिबंधित", "मना"),
    ("अनुबंध की शर्तें", "समझौते के नियम"),
    ("पूर्वोक्त", "ऊपर बताया गया"),
    ("यथावत", "जैसा है वैसा ही"),
    ("सम्यक विचार", "उचित रूप से सोच-विचार करके"),
]

_JARGON_MAP_TA = [
    ("இழப்பீடு அளிப்பார்", "நஷ்டத்தை ஈடுகட்டுவார்"),
    ("பொறுப்பாக இருப்பார்", "பொறுப்பேற்பார்"),
    ("பொறுப்பு", "பொறுப்பு (பாதிப்புக்கான பொறுப்பு)"),
    ("நிறுத்தலாம்", "ரத்து செய்யலாம்"),
    ("நிறுத்தம்", "ரத்து"),
    ("தானாக புதுப்பிக்கப்படும்", "தானாகவே தொடரும்"),
    ("முன் அறிவிப்பு இல்லாமல்", "முன்கூட்டியே சொல்லாமல்"),
    ("அறிவிப்பு இல்லாமல்", "தெரிவிக்காமல்"),
    ("இதன் மூலம்", ""),
    ("மேற்கூறிய", "மேலே சொன்ன"),
    ("தரப்பினர்", "இரு தரப்பினரும்"),
    ("கையொப்பமிடப்பட்ட", "கையெழுத்திடப்பட்ட"),
    ("இரகசியத்தன்மையை பேணுவார்", "தகவலை ரகசியமாக வைப்பார்"),
    ("அதிகார வரம்பு", "எந்த நீதிமன்றம் பார்க்கும்"),
    ("நிர்வகிக்கப்படும்", "படி நடைபெறும்"),
    ("தன் விருப்பப்படி", "தன் விருப்பப்படி, காரணம் சொல்லாமல்"),
    # --- expanded set (see README note on glossary coverage) ---
    ("இதற்குப் பின்", "இதற்குப் பிறகு"),
    ("இதன் போதிலும்", "இருந்தபோதிலும்"),
    ("என்றாலும்", "இருந்தும்"),
    ("க்கு முன்", "முன்பு"),
    ("க்குப் பின்", "பின்னர்"),
    ("அவ்வாறு நேரிடின்", "அப்படி என்றால்"),
    ("ஏற்பட்டால்", "நடந்தால்"),
    ("இணங்க", "இன் கீழ்"),
    ("இதற்கிணங்க", "இதன்படி"),
    ("செல்லாது மற்றும் இரத்தானது", "முழுவதுமாக ரத்து"),
    ("இயற்கை பேரிடர்", "கட்டுப்பாட்டிற்கு அப்பாற்பட்ட நிகழ்வுகள் (பேரிடர் போன்றவை)"),
    ("ஒரு தரப்பினர்", "கையொப்பமிடுபவர்களில் ஒருவர்"),
    ("ஒப்பந்தத்தை நிறைவேற்றுவார்", "ஒப்பந்தத்தில் கையொப்பமிடுவார்"),
    ("நிர்வாக சட்டம்", "எந்த சட்டம் பொருந்தும்"),
    ("தீர்வு பெறும் உரிமை", "பிரச்சினையை சரிசெய்யக் கோரும் உரிமை"),
    ("மீறலில்", "மீறுதல்"),
    ("விளக்கப்படும்", "புரிந்துகொள்ளப்படும்"),
    ("மேற்படி வாடகைதாரர்", "வாடகைதாரர்"),
    ("மேற்படி வீட்டு உரிமையாளர்", "வீட்டு உரிமையாளர்"),
    ("தொடங்கும்", "ஆரம்பிக்கும்"),
    ("க்குப் பதிலாக", "க்கு பதிலாக"),
    ("செல்லாது", "செல்லுபடியாகாது"),
    ("தடைசெய்யப்பட்டது", "அனுமதி இல்லை"),
    ("ஒப்பந்த விதிமுறைகள்", "ஒப்பந்த நிபந்தனைகள்"),
    ("மேற்கூறியவாறு", "மேலே சொன்னபடி"),
    ("இருந்தவாறே", "இருந்தபடியே"),
]

_JARGON_MAP_TE = [
    ("నష్టపరిహారం చెల్లిస్తారు", "నష్టాన్ని భరిస్తారు"),
    ("బాధ్యత వహిస్తారు", "బాధ్యత తీసుకుంటారు"),
    ("బాధ్యత", "బాధ్యత (నష్టానికి బాధ్యత)"),
    ("రద్దు చేయవచ్చు", "ఆపివేయవచ్చు"),
    ("రద్దు", "ఆపివేత"),
    ("స్వయంచాలకంగా పునరుద్ధరించబడుతుంది", "అదే పనిగా పొడిగించబడుతుంది"),
    ("ముందస్తు నోటీసు లేకుండా", "ముందుగా చెప్పకుండా"),
    ("నోటీసు లేకుండా", "చెప్పకుండా"),
    ("పైన పేర్కొన్న", "పైన చెప్పిన"),
    ("పక్షాలు", "ఇరు పక్షాలు"),
    ("సంతకం చేయబడిన", "సంతకం చేసిన"),
    ("గోప్యతను కాపాడతారు", "సమాచారాన్ని రహస్యంగా ఉంచుతారు"),
    ("అధికార పరిధి", "ఏ కోర్టు చూస్తుంది"),
    ("నియంత్రించబడుతుంది", "ప్రకారం నడుస్తుంది"),
    ("తన విచక్షణతో", "తన ఇష్టప్రకారం, కారణం చెప్పకుండా"),
    # --- expanded set (see README note on glossary coverage) ---
    ("దీని తర్వాత", "దీని తరువాత"),
    ("అయినప్పటికీ", "అయినా"),
    ("కి ముందు", "ముందు"),
    ("తదుపరి", "తరువాత"),
    ("అలా జరిగితే", "అలా అయితే"),
    ("జరిగినప్పుడు", "సంభవిస్తే"),
    ("ప్రకారం", "కింద"),
    ("అనుసరించి", "ప్రకారం"),
    ("శూన్యం మరియు చెల్లదు", "పూర్తిగా రద్దు"),
    ("ప్రకృతి వైపరీత్యం", "నియంత్రణకు మించిన సంఘటనలు (విపత్తుల వంటివి)"),
    ("ఒక పక్షం", "సంతకం చేసినవారిలో ఒకరు"),
    ("ఒప్పందాన్ని అమలు చేస్తారు", "ఒప్పందంపై సంతకం చేస్తారు"),
    ("పాలక చట్టం", "ఏ చట్టం వర్తిస్తుంది"),
    ("పరిష్కారం పొందే హక్కు", "సమస్యను సరిదిద్దించే హక్కు"),
    ("ఉల్లంఘనలో", "ఉల్లంఘించడం"),
    ("అర్థం చేసుకోబడుతుంది", "అర్థం చేయబడుతుంది"),
    ("పైన పేర్కొన్న అద్దెదారు", "అద్దెదారు"),
    ("పైన పేర్కొన్న యజమాని", "యజమాని"),
    ("ప్రారంభమవుతుంది", "మొదలవుతుంది"),
    ("కి బదులుగా", "బదులుగా"),
    ("శూన్యం", "చెల్లదు"),
    ("నిషేధించబడింది", "అనుమతి లేదు"),
    ("ఒప్పంద నిబంధనలు", "ఒప్పంద షరతులు"),
    ("పైన తెలిపిన విధంగా", "పైన చెప్పినట్లు"),
]

_JARGON_MAP_KN = [
    ("ಪರಿಹಾರ ನೀಡುತ್ತಾರೆ", "ನಷ್ಟವನ್ನು ಸರಿದೂಗಿಸುತ್ತಾರೆ"),
    ("ಜವಾಬ್ದಾರರಾಗಿರುತ್ತಾರೆ", "ಹೊಣೆಗಾರರಾಗಿರುತ್ತಾರೆ"),
    ("ಜವಾಬ್ದಾರಿ", "ಹೊಣೆಗಾರಿಕೆ"),
    ("ರದ್ದುಗೊಳಿಸಬಹುದು", "ನಿಲ್ಲಿಸಬಹುದು"),
    ("ಅಂತ್ಯಗೊಳಿಸುವಿಕೆ", "ರದ್ದತಿ"),
    ("ಸ್ವಯಂಚಾಲಿತವಾಗಿ ನವೀಕರಣಗೊಳ್ಳುತ್ತದೆ", "ತಾನಾಗಿಯೇ ಮುಂದುವರಿಯುತ್ತದೆ"),
    ("ಮುಂಚಿತ ಸೂಚನೆ ಇಲ್ಲದೆ", "ಮೊದಲೇ ತಿಳಿಸದೆ"),
    ("ಸೂಚನೆ ಇಲ್ಲದೆ", "ತಿಳಿಸದೆ"),
    ("ಈ ಮೂಲಕ", ""),
    ("ಮೇಲೆ ತಿಳಿಸಿದ", "ಮೇಲೆ ಹೇಳಿದ"),
    ("ಪಕ್ಷಗಳು", "ಎರಡೂ ಕಡೆಯವರು"),
    ("ಸಹಿ ಮಾಡಲಾದ", "ಸಹಿ ಹಾಕಿದ"),
    ("ಗೌಪ್ಯತೆ ಕಾಪಾಡುತ್ತಾರೆ", "ಮಾಹಿತಿಯನ್ನು ಖಾಸಗಿಯಾಗಿ ಇಡುತ್ತಾರೆ"),
    ("ನ್ಯಾಯವ್ಯಾಪ್ತಿ", "ಯಾವ ನ್ಯಾಯಾಲಯ ನೋಡುತ್ತದೆ"),
    ("ನಿಯಂತ್ರಿಸಲ್ಪಡುತ್ತದೆ", "ಪ್ರಕಾರ ನಡೆಯುತ್ತದೆ"),
    ("ಸ್ವಂತ ವಿವೇಚನೆಯಿಂದ", "ತನ್ನ ಇಷ್ಟದಂತೆ, ಕಾರಣ ಹೇಳದೆ"),
    # --- expanded set (see README note on glossary coverage) ---
    ("ಇದರ ನಂತರ", "ಇದಾದ ನಂತರ"),
    ("ಆದಾಗ್ಯೂ", "ಆದರೂ"),
    ("ಗಿಂತ ಮೊದಲು", "ಮೊದಲು"),
    ("ನಂತರದಲ್ಲಿ", "ನಂತರ"),
    ("ಹಾಗೇನಾದರೂ ಆದರೆ", "ಹಾಗಿದ್ದರೆ"),
    ("ಸಂಭವಿಸಿದರೆ", "ನಡೆದರೆ"),
    ("ಅನುಸಾರ", "ಪ್ರಕಾರ"),
    ("ಅನುಸರಿಸಿ", "ಪ್ರಕಾರ"),
    ("ಶೂನ್ಯ ಮತ್ತು ಅಮಾನ್ಯ", "ಸಂಪೂರ್ಣವಾಗಿ ರದ್ದು"),
    ("ಪ್ರಕೃತಿ ವಿಕೋಪ", "ನಿಯಂತ್ರಣಕ್ಕೆ ಮೀರಿದ ಘಟನೆಗಳು (ವಿಪತ್ತುಗಳಂತಹ)"),
    ("ಒಂದು ಪಕ್ಷ", "ಸಹಿ ಮಾಡುವವರಲ್ಲಿ ಒಬ್ಬರು"),
    ("ಒಪ್ಪಂದವನ್ನು ಜಾರಿಗೊಳಿಸುತ್ತಾರೆ", "ಒಪ್ಪಂದಕ್ಕೆ ಸಹಿ ಹಾಕುತ್ತಾರೆ"),
    ("ಆಡಳಿತ ಕಾನೂನು", "ಯಾವ ಕಾನೂನು ಅನ್ವಯಿಸುತ್ತದೆ"),
    ("ಪರಿಹಾರೋಪಾಯ", "ಸಮಸ್ಯೆ ಸರಿಪಡಿಸುವ ಮಾರ್ಗ"),
    ("ಉಲ್ಲಂಘನೆಯಲ್ಲಿ", "ಉಲ್ಲಂಘಿಸುವುದು"),
    ("ವ್ಯಾಖ್ಯಾನಿಸಲಾಗುತ್ತದೆ", "ಅರ್ಥ ಮಾಡಿಕೊಳ್ಳಲಾಗುತ್ತದೆ"),
    ("ಮೇಲ್ಕಂಡ ಬಾಡಿಗೆದಾರ", "ಬಾಡಿಗೆದಾರ"),
    ("ಮೇಲ್ಕಂಡ ಮನೆ ಮಾಲೀಕ", "ಮನೆ ಮಾಲೀಕ"),
    ("ಪ್ರಾರಂಭವಾಗುತ್ತದೆ", "ಆರಂಭವಾಗುತ್ತದೆ"),
    ("ಬದಲಿಗೆ", "ಬದಲಾಗಿ"),
    ("ಅಮಾನ್ಯ", "ಚಲಾವಣೆ ಇಲ್ಲ"),
    ("ನಿಷೇಧಿಸಲಾಗಿದೆ", "ಅನುಮತಿ ಇಲ್ಲ"),
    ("ಒಪ್ಪಂದದ ನಿಯಮಗಳು", "ಒಪ್ಪಂದದ ಷರತ್ತುಗಳು"),
    ("ಮೇಲೆ ತಿಳಿಸಿದಂತೆ", "ಮೇಲೆ ಹೇಳಿದಂತೆ"),
]

_COMPILED_JARGON = {
    "en": [(re.compile(pat, re.IGNORECASE), repl) for pat, repl in _JARGON_MAP_EN],
    "hi": [(re.compile(re.escape(pat)), repl) for pat, repl in _JARGON_MAP_HI],
    "ta": [(re.compile(re.escape(pat)), repl) for pat, repl in _JARGON_MAP_TA],
    "te": [(re.compile(re.escape(pat)), repl) for pat, repl in _JARGON_MAP_TE],
    "kn": [(re.compile(re.escape(pat)), repl) for pat, repl in _JARGON_MAP_KN],
}


def simplify_text(text, lang="en"):
    """
    Produce a plain-language version of `text` by swapping legal
    boilerplate for everyday words. Glossary-driven, not a full
    paraphrase -- it keeps every substantive fact from the original,
    it just makes the wording easier to read.
    """
    if not text:
        return ""

    jargon_map = _COMPILED_JARGON.get(lang, _COMPILED_JARGON["en"])
    sentences = _split_sentences(text, lang)
    simplified_sentences = []

    for sentence in sentences:
        simplified = sentence
        for pattern, replacement in jargon_map:
            simplified = pattern.sub(replacement, simplified)

        simplified = re.sub(r"\s{2,}", " ", simplified).strip()
        simplified = re.sub(r"\s+([,.;:।])", r"\1", simplified)

        if lang == "en" and len(simplified) > 220:
            parts = re.split(r";\s*|\s+provided that\s+", simplified)
            simplified = ". ".join(p.strip().rstrip(".") for p in parts if p.strip()) + "."

        if simplified:
            if lang == "en":
                simplified = simplified[0].upper() + simplified[1:]
            simplified_sentences.append(simplified)

    separator = " " if lang == "en" else " "
    return separator.join(simplified_sentences)


# ---------------------------------------------------------------------
# extract_key_sections -- per-language clause keywords
# ---------------------------------------------------------------------

_CLAUSE_KEYWORDS_EN = [
    "terminat", "renew", "notice", "liab", "indemnif", "confidential",
    "penalt", "fee", "deposit", "refund", "payment", "breach", "default",
    "arbitrat", "dispute", "govern", "jurisdiction", "warrant", "waive",
    "assign", "sublet", "sublease", "insurance", "damages", "force majeure",
]

_CLAUSE_KEYWORDS_HI = [
    "समाप्त", "नवीनीकरण", "सूचना", "उत्तरदायी", "दायित्व", "क्षतिपूर्ति",
    "गोपनीय", "जुर्माना", "शास्ति", "शुल्क", "जमा", "वापसी", "भुगतान",
    "उल्लंघन", "मध्यस्थता", "विवाद", "अधिकार क्षेत्र", "बीमा", "क्षति", "बेदखली",
]

_CLAUSE_KEYWORDS_TA = [
    "நிறுத்த", "ரத்து", "புதுப்பித்தல்", "அறிவிப்பு", "பொறுப்பு", "இழப்பீடு",
    "இரகசிய", "அபராதம்", "கட்டணம்", "வைப்பு", "திரும்ப", "செலுத்து",
    "மீறல்", "நடுவர்", "தகராறு", "அதிகார வரம்பு", "காப்பீடு", "சேதம்", "வெளியேற்றம்",
]

_CLAUSE_KEYWORDS_TE = [
    "రద్దు", "పునరుద్ధరణ", "నోటీసు", "బాధ్యత", "నష్టపరిహారం", "గోప్య",
    "జరిమానా", "రుసుము", "డిపాజిట్", "తిరిగి", "చెల్లింపు", "ఉల్లంఘన",
    "మధ్యవర్తిత్వం", "వివాదం", "అధికార పరిధి", "బీమా", "నష్టం", "తొలగింపు",
]

_CLAUSE_KEYWORDS_KN = [
    "ರದ್ದು", "ಅಂತ್ಯ", "ನವೀಕರಣ", "ಸೂಚನೆ", "ಜವಾಬ್ದಾರಿ", "ಪರಿಹಾರ",
    "ಗೌಪ್ಯ", "ದಂಡ", "ಶುಲ್ಕ", "ಠೇವಣಿ", "ಮರುಪಾವತಿ", "ಪಾವತಿ",
    "ಉಲ್ಲಂಘನೆ", "ಮಧ್ಯಸ್ಥಿಕೆ", "ವಿವಾದ", "ನ್ಯಾಯವ್ಯಾಪ್ತಿ", "ವಿಮೆ", "ಹಾನಿ", "ಹೊರಹಾಕುವಿಕೆ",
]

_CLAUSE_KEYWORDS = {
    "en": _CLAUSE_KEYWORDS_EN,
    "hi": _CLAUSE_KEYWORDS_HI,
    "ta": _CLAUSE_KEYWORDS_TA,
    "te": _CLAUSE_KEYWORDS_TE,
    "kn": _CLAUSE_KEYWORDS_KN,
}


def extract_key_sections(text, lang="en", max_clauses=12):
    """
    Return the sentences most likely to be substantive contract clauses
    (as opposed to boilerplate framing), ranked by how many
    clause-relevant keywords they contain.
    """
    keywords = _CLAUSE_KEYWORDS.get(lang, _CLAUSE_KEYWORDS["en"])
    sentences = _split_sentences(text, lang)
    scored = []

    for sentence in sentences:
        haystack = sentence.lower() if lang == "en" else sentence
        score = sum(1 for kw in keywords if kw in haystack)
        if score > 0 and len(sentence.split()) >= 4:
            scored.append((score, sentence))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = [sentence for _, sentence in scored[:max_clauses]]

    top_set = set(top)
    ordered = [s for s in sentences if s in top_set]
    return ordered if ordered else top


# ---------------------------------------------------------------------
# detect_risk -- per-language risk patterns
# ---------------------------------------------------------------------

# (keyword/phrase, severity weight, plain-language reason)
_RISK_PATTERNS_EN = [
    (r"\bnon-?refundable\b", 3, "Money described here won't be returned to you, under any circumstances."),
    (r"\bwithout notice\b", 3, "This lets the other party act without warning you first."),
    (r"\bsole discretion\b", 2, "This gives the other party full control over the decision, with no set standard."),
    (r"\bautomatic(ally)? renew", 3, "The agreement can renew itself unless you actively cancel it."),
    (r"\bpenalt(y|ies)\b", 2, "There's a financial penalty attached to this clause."),
    (r"\bforfeit", 3, "You could lose money or property under this clause."),
    (r"\bwaive[sd]?\b|\bwaiver\b", 3, "You may be giving up a legal right by agreeing to this."),
    (r"\bindemnif", 3, "You may be responsible for covering the other party's losses or legal costs."),
    (r"\bunilateral", 2, "One side can make this decision alone."),
    (r"\bliquidated damages\b", 2, "A pre-set penalty amount applies if something goes wrong."),
    (r"\bbinding arbitration\b", 2, "You may be giving up your right to go to court."),
    (r"\bpersonal(ly)? liable\b|\bpersonal guarantee\b", 3, "You personally (not just a company) could be held financially responsible."),
    (r"\blate fee\b|\binterest\b", 1, "Extra charges may apply if a payment is late."),
    (r"\bearly termination fee\b", 2, "Ending the agreement early will cost you money."),
    (r"\bjoint and several\b", 2, "Any one signer can be held responsible for the entire obligation."),
    (r"\beviction\b", 2, "This clause relates to being forced to leave the property."),
    (r"\bsecurity deposit\b", 1, "This clause covers money held by the other party as security."),
]

_RISK_PATTERNS_HI = [
    ("अप्रतिदेय", 3, "यहां बताया गया पैसा किसी भी स्थिति में वापस नहीं किया जाएगा।"),
    ("वापसी योग्य नहीं", 3, "यहां बताया गया पैसा किसी भी स्थिति में वापस नहीं किया जाएगा।"),
    ("बिना सूचना के", 3, "यह दूसरे पक्ष को आपको पहले बताए बिना कार्रवाई करने देता है।"),
    ("पूर्व सूचना के बिना", 3, "यह दूसरे पक्ष को आपको पहले बताए बिना कार्रवाई करने देता है।"),
    ("स्वतः नवीनीकरण", 3, "यदि आप सक्रिय रूप से रद्द नहीं करते हैं तो यह अनुबंध अपने आप जारी रह सकता है।"),
    ("जुर्माना", 2, "इस खंड से आर्थिक जुर्माना जुड़ा है।"),
    ("शास्ति", 2, "इस खंड से आर्थिक दंड जुड़ा है।"),
    ("क्षतिपूर्ति", 3, "आप दूसरे पक्ष के नुकसान या कानूनी खर्च के लिए ज़िम्मेदार हो सकते हैं।"),
    ("मध्यस्थता", 2, "आप अदालत जाने का अधिकार खो सकते हैं।"),
    ("व्यक्तिगत रूप से उत्तरदायी", 3, "आप व्यक्तिगत रूप से (केवल कंपनी नहीं) वित्तीय रूप से ज़िम्मेदार हो सकते हैं।"),
    ("व्यक्तिगत गारंटी", 3, "आप व्यक्तिगत रूप से (केवल कंपनी नहीं) वित्तीय रूप से ज़िम्मेदार हो सकते हैं।"),
    ("विलंब शुल्क", 1, "देर से भुगतान करने पर अतिरिक्त शुल्क लग सकता है।"),
    ("बेदखली", 2, "यह खंड संपत्ति खाली करवाने से संबंधित है।"),
    ("सुरक्षा जमा", 1, "यह खंड दूसरे पक्ष के पास सुरक्षा के रूप में रखे गए पैसे से संबंधित है।"),
    ("अपने विवेक पर", 2, "यह निर्णय पूरी तरह दूसरे पक्ष के हाथ में है, बिना किसी तय मापदंड के।"),
    ("पूर्ण विवेकाधिकार", 2, "यह निर्णय पूरी तरह दूसरे पक्ष के हाथ में है, बिना किसी तय मापदंड के।"),
    ("शीघ्र समाप्ति शुल्क", 2, "समय से पहले अनुबंध समाप्त करने पर आपको पैसे देने होंगे।"),
    # --- expanded set (see README note on glossary coverage) ---
    ("एकतरफा", 2, "यह निर्णय केवल एक पक्ष द्वारा लिया जा सकता है, दूसरे की सहमति के बिना।"),
    ("पूर्वनिर्धारित हर्जाना", 2, "कुछ गलत होने पर एक निश्चित जुर्माना राशि पहले से तय है।"),
    ("बाध्यकारी मध्यस्थता", 2, "आप अदालत जाने का अधिकार खो सकते हैं; फैसला मध्यस्थ का अंतिम माना जाएगा।"),
    ("संयुक्त और पृथक दायित्व", 2, "किसी भी एक हस्ताक्षरकर्ता को पूरे दायित्व के लिए अकेले जिम्मेदार ठहराया जा सकता है।"),
    ("उप-किराए पर नहीं दे सकता", 1, "आप बिना अनुमति के संपत्ति किसी और को उप-किराए पर नहीं दे सकते।"),
    ("अंतरण नहीं करेगा", 1, "आप बिना अनुमति के अपने अधिकार किसी और को हस्तांतरित नहीं कर सकते।"),
    ("कोई वारंटी नहीं", 2, "दूसरा पक्ष उत्पाद या सेवा से जुड़ी कोई गारंटी नहीं देता।"),
    ("वारंटी अस्वीकरण", 2, "दूसरा पक्ष उत्पाद या सेवा से जुड़ी कोई गारंटी नहीं देता।"),
    ("भुगतान चूक", 2, "भुगतान न कर पाने पर क्या होगा, यह यहां बताया गया है।"),
    ("डिफ़ॉल्ट की स्थिति में", 2, "अपने दायित्व पूरे न करने पर क्या परिणाम होंगे, यह यहां बताया गया है।"),
    ("बीमा कराना होगा", 1, "आपको अपने खर्च पर बीमा करवाना पड़ सकता है।"),
    ("प्रतिपूर्ति का दावा नहीं", 2, "आप हुए नुकसान के लिए भुगतान वापस मांगने का अधिकार खो सकते हैं।"),
]

_RISK_PATTERNS_TA = [
    ("திரும்பப் பெற முடியாது", 3, "இங்கு குறிப்பிடப்பட்ட பணம் எந்த சூழ்நிலையிலும் திரும்பத் தரப்படாது."),
    ("அறிவிப்பு இல்லாமல்", 3, "இது மற்ற தரப்பினர் உங்களுக்கு முன்கூட்டியே தெரிவிக்காமல் நடவடிக்கை எடுக்க அனுமதிக்கிறது."),
    ("முன் அறிவிப்பு இல்லாமல்", 3, "இது மற்ற தரப்பினர் உங்களுக்கு முன்கூட்டியே தெரிவிக்காமல் நடவடிக்கை எடுக்க அனுமதிக்கிறது."),
    ("தானாக புதுப்பிக்கப்படும்", 3, "நீங்கள் சுறுசுறுப்பாக ரத்து செய்யாவிட்டால் இந்த ஒப்பந்தம் தானாகவே தொடரும்."),
    ("அபராதம்", 2, "இந்த பிரிவில் ஒரு நிதி அபராதம் இணைக்கப்பட்டுள்ளது."),
    ("இழப்பீடு", 3, "மற்ற தரப்பினரின் நஷ்டங்கள் அல்லது சட்டச் செலவுகளுக்கு நீங்கள் பொறுப்பாகக்கூடும்."),
    ("நடுவர் தீர்ப்பு", 2, "நீதிமன்றத்திற்குச் செல்லும் உங்கள் உரிமையை நீங்கள் இழக்கக்கூடும்."),
    ("தனிப்பட்ட முறையில் பொறுப்பு", 3, "நிறுவனம் மட்டுமல்ல, நீங்களே தனிப்பட்ட முறையில் நிதிப் பொறுப்பு ஏற்கக்கூடும்."),
    ("தாமத கட்டணம்", 1, "தாமதமாக பணம் செலுத்தினால் கூடுதல் கட்டணம் விதிக்கப்படலாம்."),
    ("வெளியேற்றம்", 2, "இந்த பிரிவு சொத்தை காலி செய்ய வைப்பது தொடர்பானது."),
    ("பாதுகாப்பு வைப்பு", 1, "இந்த பிரிவு மற்ற தரப்பினரிடம் பாதுகாப்பாக வைக்கப்பட்டுள்ள பணம் தொடர்பானது."),
    ("முழு விருப்புரிமை", 2, "இந்த முடிவு முழுவதுமாக மற்ற தரப்பினரின் கையில் உள்ளது, குறிப்பிட்ட அளவுகோல் இல்லாமல்."),
    ("தன் விருப்பப்படி", 2, "இந்த முடிவு முழுவதுமாக மற்ற தரப்பினரின் கையில் உள்ளது, குறிப்பிட்ட அளவுகோல் இல்லாமல்."),
    ("முன்கூட்டிய நிறுத்த கட்டணம்", 2, "ஒப்பந்தத்தை முன்கூட்டியே முடிக்க பணம் செலவாகும்."),
    # --- expanded set (see README note on glossary coverage) ---
    ("ஒருதலைப்பட்சமாக", 2, "மற்ற தரப்பினரின் ஒப்புதல் இல்லாமல் ஒரே ஒரு தரப்பினரால் இந்த முடிவை எடுக்க முடியும்."),
    ("முன்நிர்ணயிக்கப்பட்ட நஷ்டஈடு", 2, "ஏதேனும் தவறு நேர்ந்தால் ஏற்கனவே நிர்ணயிக்கப்பட்ட தொகை அபராதமாக விதிக்கப்படும்."),
    ("கட்டாய நடுவர் தீர்ப்பு", 2, "நீதிமன்றத்திற்குச் செல்லும் உரிமையை இழக்கக்கூடும்; நடுவரின் முடிவே இறுதியானது."),
    ("கூட்டு மற்றும் தனித்தனி பொறுப்பு", 2, "கையொப்பமிட்ட எவரொருவரும் முழுப் பொறுப்பையும் தனியாக ஏற்க நேரிடலாம்."),
    ("மறு குத்தகைக்கு விடக்கூடாது", 1, "அனுமதி இல்லாமல் சொத்தை வேறொருவருக்கு மறு குத்தகைக்கு விட முடியாது."),
    ("உரிமை மாற்ற முடியாது", 1, "அனுமதி இல்லாமல் உங்கள் உரிமைகளை வேறொருவருக்கு மாற்ற முடியாது."),
    ("உத்தரவாதம் இல்லை", 2, "மற்ற தரப்பினர் இந்த பொருள் அல்லது சேவை குறித்து எந்த உத்தரவாதமும் அளிக்கவில்லை."),
    ("இயல்புநிலை மீறல்", 2, "கடமைகளை நிறைவேற்றத் தவறினால் என்ன நடக்கும் என்பது இங்கு கூறப்பட்டுள்ளது."),
    ("பணம் செலுத்தத் தவறினால்", 2, "பணம் செலுத்தத் தவறினால் ஏற்படும் விளைவுகள் இங்கு கூறப்பட்டுள்ளன."),
    ("காப்பீடு செய்ய வேண்டும்", 1, "உங்கள் சொந்த செலவில் காப்பீடு எடுக்க வேண்டியிருக்கலாம்."),
    ("இழப்பீடு கோர முடியாது", 2, "ஏற்பட்ட நஷ்டத்திற்கு பணம் திரும்பக் கோரும் உரிமையை இழக்கக்கூடும்."),
]

_RISK_PATTERNS_TE = [
    ("తిరిగి ఇవ్వబడదు", 3, "ఇక్కడ పేర్కొన్న డబ్బు ఏ పరిస్థితిలోనూ తిరిగి ఇవ్వబడదు."),
    ("నోటీసు లేకుండా", 3, "ఇది మీకు ముందుగా చెప్పకుండా చర్య తీసుకునేందుకు మరో పక్షాన్ని అనుమతిస్తుంది."),
    ("ముందస్తు నోటీసు లేకుండా", 3, "ఇది మీకు ముందుగా చెప్పకుండా చర్య తీసుకునేందుకు మరో పక్షాన్ని అనుమతిస్తుంది."),
    ("స్వయంచాలకంగా పునరుద్ధరించబడుతుంది", 3, "మీరు చురుగ్గా రద్దు చేయకపోతే ఈ ఒప్పందం దానంతట అదే కొనసాగవచ్చు."),
    ("జరిమానా", 2, "ఈ నిబంధనకు ఆర్థిక జరిమానా జతచేయబడింది."),
    ("నష్టపరిహారం", 3, "మరో పక్షం నష్టాలు లేదా న్యాయపరమైన ఖర్చులకు మీరు బాధ్యత వహించాల్సి రావచ్చు."),
    ("మధ్యవర్తిత్వం", 2, "మీరు కోర్టుకు వెళ్లే హక్కును కోల్పోవచ్చు."),
    ("వ్యక్తిగతంగా బాధ్యత", 3, "సంస్థ మాత్రమే కాదు, మీరు వ్యక్తిగతంగా ఆర్థిక బాధ్యత వహించాల్సి రావచ్చు."),
    ("ఆలస్య రుసుము", 1, "ఆలస్యంగా చెల్లిస్తే అదనపు రుసుము విధించబడవచ్చు."),
    ("తొలగింపు", 2, "ఈ నిబంధన ఆస్తిని ఖాళీ చేయించడానికి సంబంధించినది."),
    ("భద్రతా డిపాజిట్", 1, "ఈ నిబంధన మరో పక్షం వద్ద భద్రతగా ఉంచిన డబ్బుకు సంబంధించినది."),
    ("పూర్తి విచక్షణ", 2, "ఈ నిర్ణయం పూర్తిగా మరో పక్షం చేతిలో ఉంది, నిర్దిష్ట ప్రమాణం లేకుండా."),
    ("తన విచక్షణతో", 2, "ఈ నిర్ణయం పూర్తిగా మరో పక్షం చేతిలో ఉంది, నిర్దిష్ట ప్రమాణం లేకుండా."),
    ("ముందస్తు రద్దు రుసుము", 2, "ఒప్పందాన్ని ముందుగానే ముగించడానికి డబ్బు ఖర్చవుతుంది."),
    # --- expanded set (see README note on glossary coverage) ---
    ("ఏకపక్షంగా", 2, "మరో పక్షం అంగీకారం లేకుండా ఒకే పక్షం ఈ నిర్ణయం తీసుకోవచ్చు."),
    ("ముందుగా నిర్ణయించిన నష్టపరిహారం", 2, "ఏదైనా తప్పు జరిగితే ముందుగానే నిర్ణయించిన మొత్తం జరిమానాగా వర్తిస్తుంది."),
    ("కట్టుబడి ఉండే మధ్యవర్తిత్వం", 2, "కోర్టుకు వెళ్లే హక్కును కోల్పోవచ్చు; మధ్యవర్తి నిర్ణయమే తుది నిర్ణయం."),
    ("సంయుక్త మరియు వ్యక్తిగత బాధ్యత", 2, "సంతకం చేసిన ఎవరైనా ఒక్కరే మొత్తం బాధ్యతను భరించాల్సి రావచ్చు."),
    ("ఉప అద్దెకు ఇవ్వకూడదు", 1, "అనుమతి లేకుండా ఆస్తిని మరొకరికి ఉప అద్దెకు ఇవ్వలేరు."),
    ("హక్కులు బదిలీ చేయకూడదు", 1, "అనుమతి లేకుండా మీ హక్కులను మరొకరికి బదిలీ చేయలేరు."),
    ("వారంటీ లేదు", 2, "మరో పక్షం ఈ వస్తువు లేదా సేవకు సంబంధించి ఎలాంటి హామీ ఇవ్వడం లేదు."),
    ("డిఫాల్ట్ జరిగినప్పుడు", 2, "బాధ్యతలు నెరవేర్చడంలో విఫలమైతే ఏమి జరుగుతుందో ఇక్కడ తెలియజేయబడింది."),
    ("చెల్లింపు వైఫల్యం", 2, "చెల్లింపు చేయడంలో విఫలమైతే కలిగే పరిణామాలు ఇక్కడ పేర్కొనబడ్డాయి."),
    ("బీమా చేయించాలి", 1, "మీ సొంత ఖర్చుతో బీమా చేయించాల్సి రావచ్చు."),
    ("నష్టపరిహారం కోరలేరు", 2, "జరిగిన నష్టానికి డబ్బు తిరిగి పొందే హక్కును కోల్పోవచ్చు."),
]

_RISK_PATTERNS_KN = [
    ("ಹಿಂತಿರುಗಿಸಲಾಗುವುದಿಲ್ಲ", 3, "ಇಲ್ಲಿ ಸೂಚಿಸಿದ ಹಣವನ್ನು ಯಾವುದೇ ಸಂದರ್ಭದಲ್ಲಿಯೂ ಹಿಂತಿರುಗಿಸಲಾಗುವುದಿಲ್ಲ."),
    ("ಸೂಚನೆ ಇಲ್ಲದೆ", 3, "ಇದು ಇನ್ನೊಂದು ಪಕ್ಷಕ್ಕೆ ನಿಮಗೆ ಮೊದಲೇ ತಿಳಿಸದೆ ಕ್ರಮ ಕೈಗೊಳ್ಳಲು ಅವಕಾಶ ನೀಡುತ್ತದೆ."),
    ("ಮುಂಚಿತ ಸೂಚನೆ ಇಲ್ಲದೆ", 3, "ಇದು ಇನ್ನೊಂದು ಪಕ್ಷಕ್ಕೆ ನಿಮಗೆ ಮೊದಲೇ ತಿಳಿಸದೆ ಕ್ರಮ ಕೈಗೊಳ್ಳಲು ಅವಕಾಶ ನೀಡುತ್ತದೆ."),
    ("ಸ್ವಯಂಚಾಲಿತವಾಗಿ ನವೀಕರಣಗೊಳ್ಳುತ್ತದೆ", 3, "ನೀವು ಸಕ್ರಿಯವಾಗಿ ರದ್ದುಗೊಳಿಸದಿದ್ದರೆ ಈ ಒಪ್ಪಂದ ತಾನಾಗಿಯೇ ಮುಂದುವರಿಯಬಹುದು."),
    ("ದಂಡ", 2, "ಈ ಷರತ್ತಿಗೆ ಆರ್ಥಿಕ ದಂಡ ಸಂಬಂಧಿಸಿದೆ."),
    ("ಪರಿಹಾರ", 3, "ಇನ್ನೊಂದು ಪಕ್ಷದ ನಷ್ಟ ಅಥವಾ ಕಾನೂನು ವೆಚ್ಚಗಳಿಗೆ ನೀವು ಜವಾಬ್ದಾರರಾಗಬಹುದು."),
    ("ಮಧ್ಯಸ್ಥಿಕೆ", 2, "ನೀವು ನ್ಯಾಯಾಲಯಕ್ಕೆ ಹೋಗುವ ಹಕ್ಕನ್ನು ಕಳೆದುಕೊಳ್ಳಬಹುದು."),
    ("ವೈಯಕ್ತಿಕವಾಗಿ ಜವಾಬ್ದಾರ", 3, "ಸಂಸ್ಥೆ ಮಾತ್ರವಲ್ಲ, ನೀವು ವೈಯಕ್ತಿಕವಾಗಿ ಆರ್ಥಿಕ ಹೊಣೆ ಹೊರಬಹುದು."),
    ("ವಿಳಂಬ ಶುಲ್ಕ", 1, "ತಡವಾಗಿ ಪಾವತಿಸಿದರೆ ಹೆಚ್ಚುವರಿ ಶುಲ್ಕ ವಿಧಿಸಬಹುದು."),
    ("ಹೊರಹಾಕುವಿಕೆ", 2, "ಈ ಷರತ್ತು ಆಸ್ತಿಯನ್ನು ಖಾಲಿ ಮಾಡಿಸುವುದಕ್ಕೆ ಸಂಬಂಧಿಸಿದೆ."),
    ("ಭದ್ರತಾ ಠೇವಣಿ", 1, "ಈ ಷರತ್ತು ಇನ್ನೊಂದು ಪಕ್ಷದ ಬಳಿ ಭದ್ರತೆಯಾಗಿ ಇಟ್ಟ ಹಣಕ್ಕೆ ಸಂಬಂಧಿಸಿದೆ."),
    ("ಸ್ವಂತ ವಿವೇಚನೆಯಿಂದ", 2, "ಈ ನಿರ್ಧಾರ ಸಂಪೂರ್ಣವಾಗಿ ಇನ್ನೊಂದು ಪಕ್ಷದ ಕೈಯಲ್ಲಿದೆ, ಯಾವುದೇ ನಿಗದಿತ ಮಾನದಂಡವಿಲ್ಲದೆ."),
    ("ಮುಂಚಿತ ರದ್ದತಿ ಶುಲ್ಕ", 2, "ಒಪ್ಪಂದವನ್ನು ಮುಂಚಿತವಾಗಿ ಕೊನೆಗೊಳಿಸುವುದು ನಿಮಗೆ ಹಣ ಖರ್ಚಾಗುತ್ತದೆ."),
    # --- expanded set (see README note on glossary coverage) ---
    ("ಏಕಪಕ್ಷೀಯವಾಗಿ", 2, "ಇನ್ನೊಂದು ಪಕ್ಷದ ಒಪ್ಪಿಗೆ ಇಲ್ಲದೆ ಒಂದೇ ಪಕ್ಷ ಈ ನಿರ್ಧಾರ ತೆಗೆದುಕೊಳ್ಳಬಹುದು."),
    ("ಮೊದಲೇ ನಿಗದಿಪಡಿಸಿದ ಹಾನಿಪರಿಹಾರ", 2, "ಏನಾದರೂ ತಪ್ಪಾದರೆ ಮೊದಲೇ ನಿಗದಿಪಡಿಸಿದ ಮೊತ್ತ ದಂಡವಾಗಿ ಅನ್ವಯಿಸುತ್ತದೆ."),
    ("ಬಂಧಿಸುವ ಮಧ್ಯಸ್ಥಿಕೆ", 2, "ನ್ಯಾಯಾಲಯಕ್ಕೆ ಹೋಗುವ ಹಕ್ಕನ್ನು ಕಳೆದುಕೊಳ್ಳಬಹುದು; ಮಧ್ಯಸ್ಥಗಾರರ ತೀರ್ಪೇ ಅಂತಿಮ."),
    ("ಜಂಟಿ ಮತ್ತು ವೈಯಕ್ತಿಕ ಹೊಣೆಗಾರಿಕೆ", 2, "ಸಹಿ ಮಾಡಿದ ಯಾರಾದರೂ ಒಬ್ಬರೇ ಇಡೀ ಹೊಣೆಗಾರಿಕೆಯನ್ನು ಹೊರಬೇಕಾಗಬಹುದು."),
    ("ಉಪ ಬಾಡಿಗೆಗೆ ನೀಡಬಾರದು", 1, "ಅನುಮತಿ ಇಲ್ಲದೆ ಆಸ್ತಿಯನ್ನು ಇನ್ನೊಬ್ಬರಿಗೆ ಉಪ ಬಾಡಿಗೆಗೆ ನೀಡಲಾಗುವುದಿಲ್ಲ."),
    ("ಹಕ್ಕುಗಳನ್ನು ವರ್ಗಾಯಿಸಬಾರದು", 1, "ಅನುಮತಿ ಇಲ್ಲದೆ ನಿಮ್ಮ ಹಕ್ಕುಗಳನ್ನು ಇನ್ನೊಬ್ಬರಿಗೆ ವರ್ಗಾಯಿಸಲಾಗುವುದಿಲ್ಲ."),
    ("ಖಾತರಿ ಇಲ್ಲ", 2, "ಇನ್ನೊಂದು ಪಕ್ಷ ಈ ವಸ್ತು ಅಥವಾ ಸೇವೆಗೆ ಸಂಬಂಧಿಸಿ ಯಾವುದೇ ಖಾತರಿ ನೀಡುತ್ತಿಲ್ಲ."),
    ("ಡಿಫಾಲ್ಟ್ ಸಂಭವಿಸಿದರೆ", 2, "ಹೊಣೆಗಾರಿಕೆ ಪೂರೈಸಲು ವಿಫಲವಾದರೆ ಏನಾಗುತ್ತದೆ ಎಂಬುದನ್ನು ಇಲ್ಲಿ ತಿಳಿಸಲಾಗಿದೆ."),
    ("ಪಾವತಿ ವಿಫಲತೆ", 2, "ಪಾವತಿ ಮಾಡಲು ವಿಫಲವಾದರೆ ಆಗುವ ಪರಿಣಾಮಗಳನ್ನು ಇಲ್ಲಿ ಸೂಚಿಸಲಾಗಿದೆ."),
    ("ವಿಮೆ ಮಾಡಿಸಬೇಕು", 1, "ನಿಮ್ಮ ಸ್ವಂತ ಖರ್ಚಿನಲ್ಲಿ ವಿಮೆ ಮಾಡಿಸಬೇಕಾಗಬಹುದು."),
    ("ಪರಿಹಾರ ಕೋರಲಾಗುವುದಿಲ್ಲ", 2, "ಆದ ನಷ್ಟಕ್ಕೆ ಹಣ ಮರಳಿ ಪಡೆಯುವ ಹಕ್ಕನ್ನು ಕಳೆದುಕೊಳ್ಳಬಹುದು."),
]

_COMPILED_RISK_PATTERNS = {
    "en": [(re.compile(pat, re.IGNORECASE), weight, reason) for pat, weight, reason in _RISK_PATTERNS_EN],
    "hi": [(re.compile(re.escape(pat)), weight, reason) for pat, weight, reason in _RISK_PATTERNS_HI],
    "ta": [(re.compile(re.escape(pat)), weight, reason) for pat, weight, reason in _RISK_PATTERNS_TA],
    "te": [(re.compile(re.escape(pat)), weight, reason) for pat, weight, reason in _RISK_PATTERNS_TE],
    "kn": [(re.compile(re.escape(pat)), weight, reason) for pat, weight, reason in _RISK_PATTERNS_KN],
}


# A per-flag weight of 3 means the matched phrase is a well-known,
# largely unambiguous marker of that risk (e.g. "non-refundable",
# "without notice"); 1 means it's a softer, more general signal that's
# still worth a look but more likely to be routine boilerplate (e.g. a
# plain mention of a security deposit). Reusing these same thresholds
# per-flag (rather than inventing a separate scale) keeps a single
# flag's badge and the document's overall badge consistent with each
# other.
def _severity_for_weight(weight):
    if weight >= 3:
        return "High"
    if weight == 2:
        return "Medium"
    return "Low"


def detect_risk(text, lang="en"):
    """
    Scan the document for clauses that are commonly worth flagging for
    a non-lawyer's attention.

    Returns a dict:
        {
            "level": "High" | "Medium" | "Low",
            "score": int,
            "flags": [
                {
                    "clause": str,
                    "reason": str,
                    "weight": int,
                    "severity": "High" | "Medium" | "Low",
                    "matched_text": str,
                },
                ...
            ]
        }

    `flags` is sorted most-severe-first: with a document that trips
    several patterns, someone skimming top to bottom should hit the
    things most worth their attention before the minor ones, rather
    than having to read every flag to figure out which matter.

    Each flag's `matched_text` is the literal phrase from the document
    that triggered it -- since this is regex pattern matching rather
    than a probabilistic model, there's no meaningful numeric
    "confidence score" to compute, but showing the exact trigger text
    lets someone see precisely why a clause was flagged and judge for
    themselves whether it applies the way the flag assumes, instead of
    having to take the flag on faith.
    """
    patterns = _COMPILED_RISK_PATTERNS.get(lang, _COMPILED_RISK_PATTERNS["en"])
    sentences = _split_sentences(text, lang)
    flags = []
    total_score = 0

    for sentence in sentences:
        for pattern, weight, reason in patterns:
            match = pattern.search(sentence)
            if match:
                flags.append({
                    "clause": sentence.strip(),
                    "reason": reason,
                    "weight": weight,
                    "severity": _severity_for_weight(weight),
                    "matched_text": match.group(0),
                })
                total_score += weight
                break  # one flag per sentence is enough to surface it

    # Stable sort: ties (equal weight) keep their original document
    # order rather than being shuffled.
    flags.sort(key=lambda flag: flag["weight"], reverse=True)

    if total_score >= 10:
        level = "High"
    elif total_score >= 4:
        level = "Medium"
    else:
        level = "Low"

    return {
        "level": level,
        "score": total_score,
        "flags": flags,
    }
