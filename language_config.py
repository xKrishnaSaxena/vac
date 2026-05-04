"""Language configuration for multi-language support."""


LANGUAGES = {
    "ta-IN": {
        "stt_language": "ta-IN",
        "tts_language": "ta-IN",
        "speaker": "shubh",
        "greeting": "Speak in Chennai Tamil (Tanglish). Start in Tamil.",
        "detected": True,
    },
    "hi-IN": {
        "stt_language": "hi-IN",
        "tts_language": "hi-IN",
        "speaker": "arvind",
        "greeting": "Speak in Hindi. Start in Hindi.",
        "detected": True,
    },
    "en-IN": {
        "stt_language": "en-IN",
        "tts_language": "en-IN",
        "speaker": "maya",
        "greeting": "Speak in Indian English. Start in English.",
        "detected": True,
    },
}

DEFAULT = "ta-IN"


def get_language_config(preferred: str) -> dict:
    if preferred in LANGUAGES:
        return LANGUAGES[preferred]
    return {**LANGUAGES[DEFAULT], "detected": False}
