from gtts import gTTS
from pathlib import Path
import tempfile


LANGUAGE_CODES = {"English": "en", "Telugu": "te", "Hindi": "hi"}


def synthesize_speech(text: str, language: str = "English") -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp3", dir="audio", delete=False) as file:
        path = Path(file.name)
    try:
        gTTS(text=text, lang=LANGUAGE_CODES.get(language, "en")).save(str(path))
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)