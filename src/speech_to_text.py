from pathlib import Path
import speech_recognition as sr


def transcribe_audio(audio_bytes: bytes, suffix: str = ".wav") -> str:
    path = Path("audio") / f"question{suffix}"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(audio_bytes)
    try:
        with sr.AudioFile(str(path)) as source:
            audio = sr.Recognizer().record(source)
        return sr.Recognizer().recognize_google(audio)
    finally:
        path.unlink(missing_ok=True)