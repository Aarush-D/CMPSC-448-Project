"""Text-to-speech: Kokoro, a small natural-sounding voice model that runs locally."""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
KOKORO_MODEL = MODELS_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES = MODELS_DIR / "voices-v1.0.bin"
VOICE = os.environ.get("TTS_VOICE", "af_heart")  # warm US English voice; try af_bella, am_michael, ...
SPEED = float(os.environ.get("TTS_SPEED", "1.08"))  # a touch faster than default sounds more natural


class TextToSpeech:
    def __init__(self, voice: str = VOICE, speed: float = SPEED):
        if not KOKORO_MODEL.exists() or not KOKORO_VOICES.exists():
            raise FileNotFoundError("Voice model missing. Run: .venv/bin/python scripts/download_models.py")
        from kokoro_onnx import Kokoro
        self._kokoro = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
        self.voice = voice
        self.speed = speed
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[np.ndarray, int]] = {}

    def cached(self, text: str) -> tuple[np.ndarray, int]:
        """Same as synthesize, but remembered: for short phrases said often ("Got it.")."""
        if text not in self._cache:
            self._cache[text] = self.synthesize(text)
        return self._cache[text]

    def voices(self) -> list[str]:
        return list(self._kokoro.get_voices())

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Return (float32 mono samples, sample_rate) for one sentence."""
        text = clean_for_speech(text)
        if not text:
            return np.zeros(0, dtype=np.float32), 24000
        with self._lock:
            samples, sr = self._kokoro.create(text, voice=self.voice, speed=self.speed, lang="en-us")
        return samples.astype(np.float32), sr


def clean_for_speech(text: str) -> str:
    """Strip things that sound weird read aloud (markdown, emojis, stray symbols)."""
    text = re.sub(r"[*_#`>\[\]]", "", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)  # emojis
    text = text.replace("&", " and ")
    return re.sub(r"\s+", " ", text).strip()


class SentenceChunker:
    """Collect streamed text and hand back speakable pieces, so speech can start on the
    first piece while the model is still writing the rest.

    The first piece is cut at the first comma or sentence end ("Sure thing," / "Got it.")
    because a short piece is voiced in ~0.2 s, while a long sentence takes ~0.8 s. After that,
    pieces are whole sentences, which sound smoother. The next piece is voiced while the
    first one plays."""

    _END = re.compile(r"(.+?[.!?])(\s+|$)", re.S)
    _FIRST = re.compile(r"(.+?[.!?,;:])(\s+|$)", re.S)

    def __init__(self, first_min_chars: int = 6):
        self.buf = ""
        self.first_min_chars = first_min_chars
        self.started = False

    def feed(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while True:
            if not self.started:
                cut = self._first_cut()
                if cut is None:
                    break
                out.append(self.buf[:cut].strip())
                self.buf = self.buf[cut:]
                self.started = True
                continue
            m = self._END.match(self.buf)
            # need trailing whitespace to be sure the sentence is over ("$4." vs "$4.50")
            if not m or not m.group(2):
                break
            out.append(m.group(1).strip())
            self.buf = self.buf[m.end():]
        return out

    def _first_cut(self) -> int | None:
        """Where the first piece ends: the first comma/sentence end with at least a few words before it."""
        for m in self._FIRST.finditer(self.buf):
            if not m.group(2):
                return None  # no space after it yet: could be "$4.50" or "1,000"
            if len(self.buf[:m.end(1)].strip()) >= self.first_min_chars or m.group(1)[-1] in ".!?":
                return m.end()
        return None

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []
