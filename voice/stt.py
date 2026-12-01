"""Speech-to-text: Whisper running locally on Apple Silicon (mlx-whisper)."""

from __future__ import annotations

import os
import re
import threading

import numpy as np

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")

# Nudges Whisper toward menu words it would otherwise mishear ("crunch rap", "baha blast").
MENU_HINT = (
    "Taco Bell drive-thru order: Crunchwrap Supreme, Baja Blast, Chalupa Supreme, Cheesy Gordita Crunch, "
    "Doritos Locos Taco, Quesarito, Mexican Pizza, Nachos BellGrande, Nacho Fries, Cinnabon Delights, "
    "Cantina Chicken, Power Menu Bowl, Beefy 5-Layer, fresco style, no tomatoes, extra cheese, Diablo sauce. "
    "Um, uh, hmm, let me see..."  # keeps hesitations in the transcript, so the AI can tell who's unsure
)

# Whisper sometimes "hears" these in silence or noise; drop them.
_HALLUCINATIONS = {"", "you", "thank you", "thanks for watching", "thank you for watching", "bye", "okay",
                   "so", "uh", "um", "hmm"}


class SpeechToText:
    def __init__(self, model: str = WHISPER_MODEL):
        import mlx_whisper  # imported here so the rest of the app loads without it
        self._mlx_whisper = mlx_whisper
        self.model = model
        self._lock = threading.Lock()  # one transcription at a time on the GPU

    def warm_up(self) -> None:
        """Load the model now (first load downloads it) so the first customer isn't kept waiting."""
        self.transcribe(np.zeros(16000, dtype=np.float32))

    def transcribe(self, audio_16k: np.ndarray) -> str:
        """audio_16k: mono float32 samples at 16 kHz. Returns the text, or '' if nothing real was said."""
        if audio_16k.size < 16000 * 0.25:  # under a quarter second: not a real utterance
            return ""
        with self._lock:
            result = self._mlx_whisper.transcribe(
                audio_16k,
                path_or_hf_repo=self.model,
                language="en",
                initial_prompt=MENU_HINT,
                temperature=0.0,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
        segments = [s for s in result.get("segments", []) if s.get("no_speech_prob", 0) < 0.6]
        text = " ".join(s["text"].strip() for s in segments).strip()
        if re.sub(r"[^a-z ]", "", text.lower()).strip() in _HALLUCINATIONS:
            return ""
        return text
