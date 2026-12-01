"""Check the voice pipeline without a microphone.

A different Kokoro voice plays the 'customer'; its audio goes through Whisper,
the transcript goes to the agent, and the reply is spoken back. Prints timings
and saves the AI's audio to voice_selftest_reply.wav.

Usage: .venv/bin/python scripts/voice_selftest.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from order_agent.agent import Ack, make_agent  # noqa: E402
from voice.stt import SpeechToText  # noqa: E402
from voice.tts import SentenceChunker, TextToSpeech  # noqa: E402

LINES = [
    "Hey, can I get a crunchwrap supreme with no tomatoes and a large Baja Blast?",
    "And a cheesy gordita crunch, fresco style.",
    "That's it.",
]


def to_16k(audio, sr):
    n = int(len(audio) * 16000 / sr)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


stt, tts = SpeechToText(), TextToSpeech()
customer = TextToSpeech(voice="am_michael", speed=1.0)
stt.warm_up(); tts.synthesize("warm up")
agent = make_agent()
list(agent.greet())
reply_audio = []

for line in LINES:
    audio, sr = customer.synthesize(line)
    t0 = time.perf_counter()
    heard = stt.transcribe(to_16k(audio, sr))
    t_stt = time.perf_counter() - t0
    first_audio = None
    chunker, said = SentenceChunker(), []
    for chunk in agent.respond(heard):
        if isinstance(chunk, Ack):  # quick "Got it." while the order updates (pre-made audio)
            a, rsr = tts.cached(str(chunk))
            first_audio = first_audio or time.perf_counter() - t0
            reply_audio.append(a); said.append(f"[{chunk}]")
            chunker.started = True
            continue
        for s in chunker.feed(chunk):
            a, rsr = tts.synthesize(s)
            first_audio = first_audio or time.perf_counter() - t0
            reply_audio.append(a); said.append(s)
    for s in chunker.flush():
        a, rsr = tts.synthesize(s)
        first_audio = first_audio or time.perf_counter() - t0
        reply_audio.append(a); said.append(s)
    print(f"customer said : {line}\nwhisper heard : {heard}\nAI said       : {' '.join(said)}")
    print(f"timing        : speech-to-text {t_stt*1000:.0f} ms, customer stops -> AI audio ready "
          f"{(first_audio or 0)*1000:.0f} ms\n")

out = ROOT / "voice_selftest_reply.wav"
sf.write(out, np.concatenate(reply_audio), 24000)
print("order:", agent.order.summary())
print("AI audio saved to", out.name)
