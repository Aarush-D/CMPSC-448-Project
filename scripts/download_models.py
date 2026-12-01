"""Download the local voice models (one time).

- Kokoro voice (~340 MB) from github.com/thewh1teagle/kokoro-onnx releases -> models/
- Whisper large-v3-turbo (~1.6 GB) from Hugging Face (mlx-community) -> Hugging Face cache

Usage: .venv/bin/python scripts/download_models.py
"""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = ["kokoro-v1.0.onnx", "voices-v1.0.bin"]


def download(name: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"ok   {name} already downloaded")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"get  {name} ...", flush=True)
    urllib.request.urlretrieve(BASE + name, tmp)
    tmp.rename(dest)
    print(f"ok   {name} ({dest.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    for f in FILES:
        download(f, models / f)
    print("get  Whisper speech-to-text model (first time only) ...", flush=True)
    from voice.stt import SpeechToText
    SpeechToText().warm_up()
    print("ok   Whisper ready")


if __name__ == "__main__":
    main()
