import os
import tempfile
from typing import Literal, Optional, Tuple

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from openai import OpenAI

TranscriptionEngine = Literal["openai", "local"]

def _ensure_wav_16k_pcm(input_bytes: bytes, input_ext: str) -> Tuple[str, int]:
    """
    Ensures the audio is 16kHz mono PCM WAV for local Whisper.
    Returns a temp wav path and duration (seconds).
    """
    # Read with soundfile, resample if needed
    with tempfile.NamedTemporaryFile(suffix=f".{input_ext}", delete=False) as tmp_in:
        tmp_in.write(input_bytes)
        tmp_in.flush()
        in_path = tmp_in.name

    data, sr = sf.read(in_path, always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    target_sr = 16000
    if sr != target_sr:
        # Simple resample (linear) using numpy
        import numpy as np
        duration = len(data) / sr
        new_len = int(duration * target_sr)
        # prevent empty
        new_len = max(1, new_len)
        old_idx = np.linspace(0, len(data) - 1, num=len(data))
        new_idx = np.linspace(0, len(data) - 1, num=new_len)
        data = np.interp(new_idx, old_idx, data).astype(np.float32)
        sr = target_sr
    duration = len(data) / sr

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        sf.write(tmp_wav.name, data, sr, subtype="PCM_16")
        wav_path = tmp_wav.name

    try:
        os.remove(in_path)
    except Exception:
        pass

    return wav_path, int(duration)


def transcribe_audio(
    file_bytes: bytes,
    filename: str,
    engine: TranscriptionEngine = "openai",
    openai_api_key: Optional[str] = None,
    language: Optional[str] = None,
    local_model_size: str = "base",
) -> dict:
    """
    Returns dict:
    {
      "text": "...",
      "language": "en",
      "duration_sec": 123,
      "engine": "openai" | "local"
    }
    """
    ext = filename.split(".")[-1].lower()

    if engine == "openai":
        if not openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI transcription.")
        client = OpenAI(api_key=openai_api_key)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            path = tmp.name

        with open(path, "rb") as f:
            resp = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language=language  # None lets model auto-detect
            )

        try:
            os.remove(path)
        except Exception:
            pass

        # whisper-1 returns text only (no duration), so estimate via soundfile
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp2:
            tmp2.write(file_bytes)
            tmp2.flush()
            data, sr = sf.read(tmp2.name, always_2d=False)
            duration = len(data) / (sr if sr else 16000)
        try:
            os.remove(tmp2.name)
        except Exception:
            pass

        return {
            "text": resp.text.strip() if hasattr(resp, "text") else str(resp).strip(),
            "language": language or "auto",
            "duration_sec": int(duration),
            "engine": "openai",
        }

    # Local using faster-whisper
    wav_path, duration = _ensure_wav_16k_pcm(file_bytes, ext)
    model = WhisperModel(local_model_size, device="auto", compute_type="auto")
    segments, info = model.transcribe(
        wav_path,
        beam_size=5,
        vad_filter=True,
        language=language,  # None to autodetect
    )
    collected = []
    for seg in segments:
        collected.append(seg.text.strip())
    text = " ".join([t for t in collected if t])

    # Clean up
    try:
        os.remove(wav_path)
    except Exception:
        pass

    return {
        "text": text.strip(),
        "language": info.language if hasattr(info, "language") else (language or "auto"),
        "duration_sec": duration,
        "engine": "local",
    }

