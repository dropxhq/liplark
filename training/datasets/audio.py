"""Minimal local PCM reader for existing Chinese-LiPS ZIP archives."""
import io
from pathlib import Path
import wave
import zipfile


def read_pcm16_prefix(archive: str | Path, *, max_frames: int = 32000) -> bytes:
    """Return a bounded prefix from the first 16 kHz mono PCM16 WAV."""
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    with zipfile.ZipFile(archive) as z:
        name = next((n for n in z.namelist() if n.endswith(".wav") and not n.startswith("__MACOSX/")), None)
        if name is None:
            raise ValueError("No WAV in archive")
        with wave.open(io.BytesIO(z.read(name))) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Expected 16 kHz mono PCM16")
            return w.readframes(min(w.getnframes(), max_frames))
