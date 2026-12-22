"""Audio input and clean-up.

Every recording goes through prepare() before either model sees it:
    read -> mono -> 16 kHz -> trim silence -> quality check -> normalise level
so enrollment clips, live attempts and evaluation trials are treated the same.
"""
from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from math import gcd
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .config import SAMPLE_RATE

AudioSource = Union[str, Path, bytes, io.IOBase]

MIN_SPEECH_SECONDS = 0.5     # shorter than this cannot be a passphrase
MAX_SECONDS = 15.0           # hard cap; Whisper handles up to 30 s
SILENCE_DBFS = -45.0         # loudest frame below this = nobody spoke
TRIM_RANGE_DB = 30.0         # frames this far below the peak count as silence
TRIM_PAD_SECONDS = 0.20      # keep this much audio around the speech


# ------------------------------------------------------------------ reading
def _read_with_ffmpeg(data: bytes, suffix: str) -> Tuple[np.ndarray, int]:
    """Decode formats libsndfile cannot read (m4a, aac, webm) via ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise ValueError(
            "This audio format needs ffmpeg, which was not found. "
            "Convert the file to WAV first, or install ffmpeg."
        )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"in{suffix or '.bin'}"
        dst = Path(tmp) / "out.wav"
        src.write_bytes(data)
        done = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
             "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)],
            capture_output=True,
        )
        if done.returncode != 0 or not dst.exists():
            raise ValueError("Could not decode this audio file.")
        x, sr = sf.read(str(dst), dtype="float32", always_2d=True)
    return x, sr


def read_audio(src: AudioSource) -> Tuple[np.ndarray, int]:
    """Read any audio source into (mono float32 samples in [-1, 1], sample rate)."""
    suffix = ""
    if isinstance(src, (str, Path)):
        suffix = Path(src).suffix.lower()
        data = Path(src).read_bytes()
    elif isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    else:  # file-like, e.g. what Streamlit's recorder returns
        suffix = Path(getattr(src, "name", "") or "").suffix.lower()
        if hasattr(src, "seek"):
            src.seek(0)
        data = src.read()
    if not data:
        raise ValueError("The recording is empty.")
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        x, sr = _read_with_ffmpeg(data, suffix)
    return x.mean(axis=1).astype(np.float32), int(sr)


def resample(x: np.ndarray, sr: int, target: int = SAMPLE_RATE) -> np.ndarray:
    """Polyphase resampling (includes the anti-aliasing filter)."""
    if sr == target or len(x) == 0:
        return x.astype(np.float32)
    g = gcd(int(sr), int(target))
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def load_16k(src: AudioSource) -> np.ndarray:
    x, sr = read_audio(src)
    return resample(x, sr)


def save_wav(path: Union[str, Path], x: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


# ----------------------------------------------------------------- clean-up
def frame_db(x: np.ndarray, sr: int = SAMPLE_RATE,
             frame: float = 0.025, hop: float = 0.010) -> np.ndarray:
    """Short-time energy in dBFS, one value per 10 ms hop."""
    n, h = int(frame * sr), int(hop * sr)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    count = 1 + (len(x) - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(count)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-12)


def trim_silence(x: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Cut leading and trailing silence, keeping a short margin around speech."""
    if len(x) == 0:
        return x
    db = frame_db(x, sr)
    active = np.where(db > db.max() - TRIM_RANGE_DB)[0]
    if len(active) == 0:
        return x
    hop, pad = int(0.010 * sr), int(TRIM_PAD_SECONDS * sr)
    start = max(0, active[0] * hop - pad)
    end = min(len(x), active[-1] * hop + int(0.025 * sr) + pad)
    return x[start:end]


def check_quality(x: np.ndarray, sr: int = SAMPLE_RATE) -> Optional[str]:
    """Return a human-readable problem with the clip, or None if it is usable."""
    if len(x) == 0:
        return "The recording is empty."
    if frame_db(x, sr).max() < SILENCE_DBFS:
        return "No speech detected. Check the microphone and speak up."
    if len(x) / sr < MIN_SPEECH_SECONDS:
        return "Too short. Say the whole passphrase."
    return None


def normalize_level(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    """Scale so the loudest sample sits at `peak` (removes mic-gain differences)."""
    top = float(np.max(np.abs(x))) if len(x) else 0.0
    return x if top < 1e-6 else (x * (peak / top)).astype(np.float32)


def prepare(src: Union[AudioSource, np.ndarray],
            sr: Optional[int] = None) -> Tuple[np.ndarray, Optional[str]]:
    """Full pipeline. Returns (16 kHz clip ready for the models, issue or None)."""
    if isinstance(src, np.ndarray):
        x = resample(src.astype(np.float32), sr or SAMPLE_RATE)
    else:
        x = load_16k(src)
    x = x - float(np.mean(x)) if len(x) else x        # remove DC offset
    x = x[: int(MAX_SECONDS * SAMPLE_RATE)]
    issue = check_quality(x)                           # judged before trimming
    if issue is None:
        x = trim_silence(x)
        issue = check_quality(x)
    return normalize_level(x), issue


# ---------------------------------------------------------------- recording
def record(seconds: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Record from the default microphone (used by the command-line tools)."""
    try:
        import sounddevice as sd
    except Exception as exc:  # PortAudio missing, no audio device, ...
        raise RuntimeError(f"Microphone recording is unavailable: {exc}") from exc
    clip = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return clip[:, 0]


# ------------------------------------------------------------ visualisation
def log_mel_spectrogram(x: np.ndarray, sr: int = SAMPLE_RATE, n_mels: int = 64,
                        n_fft: int = 400, hop: int = 160) -> np.ndarray:
    """Log-mel spectrogram (n_mels x frames) in dB, for display.

    Both models start from this same kind of picture of the sound: 25 ms
    windows, 10 ms hop, energies pooled into mel-spaced frequency bands.
    """
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    count = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(count)[:, None]
    power = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2

    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    edges = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bank = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        bank[i] = np.maximum(0.0, np.minimum(up, down))
    mel = power @ bank.T
    return (10.0 * np.log10(mel + 1e-10)).T
