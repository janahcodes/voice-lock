"""Central settings for Voice Lock.

Everything that is a tunable number or a path lives here, so the rest of the
code never hard-codes one. Thresholds can be overridden without editing code:
`python -m eval.evaluate --apply` writes the measured values to
data/settings.json, and load_settings() picks them up.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"
# VOICELOCK_DATA / VOICELOCK_RESULTS let tests and benchmarks use a scratch
# folder so they never touch the real enrollment.
DATA_DIR = Path(os.environ.get("VOICELOCK_DATA") or ROOT / "data")
PROFILES_DIR = DATA_DIR / "profiles"   # one voiceprint per enrolled user
ENROLL_DIR = DATA_DIR / "enroll"       # the raw enrollment recordings
TRIALS_DIR = DATA_DIR / "trials"       # test recordings for the evaluation
RESULTS_DIR = Path(os.environ.get("VOICELOCK_RESULTS") or ROOT / "results")  # tables, plots
ATTEMPTS_LOG = DATA_DIR / "attempts.csv"
SETTINGS_FILE = DATA_DIR / "settings.json"

SAMPLE_RATE = 16000                    # both models expect 16 kHz mono
NUM_THREADS = max(1, min(4, os.cpu_count() or 2))

# ---------------------------------------------------------------- passphrase
DEFAULT_PASSPHRASE = "open sesame, my voice is my password"
N_ENROLL = 5                           # recordings needed to enroll
RECORD_SECONDS = 4.0                   # clip length for command-line recording

# Phrases used as "wrong passphrase" trials in the evaluation.
WRONG_PHRASES = [
    "close sesame, my voice is my password",
    "open the door, it is me",
    "hello computer, let me in",
    "unlock the screen right now",
    "the weather is nice today",
]

# Words for challenge mode. The lock shows two of them at random and they must
# be spoken after the passphrase, so an old recording of the owner fails.
# All are common, unambiguous words that Whisper transcribes reliably.
CHALLENGE_WORDS = [
    "blue", "green", "yellow", "purple", "orange", "silver",
    "river", "mountain", "garden", "window", "coffee", "table",
    "paper", "music", "summer", "winter", "tiger", "rabbit",
    "dragon", "planet", "rocket", "island", "forest", "candle",
]
N_CHALLENGE_WORDS = 2

# -------------------------------------------------------------------- models
_GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

# Factor 1: speaker-embedding models (all trained on VoxCeleb, 16 kHz).
SPEAKER_MODELS = {
    "resnet34": {
        "file": "wespeaker_en_voxceleb_resnet34.onnx",
        "url": f"{_GH}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx",
        "bytes": 26534404,
        "label": "WeSpeaker ResNet34 (256-d)",
    },
    "campplus": {
        "file": "wespeaker_en_voxceleb_CAM++.onnx",
        "url": f"{_GH}/speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx",
        "bytes": 29281675,
        "label": "WeSpeaker CAM++ (512-d)",
    },
    "titanet": {
        "file": "nemo_en_titanet_small.onnx",
        "url": f"{_GH}/speaker-recongition-models/nemo_en_titanet_small.onnx",
        "bytes": 40257283,
        "label": "NVIDIA TitaNet-small (192-d)",
    },
}
SPEAKER_MODEL = "resnet34"

# Factor 2: Whisper speech recognition (ONNX export of OpenAI's weights).
WHISPER_MODELS = {
    "base.en": {
        "dir": "sherpa-onnx-whisper-base.en",
        "url": f"{_GH}/asr-models/sherpa-onnx-whisper-base.en.tar.bz2",
        "bytes": 208576005,
        "label": "Whisper base.en",
    },
    "small.en": {   # larger and slower, but better with accents and rare words
        "dir": "sherpa-onnx-whisper-small.en",
        "url": f"{_GH}/asr-models/sherpa-onnx-whisper-small.en.tar.bz2",
        "bytes": 635693775,
        "label": "Whisper small.en",
    },
    "tiny.en": {
        "dir": "sherpa-onnx-whisper-tiny.en",
        "url": f"{_GH}/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2",
        "bytes": 118071777,
        "label": "Whisper tiny.en",
    },
}
WHISPER_MODEL = "base.en"

# ---------------------------------------------------------------- thresholds
# Factor 1 passes when cosine(voiceprint, attempt) >= SPEAKER_THRESHOLD.
# Factor 2 passes when the phrase-match score >= PHRASE_THRESHOLD.
# These are starting points; calibrate on your own recordings with
# `python -m eval.evaluate --apply`.
SPEAKER_THRESHOLD = 0.60
PHRASE_THRESHOLD = 0.75

_DEFAULTS = {
    "speaker_model": SPEAKER_MODEL,
    "whisper_model": WHISPER_MODEL,
    "speaker_threshold": SPEAKER_THRESHOLD,
    "phrase_threshold": PHRASE_THRESHOLD,
}


def load_settings() -> dict:
    """Defaults from this file, overridden by data/settings.json if present."""
    settings = dict(_DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            settings.update({k: v for k, v in saved.items() if k in _DEFAULTS})
        except (json.JSONDecodeError, OSError):
            pass  # a broken settings file must never stop the lock from running
    return settings


def save_settings(**changes) -> dict:
    """Update data/settings.json with the given keys and return the result."""
    settings = load_settings()
    settings.update({k: v for k, v in changes.items() if k in _DEFAULTS})
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return settings


def ensure_dirs() -> None:
    for d in (MODELS_DIR, PROFILES_DIR, ENROLL_DIR, TRIALS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def safe_console() -> None:
    """Never let an unusual character in a transcript crash a command-line tool.

    Some Windows consoles cannot print every Unicode character; replace the
    ones they cannot show instead of raising an error.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
