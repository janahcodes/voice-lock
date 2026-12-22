"""Factor 1: WHO is speaking (speaker verification).

A pretrained network turns a clip into a fixed-length "speaker embedding": a
vector that depends on the voice and (mostly) not on the words. Enrollment
averages the embeddings of a few recordings into one voiceprint. An attempt
is scored by the cosine similarity between its embedding and that voiceprint;
the lock compares the score against a threshold.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from . import audio, models
from .config import (ENROLL_DIR, NUM_THREADS, PROFILES_DIR, SAMPLE_RATE,
                     SPEAKER_MODELS, load_settings)


def slug(name: str) -> str:
    """Folder-safe version of a user name ("Sam Rivera" -> "sam_rivera")."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not cleaned:
        raise ValueError("Please enter a name using letters or digits.")
    return cleaned


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


class SpeakerEncoder:
    """Turns a 16 kHz clip into a unit-length speaker embedding."""

    def __init__(self, model: Optional[str] = None, num_threads: int = NUM_THREADS):
        import sherpa_onnx

        self.model = model or load_settings()["speaker_model"]
        path = models.require_speaker(self.model)
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path), num_threads=num_threads, provider="cpu")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.dim = self._extractor.dim
        self.label = SPEAKER_MODELS[self.model]["label"]

    def embed(self, x: np.ndarray) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(x, dtype=np.float32))
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("Clip is too short to compute a voiceprint.")
        return _unit(np.asarray(self._extractor.compute(stream), dtype=np.float32))


# ------------------------------------------------------------------ profiles
@dataclass
class Profile:
    user: str                 # slug, used for file names
    display_name: str
    passphrase: str
    model: str                # speaker model the vectors below came from
    centroid: np.ndarray      # the voiceprint: unit-norm mean of the embeddings
    embeddings: np.ndarray    # (n_takes, dim) individual enrollment embeddings
    created: str

    def score(self, embedding: np.ndarray) -> float:
        """Cosine similarity between an attempt and the voiceprint (-1 .. 1)."""
        return float(np.dot(self.centroid, embedding))


def _meta_path(user: str) -> Path:
    return PROFILES_DIR / f"{user}.json"


def _vectors_path(user: str, model: str) -> Path:
    return PROFILES_DIR / f"{user}__{model}.npy"


def enrollment_clips(user: str) -> List[Path]:
    return sorted((ENROLL_DIR / user).glob("*.wav"))


def list_users() -> List[str]:
    if not PROFILES_DIR.exists():
        return []
    return sorted(p.stem for p in PROFILES_DIR.glob("*.json"))


def display_name(user: str) -> str:
    """The name as typed at enrollment ("Sam"), given the stored slug."""
    try:
        meta = json.loads(_meta_path(user).read_text(encoding="utf-8"))
        return meta.get("display_name") or user
    except (OSError, json.JSONDecodeError):
        return user


def consistency(embeddings: np.ndarray) -> np.ndarray:
    """Leave-one-out check: each take scored against the mean of the others.

    A low value flags a bad take (noise, wrong words, someone else talking).
    """
    n = len(embeddings)
    if n < 2:
        return np.ones(n, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        others = _unit(np.delete(embeddings, i, axis=0).mean(axis=0))
        out[i] = float(np.dot(others, embeddings[i]))
    return out


def enroll(display_name: str, passphrase: str, clips: Sequence[np.ndarray],
           encoder: SpeakerEncoder) -> Profile:
    """Create (or replace) a user's voiceprint from prepared 16 kHz clips."""
    if len(clips) < 2:
        raise ValueError("Enrollment needs at least 2 recordings.")
    user = slug(display_name)
    folder = ENROLL_DIR / user
    if folder.exists():
        shutil.rmtree(folder)
    for old in PROFILES_DIR.glob(f"{user}__*.npy"):
        old.unlink()
    for i, clip in enumerate(clips, start=1):
        audio.save_wav(folder / f"take_{i:02d}.wav", clip)
    meta = {
        "user": user,
        "display_name": display_name.strip(),
        "passphrase": passphrase.strip(),
        "n_takes": len(clips),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    _meta_path(user).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return load_profile(user, encoder)


def load_profile(user: str, encoder: SpeakerEncoder) -> Profile:
    """Load a voiceprint for the encoder's model.

    The saved recordings are the source of truth; embeddings are cached per
    model and recomputed when missing, so switching models needs no re-enrolling.
    """
    user = slug(user)
    if not _meta_path(user).exists():
        raise FileNotFoundError(f"No enrolled user named '{user}'.")
    meta = json.loads(_meta_path(user).read_text(encoding="utf-8"))
    cache = _vectors_path(user, encoder.model)
    clips = enrollment_clips(user)
    embeddings = None
    if cache.exists():
        cached = np.load(cache)
        if cached.ndim == 2 and cached.shape == (len(clips), encoder.dim):
            embeddings = cached
    if embeddings is None:
        if not clips:
            raise FileNotFoundError(f"No enrollment recordings found for '{user}'.")
        embeddings = np.stack([encoder.embed(audio.load_16k(p)) for p in clips])
        np.save(cache, embeddings)
    return Profile(
        user=user,
        display_name=meta.get("display_name", user),
        passphrase=meta["passphrase"],
        model=encoder.model,
        centroid=_unit(embeddings.mean(axis=0)),
        embeddings=embeddings,
        created=meta.get("created", ""),
    )


def delete_user(user: str) -> None:
    user = slug(user)
    _meta_path(user).unlink(missing_ok=True)
    for cached in PROFILES_DIR.glob(f"{user}__*.npy"):
        cached.unlink()
    if (ENROLL_DIR / user).exists():
        shutil.rmtree(ENROLL_DIR / user)
