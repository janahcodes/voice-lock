"""Factor 2: WHAT was said (passphrase check).

Whisper transcribes the clip and the transcript is compared with the expected
passphrase. The comparison is fuzzy on purpose: speech recognition makes small
spelling and word-boundary mistakes ("opens esame" for "open sesame") that
should not lock the owner out, while a different phrase must still fail.

Whisper is given no hint about the passphrase. Prompting it with the expected
words would make it "hear" them more often and weaken this factor.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional, Sequence

import numpy as np

from . import models
from .config import (CHALLENGE_WORDS, N_CHALLENGE_WORDS, NUM_THREADS,
                     SAMPLE_RATE, WHISPER_MODELS, load_settings)

_DIGITS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
           "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
MIN_CHECKED_WORD = 3   # words shorter than this ("my", "is") are not checked alone


class Transcriber:
    """Speech-to-text with Whisper (ONNX)."""

    def __init__(self, model: Optional[str] = None, num_threads: int = NUM_THREADS):
        import sherpa_onnx

        self.model = model or load_settings()["whisper_model"]
        paths = models.require_whisper(self.model)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(paths["encoder"]),
            decoder=str(paths["decoder"]),
            tokens=str(paths["tokens"]),
            language="en",
            task="transcribe",
            num_threads=num_threads,
            decoding_method="greedy_search",
        )
        self.label = WHISPER_MODELS[self.model]["label"]

    def transcribe(self, x: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        try:
            # Default cap is 6 tokens per second of audio, which can cut off a
            # fast speaker. Older library versions have no such option.
            stream.set_option("max_tokens_per_second", "12")
        except Exception:
            pass
        stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(x, dtype=np.float32))
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()


# ------------------------------------------------------------------ matching
def normalize(text: str) -> str:
    """Lower-case, drop sound tags like "(buzzing)", spell digits, strip punctuation."""
    text = text.lower()
    text = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", text)
    text = re.sub(r"\d", lambda m: f" {_DIGITS[m.group()]} ", text)
    text = text.replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _ratio(a: str, b: str) -> float:
    """Similarity of two strings, 0..1 (1 = identical)."""
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _best_window(word: str, haystack: str) -> float:
    """How well `word` appears anywhere inside `haystack` (best fuzzy match)."""
    best = 0.0
    for length in (len(word) - 1, len(word), len(word) + 1):
        if length < 1:
            continue
        for start in range(0, max(1, len(haystack) - length + 1)):
            best = max(best, _ratio(word, haystack[start:start + length]))
            if best == 1.0:
                return best
    return best


def phrase_score(heard: str, expected: str) -> float:
    """Match score between a transcript and the expected phrase, 0..1.

    Spaces are ignored so word-boundary slips do not matter. The score is the
    smaller of two checks:
      1. overall similarity of the two strings, and
      2. the worst-matched expected word (each word must show up somewhere).
    Check 2 is what stops "close sesame ..." from passing as "open sesame ...":
    most of the string matches, but the word "open" is nowhere to be found.
    """
    heard_flat = normalize(heard).replace(" ", "")
    words = normalize(expected).split()
    expected_flat = "".join(words)
    if not heard_flat or not expected_flat:
        return 0.0
    overall = _ratio(heard_flat, expected_flat)
    checked = [w for w in words if len(w) >= MIN_CHECKED_WORD] or words
    weakest = min(_best_window(w, heard_flat) for w in checked)
    return float(min(overall, weakest))


# ----------------------------------------------------------------- challenge
def new_challenge(n: int = N_CHALLENGE_WORDS,
                  rng: Optional[random.Random] = None) -> List[str]:
    """Random words the speaker must add after the passphrase (anti-replay)."""
    return (rng or random.SystemRandom()).sample(CHALLENGE_WORDS, n)


def expected_text(passphrase: str, challenge: Optional[Sequence[str]] = None) -> str:
    return passphrase if not challenge else f"{passphrase} {' '.join(challenge)}"


@dataclass
class PhraseResult:
    heard: str          # raw Whisper transcript
    expected: str       # passphrase (+ challenge words)
    score: float
    ok: bool


def check(heard: str, passphrase: str, threshold: float,
          challenge: Optional[Sequence[str]] = None) -> PhraseResult:
    expected = expected_text(passphrase, challenge)
    score = phrase_score(heard, expected)
    return PhraseResult(heard=heard, expected=expected, score=score, ok=score >= threshold)
