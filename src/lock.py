"""The lock: both factors must pass.

    unlocked = (voice matches the enrolled owner) AND (the passphrase was said)

Each factor alone is weak: a voice match alone opens for the owner saying
anything (or a recording of them), and a passphrase alone opens for anyone who
overheard it. Requiring both is the point of the project.
"""
from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Union

import numpy as np

from . import audio, phrase, speaker
from .config import ATTEMPTS_LOG, SAMPLE_RATE, load_settings


@dataclass
class Decision:
    unlocked: bool
    reason: str                 # one line a person can read
    user: str
    # factor 1
    speaker_score: float
    speaker_threshold: float
    speaker_ok: bool
    # factor 2
    heard: str
    expected: str
    phrase_score: float
    phrase_threshold: float
    phrase_ok: bool
    # bookkeeping
    issue: Optional[str] = None  # set when the clip was unusable
    seconds: float = 0.0         # length of speech after trimming
    latency_ms: float = 0.0      # time both models took


@dataclass
class Measurement:
    """What the two models produced for one recording, before any threshold."""
    clip: np.ndarray             # cleaned 16 kHz audio
    issue: Optional[str]         # set when the clip was unusable
    seconds: float = 0.0
    speaker_score: float = 0.0   # cosine similarity to the voiceprint
    heard: str = ""              # Whisper transcript
    latency_ms: float = 0.0


LOG_FIELDS = ["time", "user", "unlocked", "speaker_score", "speaker_threshold",
              "speaker_ok", "phrase_score", "phrase_threshold", "phrase_ok",
              "heard", "expected", "seconds", "latency_ms", "issue", "reason"]


class VoiceLock:
    """Loads both models once and answers unlock attempts."""

    def __init__(self, speaker_model: Optional[str] = None,
                 whisper_model: Optional[str] = None):
        self.encoder = speaker.SpeakerEncoder(speaker_model)
        self.transcriber = phrase.Transcriber(whisper_model)

    # ------------------------------------------------------------ enrolling
    def enroll(self, display_name: str, passphrase: str,
               clips: Sequence[np.ndarray]) -> speaker.Profile:
        return speaker.enroll(display_name, passphrase, clips, self.encoder)

    def profile(self, user: str) -> speaker.Profile:
        return speaker.load_profile(user, self.encoder)

    # ------------------------------------------------------------- scoring
    def score_clip(self, profile: speaker.Profile, clip: np.ndarray):
        """Raw outputs of both models for one prepared clip: (cosine, transcript)."""
        return profile.score(self.encoder.embed(clip)), self.transcriber.transcribe(clip)

    def measure(self, profile: speaker.Profile,
                source: Union[audio.AudioSource, np.ndarray]) -> Measurement:
        """Clean the recording and run both models on it (no decision yet)."""
        clip, issue = audio.prepare(source)
        seconds = len(clip) / SAMPLE_RATE
        if issue is not None:
            return Measurement(clip=clip, issue=issue, seconds=seconds)
        start = time.perf_counter()
        score, heard = self.score_clip(profile, clip)
        return Measurement(clip=clip, issue=None, seconds=seconds, speaker_score=score,
                           heard=heard, latency_ms=(time.perf_counter() - start) * 1000.0)

    def decide(self, profile: speaker.Profile, m: Measurement,
               challenge: Optional[Sequence[str]] = None,
               speaker_threshold: Optional[float] = None,
               phrase_threshold: Optional[float] = None) -> Decision:
        """Apply the two thresholds to a measurement."""
        settings = load_settings()
        s_thr = settings["speaker_threshold"] if speaker_threshold is None else speaker_threshold
        p_thr = settings["phrase_threshold"] if phrase_threshold is None else phrase_threshold
        expected = phrase.expected_text(profile.passphrase, challenge)
        if m.issue is not None:
            return Decision(
                unlocked=False, reason=m.issue, user=profile.user,
                speaker_score=0.0, speaker_threshold=s_thr, speaker_ok=False,
                heard="", expected=expected, phrase_score=0.0,
                phrase_threshold=p_thr, phrase_ok=False, issue=m.issue, seconds=m.seconds)
        said = phrase.check(m.heard, profile.passphrase, p_thr, challenge)
        voice_ok = m.speaker_score >= s_thr
        return Decision(
            unlocked=voice_ok and said.ok,
            reason=_reason(voice_ok, said.ok, profile.display_name, bool(challenge)),
            user=profile.user,
            speaker_score=m.speaker_score, speaker_threshold=s_thr, speaker_ok=voice_ok,
            heard=m.heard, expected=expected, phrase_score=said.score,
            phrase_threshold=p_thr, phrase_ok=said.ok,
            seconds=m.seconds, latency_ms=m.latency_ms)

    def attempt(self, user: Union[str, speaker.Profile],
                source: Union[audio.AudioSource, np.ndarray],
                challenge: Optional[Sequence[str]] = None,
                speaker_threshold: Optional[float] = None,
                phrase_threshold: Optional[float] = None,
                log: bool = True) -> Decision:
        """Decide whether this recording unlocks the given user's lock."""
        profile = user if isinstance(user, speaker.Profile) else self.profile(user)
        decision = self.decide(profile, self.measure(profile, source), challenge,
                               speaker_threshold, phrase_threshold)
        if log:
            log_attempt(decision)
        return decision


def _reason(voice_ok: bool, phrase_ok: bool, name: str, challenge: bool = False) -> str:
    if voice_ok and phrase_ok:
        return f"Voice and passphrase both match. Welcome back, {name}."
    if voice_ok:
        return ("Right voice, but the passphrase or the challenge words are wrong."
                if challenge else "Right voice, wrong passphrase.")
    if phrase_ok:
        return f"Right passphrase, but this is not {name}'s voice."
    return "Neither the voice nor the passphrase matches."


# ------------------------------------------------------------------ logging
def log_attempt(decision: Decision) -> None:
    """Append the attempt to data/attempts.csv (an audit trail for the demo)."""
    ATTEMPTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = asdict(decision)
    row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    for key in ("speaker_score", "phrase_score", "seconds"):
        row[key] = round(row[key], 3)
    row["latency_ms"] = round(row["latency_ms"])
    new_file = not ATTEMPTS_LOG.exists()
    with open(ATTEMPTS_LOG, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def read_attempts() -> List[dict]:
    if not ATTEMPTS_LOG.exists():
        return []
    with open(ATTEMPTS_LOG, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
