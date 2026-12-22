"""Test recordings ("trials") for the evaluation, and how they are stored.

Each kind of attempt has its own folder under data/trials/:

    genuine_correct    owner says the passphrase             -> must unlock
    genuine_wrong      owner says a different phrase         -> must stay locked
    impostor_correct   someone else says the passphrase      -> must stay locked
    impostor_wrong     someone else says a different phrase  -> must stay locked
    replay             a recording of the owner played back  -> should stay locked
    genuine_challenge  owner says passphrase + challenge     -> must unlock
                       words (challenge mode)

File names are <speaker>_<number>.wav. Challenge clips carry their words in
the name:  sam_03__blue_river.wav
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.config import TRIALS_DIR
from src.speaker import slug

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".webm"}

# type -> (description, what the lock should do)
TRIAL_TYPES = {
    "genuine_correct": ("Owner, right passphrase", "unlock"),
    "genuine_wrong": ("Owner, wrong phrase", "stay locked"),
    "impostor_correct": ("Impostor, right passphrase", "stay locked"),
    "impostor_wrong": ("Impostor, wrong phrase", "stay locked"),
    "replay": ("Recording of owner, played back", "stay locked"),
    "genuine_challenge": ("Owner, passphrase + challenge words", "unlock"),
}


@dataclass
class Trial:
    path: Path
    type: str
    speaker: str
    challenge: Optional[List[str]] = None


def parse_name(path: Path, trial_type: str) -> Trial:
    stem = path.stem
    challenge = None
    if "__" in stem:
        stem, words = stem.split("__", 1)
        challenge = [w for w in words.split("_") if w] or None
    speaker = re.sub(r"_\d+$", "", stem) or stem
    return Trial(path=path, type=trial_type, speaker=speaker, challenge=challenge)


def list_trials(folder: Optional[Path] = None) -> List[Trial]:
    folder = Path(folder) if folder else TRIALS_DIR
    trials: List[Trial] = []
    for trial_type in TRIAL_TYPES:
        sub = folder / trial_type
        if not sub.is_dir():
            continue
        for path in sorted(sub.iterdir()):
            if path.suffix.lower() in AUDIO_SUFFIXES:
                trials.append(parse_name(path, trial_type))
    return trials


def next_path(trial_type: str, speaker: str, challenge: Optional[List[str]] = None,
              folder: Optional[Path] = None) -> Path:
    """Path for the next recording of this speaker and type (never overwrites)."""
    if trial_type not in TRIAL_TYPES:
        raise KeyError(f"Unknown trial type '{trial_type}'. Options: {list(TRIAL_TYPES)}")
    sub = (Path(folder) if folder else TRIALS_DIR) / trial_type
    sub.mkdir(parents=True, exist_ok=True)
    name = slug(speaker)
    number = 1
    while any(sub.glob(f"{name}_{number:02d}*")):
        number += 1
    tail = f"__{'_'.join(challenge)}" if challenge else ""
    return sub / f"{name}_{number:02d}{tail}.wav"
