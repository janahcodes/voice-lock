"""Record or import test clips from the command line.

The app's "Test clips" tab does the same thing in the browser; use whichever
is easier.

    # record 10 owner clips with the microphone
    python -m eval.collect --type genuine_correct --n 10

    # a friend records impostor clips on this computer
    python -m eval.collect --type impostor_correct --speaker ali --n 5

    # import voice notes a friend sent you
    python -m eval.collect --type impostor_correct --speaker sara --import notes/*.m4a

Kinds of attempt: genuine_correct, genuine_wrong, impostor_correct,
impostor_wrong, replay, genuine_challenge (see eval/trials.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import List, Optional

from eval.trials import TRIAL_TYPES, list_trials, next_path
from src import audio, config, models, phrase, speaker
from src.lock import VoiceLock


def what_to_say(kind: str, passphrase: str, index: int, challenge: Optional[List[str]]) -> str:
    if kind.endswith("wrong"):
        return config.WRONG_PHRASES[index % len(config.WRONG_PHRASES)]
    if kind == "genuine_challenge":
        return f"{passphrase} ... {' '.join(challenge or [])}"
    return passphrase


def save_clip(lock: Optional[VoiceLock], profile, kind: str, who: str, clip,
              challenge: Optional[List[str]]) -> Path:
    path = next_path(kind, who, challenge)
    audio.save_wav(path, clip)
    if lock is not None:
        score, heard = lock.score_clip(profile, clip)
        print(f"    saved {path.name}: voice score {score:.2f}, Whisper heard \"{heard}\"")
    else:
        print(f"    saved {path.name}")
    return path


def main() -> int:
    config.safe_console()
    parser = argparse.ArgumentParser(description="Record or import test clips.")
    parser.add_argument("--type", required=True, choices=list(TRIAL_TYPES), dest="kind")
    parser.add_argument("--user", help="enrolled owner (default: the only one)")
    parser.add_argument("--speaker", help="who is speaking (default: the owner for owner clips)")
    parser.add_argument("--n", type=int, default=5, help="number of clips to record")
    parser.add_argument("--seconds", type=float, default=config.RECORD_SECONDS)
    parser.add_argument("--import", nargs="+", dest="files", metavar="FILE",
                        help="import existing audio files instead of recording")
    parser.add_argument("--no-score", action="store_true",
                        help="skip the live score feedback (faster start)")
    args = parser.parse_args()

    user = args.user
    if not user:
        users = speaker.list_users()
        if len(users) != 1:
            print("Enrolled users:", ", ".join(users) or "none.",
                  "Pick one with --user." if users else "Enroll first in the app.")
            return 1
        user = users[0]

    lock = profile = None
    try:
        if args.no_score:
            passphrase = json.loads(
                (config.PROFILES_DIR / f"{speaker.slug(user)}.json").read_text(encoding="utf-8"))["passphrase"]
        else:
            lock = VoiceLock()
            profile = lock.profile(user)
            passphrase = profile.passphrase
    except (models.ModelMissing, FileNotFoundError) as exc:
        print(exc)
        return 1

    owner_clip = args.kind.startswith("genuine") or args.kind == "replay"
    who = args.speaker or (speaker.slug(user) if owner_clip else None)
    if not who:
        print("Say who is speaking with --speaker <name>.")
        return 1

    if args.files:
        paths = [Path(p) for pattern in args.files for p in (glob.glob(pattern) or [pattern])]
        for path in paths:
            try:
                clip, issue = audio.prepare(path)
            except Exception as exc:
                clip, issue = None, str(exc)
            if issue:
                print(f"    skipped {path.name}: {issue}")
                continue
            save_clip(lock, profile, args.kind, who, clip, None)
        return 0

    label, should = TRIAL_TYPES[args.kind]
    print(f"\nRecording {args.n} clips: {label} (the lock should {should}).")
    if args.kind == "replay":
        print("Play a recording of the owner saying the passphrase into the microphone.")
    done = len([t for t in list_trials() if t.type == args.kind])
    recorded = 0
    while recorded < args.n:
        challenge = phrase.new_challenge() if args.kind == "genuine_challenge" else None
        line = what_to_say(args.kind, passphrase, done + recorded, challenge)
        try:
            input(f"\n[{recorded + 1}/{args.n}] Press Enter, then say:  \"{line}\"")
        except (EOFError, KeyboardInterrupt):
            print("\nStopped.")
            break
        print(f"    recording {args.seconds:.0f} s ...")
        try:
            raw = audio.record(args.seconds)
        except RuntimeError as exc:
            print(f"    {exc}\n    Use the app's Test clips tab instead.")
            return 1
        clip, issue = audio.prepare(raw)
        if issue:
            print(f"    not saved: {issue}")
            continue
        save_clip(lock, profile, args.kind, who, clip, challenge)
        recorded += 1
    print(f"\nClips are in {config.TRIALS_DIR / args.kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
