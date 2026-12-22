"""Benchmark the lock on a public dataset: the Free Spoken Digit Dataset.

    python -m eval.benchmark_fsdd              # downloads the dataset with git
    python -m eval.benchmark_fsdd --compare    # also compare speaker models

Why: our own recordings give a few dozen trials from a handful of people. FSDD
(github.com/Jakobovski/free-spoken-digit-dataset) has 6 speakers with 50
recordings of every digit, which gives hundreds of trials for free.

Protocol
    * The passphrase is a 6-digit code ("three one four one five nine").
      An utterance is built by joining one speaker's single-digit recordings.
    * Every speaker takes a turn as the owner. Enrollment uses that speaker's
      first 10 takes of each digit; all test clips use the other 40 takes, so
      no recording is ever used for both.
    * Each owner is attacked by the other 5 speakers saying the right code,
      and by everyone (owner included) saying wrong codes.

This is a harder condition than the live demo: the audio is 8 kHz (telephone
bandwidth, upsampled here) and the digits are spoken in isolation.
"""
from __future__ import annotations

import argparse
import itertools
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from eval import metrics, plots
from eval.evaluate import _md_table, analyse, lock_errors, write_summary
from src import audio, config, models, phrase, speaker
from src.lock import VoiceLock

REPO = "https://github.com/Jakobovski/free-spoken-digit-dataset"
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
PASSCODE = [3, 1, 4, 1, 5, 9]
WRONG_CODES = [[2, 7, 1, 8, 2, 8], [1, 2, 3, 4, 5, 6], [9, 8, 7, 6, 5, 4],
               [0, 0, 7, 0, 0, 7], [3, 1, 4, 1, 5, 2]]   # the last is a near miss
N_ENROLL, N_GENUINE, N_WRONG = 5, 20, 10
ENROLL_TAKES, TEST_TAKES = range(0, 10), range(10, 50)
GAP_SECONDS = 0.08


def spoken(code: List[int]) -> str:
    return " ".join(WORDS[d] for d in code)


def find_dataset(path: Optional[Path]) -> Path:
    """Return the folder holding the FSDD wav files, cloning the repo if needed."""
    root = Path(path) if path else config.DATA_DIR / "fsdd"
    recordings = root / "recordings" if (root / "recordings").is_dir() else root
    if any(recordings.glob("*.wav")):
        return recordings
    if path:
        raise SystemExit(f"No FSDD recordings found in {path}.")
    if shutil.which("git") is None:
        raise SystemExit(
            f"git was not found. Download {REPO} as a zip, unpack it, and run:\n"
            "  python -m eval.benchmark_fsdd --fsdd <path to the unpacked folder>")
    print(f"Downloading the Free Spoken Digit Dataset into {root} ...")
    root.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(["git", "clone", "--depth", "1", REPO, str(root)])
    if done.returncode != 0 or not any((root / "recordings").glob("*.wav")):
        raise SystemExit("Could not download the dataset. Check the connection and try again.")
    return root / "recordings"


class Takes:
    """Hands out a speaker's digit recordings so none is used twice per pool."""

    def __init__(self, recordings: Path):
        self.recordings = recordings
        self._cursor: Dict[tuple, itertools.cycle] = {}

    def _next(self, speaker_name: str, digit: int, pool: range) -> Path:
        key = (speaker_name, digit, pool.start)
        if key not in self._cursor:
            self._cursor[key] = itertools.cycle(pool)
        return self.recordings / f"{digit}_{speaker_name}_{next(self._cursor[key])}.wav"

    def utterance(self, speaker_name: str, code: List[int], pool: range) -> np.ndarray:
        gap = np.zeros(int(GAP_SECONDS * config.SAMPLE_RATE), dtype=np.float32)
        parts: List[np.ndarray] = []
        for digit in code:
            clip, _ = audio.prepare(self._next(speaker_name, digit, pool))
            parts += [clip, gap]
        return audio.normalize_level(np.concatenate(parts[:-1]))


def build_clips(takes: Takes, speakers: List[str]) -> Dict[str, Dict[str, list]]:
    """Every utterance needed, as raw audio: clips[speaker][kind] -> list."""
    clips: Dict[str, Dict[str, list]] = {}
    for name in speakers:
        clips[name] = {
            "enroll": [takes.utterance(name, PASSCODE, ENROLL_TAKES) for _ in range(N_ENROLL)],
            "correct": [takes.utterance(name, PASSCODE, TEST_TAKES) for _ in range(N_GENUINE)],
            "wrong": [(WRONG_CODES[i % len(WRONG_CODES)],
                       takes.utterance(name, WRONG_CODES[i % len(WRONG_CODES)], TEST_TAKES))
                      for i in range(N_WRONG)],
        }
    return clips


def run(fsdd: Optional[Path] = None, out_dir: Optional[Path] = None,
        speaker_threshold: Optional[float] = None, compare: bool = False) -> Dict:
    recordings = find_dataset(fsdd)
    speakers = sorted({p.stem.split("_")[1] for p in recordings.glob("*.wav")})
    out_dir = Path(out_dir) if out_dir else config.RESULTS_DIR / "fsdd"
    out_dir.mkdir(parents=True, exist_ok=True)
    p_thr = config.load_settings()["phrase_threshold"]
    passphrase = spoken(PASSCODE)

    lock = VoiceLock()
    print(f"Building utterances for {len(speakers)} speakers: {', '.join(speakers)}")
    clips = build_clips(Takes(recordings), speakers)

    # Run each model once per clip; every owner/attacker pairing reuses them.
    print("Running Whisper and the speaker model on every clip ...")
    start = time.time()
    emb: Dict[str, Dict[str, list]] = defaultdict(dict)
    heard: Dict[str, Dict[str, list]] = defaultdict(dict)
    for name in speakers:
        emb[name]["enroll"] = [lock.encoder.embed(c) for c in clips[name]["enroll"]]
        emb[name]["correct"] = [lock.encoder.embed(c) for c in clips[name]["correct"]]
        emb[name]["wrong"] = [lock.encoder.embed(c) for _, c in clips[name]["wrong"]]
        heard[name]["correct"] = [lock.transcriber.transcribe(c) for c in clips[name]["correct"]]
        heard[name]["wrong"] = [lock.transcriber.transcribe(c) for _, c in clips[name]["wrong"]]
        print(f"  {name}: done ({time.time() - start:.0f} s)")

    rows = []
    for owner in speakers:
        voiceprint = speaker._unit(np.mean(emb[owner]["enroll"], axis=0))
        for name in speakers:
            who = "genuine" if name == owner else "impostor"
            for kind in ("correct", "wrong"):
                for i, vector in enumerate(emb[name][kind]):
                    text = heard[name][kind][i]
                    rows.append({
                        "file": f"owner={owner} speaker={name} {kind}#{i + 1}",
                        "type": f"{who}_{kind}", "speaker": name, "owner": owner,
                        "challenge": "", "seconds": 0.0, "issue": "",
                        "speaker_score": round(float(np.dot(voiceprint, vector)), 4),
                        "heard": text,
                        "phrase_score": round(phrase.phrase_score(text, passphrase), 4),
                        "challenge_score": np.nan,
                    })
    df = pd.DataFrame(rows)

    genuine = df[df["type"] == "genuine_correct"]["speaker_score"].to_numpy()
    impostor = df[df["type"] == "impostor_correct"]["speaker_score"].to_numpy()
    rate, eer_threshold = metrics.eer(genuine, impostor)
    s_thr = round(eer_threshold, 2) if speaker_threshold is None else speaker_threshold
    result = analyse(df, s_thr, p_thr)
    errors = lock_errors(df, s_thr, p_thr)

    comparison = None
    if compare:
        comparison = compare_models(clips, speakers)

    setup = [
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        "- Dataset: Free Spoken Digit Dataset (public, 8 kHz), "
        f"{len(speakers)} speakers: {', '.join(speakers)}",
        f"- Passphrase: the digit code \"{passphrase}\", built from single-digit recordings",
        f"- Each speaker is the owner once; enrolled with {N_ENROLL} utterances, "
        "tested on recordings never used for enrollment",
        f"- Factor 1 (who): {lock.encoder.label}, accept if cosine similarity >= {s_thr:.2f} "
        + ("(this dataset's EER threshold)" if speaker_threshold is None else "(set by hand)"),
        f"- Factor 2 (what): {lock.transcriber.label}, accept if phrase score >= {p_thr:.2f}",
        f"- Trials: {len(df)} ({len(genuine)} genuine, {len(impostor)} impostor with the right code)",
    ]
    df.to_csv(out_dir / "trials.csv", index=False)
    plots.make_all(df, result, out_dir)
    write_summary(out_dir / "summary.md", setup, result, errors, comparison,
                  title="Voice Lock benchmark on the Free Spoken Digit Dataset",
                  notes=[
                      "Each speaker's enrollment and test recordings come from the same microphone "
                      "and sessions, which makes speakers easier to tell apart than in everyday use.",
                      "The audio is 8 kHz and the code is joined from digits spoken in isolation, "
                      "which makes both factors harder than a naturally spoken phrase.",
                      "The speaker threshold is this dataset's own EER threshold; the leave-one-out "
                      "row shows the error when the threshold is set without the clip being tested.",
                  ])

    print()
    for r in result["unlock_table"]:
        print(f"  {r['label']:30s} should {r['should']:11s}  voice {r['voice_only']:4d}/{r['n']:<4d} "
              f"phrase {r['phrase_only']:4d}/{r['n']:<4d}  both {r['both']:4d}/{r['n']:<4d}")
    print(f"\n  Voice factor EER {100 * rate:.1f}% at threshold {eer_threshold:.2f}")
    if comparison is not None:
        print("\n" + _md_table(["Model", "EER"], [[c["model"], f"{100 * c['eer']:.1f}%"]
                                                  for c in comparison.to_dict("records")]))
    print(f"\nReport written to {out_dir / 'summary.md'}")
    return result


def compare_models(clips: Dict[str, Dict[str, list]], speakers: List[str]) -> pd.DataFrame:
    """Pooled EER of every downloaded speaker model on the same utterances."""
    rows = []
    for key, info in config.SPEAKER_MODELS.items():
        if not models.speaker_ready(key):
            continue
        encoder = speaker.SpeakerEncoder(key)
        start = time.perf_counter()
        enroll = {n: [encoder.embed(c) for c in clips[n]["enroll"]] for n in speakers}
        test = {n: [encoder.embed(c) for c in clips[n]["correct"]] for n in speakers}
        count = sum(len(v) for v in enroll.values()) + sum(len(v) for v in test.values())
        ms = 1000.0 * (time.perf_counter() - start) / count
        genuine, impostor = [], []
        for owner in speakers:
            voiceprint = speaker._unit(np.mean(enroll[owner], axis=0))
            for name in speakers:
                scores = [float(np.dot(voiceprint, v)) for v in test[name]]
                (genuine if name == owner else impostor).extend(scores)
        rate, threshold = metrics.eer(genuine, impostor)
        rows.append({"model": info["label"], "key": key, "eer": rate, "threshold": threshold,
                     "genuine_mean": float(np.mean(genuine)), "impostor_mean": float(np.mean(impostor)),
                     "ms_per_clip": ms})
    return pd.DataFrame(rows)


def main() -> int:
    config.safe_console()
    parser = argparse.ArgumentParser(description="Benchmark on the Free Spoken Digit Dataset.")
    parser.add_argument("--fsdd", type=Path, help="folder with the dataset (default: download it)")
    parser.add_argument("--out", type=Path, help="output folder (default: results/fsdd)")
    parser.add_argument("--speaker-threshold", type=float,
                        help="fixed threshold (default: this dataset's EER threshold)")
    parser.add_argument("--compare", action="store_true", help="compare all downloaded speaker models")
    args = parser.parse_args()
    try:
        run(args.fsdd, args.out, args.speaker_threshold, args.compare)
    except models.ModelMissing as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
