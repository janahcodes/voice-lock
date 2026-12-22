"""Check that the installation works, without needing a microphone.

    python scripts/selftest.py

Uses the sample clips that ship with the Whisper model (three different
speakers) and a temporary data folder, so real enrollments are never touched.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_scratch = tempfile.TemporaryDirectory()
os.environ["VOICELOCK_DATA"] = _scratch.name   # must be set before importing src

KNOWN_TEXT = ("after early nightfall the yellow lamps would light up here and "
              "there the squalid quarter of the brothels")
failures = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    print("Voice Lock self-test")
    try:
        import numpy as np
        from src import audio, config, models, phrase
        from src.lock import VoiceLock
    except Exception as exc:
        print(f"  [FAIL] importing the project: {exc}")
        print("  Install the packages first:  pip install -r requirements.txt")
        return 1

    config.safe_console()
    settings = config.load_settings()
    check("speaker model downloaded", models.speaker_ready(settings["speaker_model"]))
    check("Whisper model downloaded", models.whisper_ready(settings["whisper_model"]))
    if failures:
        print("\nRun:  python scripts/download_models.py")
        return 1

    start = time.time()
    try:
        lock = VoiceLock()
    except Exception as exc:
        check("models load", False, str(exc))
        return 1
    check("models load", True, f"{time.time() - start:.1f} s")

    samples = models.whisper_paths(settings["whisper_model"])["dir"] / "test_wavs"
    clip_a, _ = audio.prepare(samples / "0.wav")       # speaker A
    clip_b, _ = audio.prepare(samples / "1.wav")       # speaker B
    clip_c, issue_c = audio.prepare(samples / "8k.wav")  # speaker C, 8 kHz file
    check("audio loading and resampling", issue_c is None and len(clip_c) > config.SAMPLE_RATE)

    start = time.time()
    heard = lock.transcriber.transcribe(clip_a)
    score = phrase.phrase_score(heard, KNOWN_TEXT)
    check("Whisper transcribes a known sentence", score >= 0.8,
          f"match {score:.2f}, {time.time() - start:.1f} s")

    half = len(clip_b) // 2
    first, second = lock.encoder.embed(clip_b[:half]), lock.encoder.embed(clip_b[half:])
    other = lock.encoder.embed(clip_a)
    same, different = float(np.dot(first, second)), float(np.dot(first, other))
    check("speaker model tells two voices apart", same > 0.5 > different,
          f"same voice {same:.2f}, different voice {different:.2f}")

    # Full lock: enroll speaker A with the known sentence as the passphrase.
    noisy = clip_a + np.random.default_rng(0).normal(0, 0.003, len(clip_a)).astype(np.float32)
    lock.enroll("Self Test", KNOWN_TEXT, [clip_a, noisy])
    opened = lock.attempt("self_test", clip_a, speaker_threshold=0.6, phrase_threshold=0.75)
    check("lock opens for the enrolled voice and phrase", opened.unlocked,
          f"voice {opened.speaker_score:.2f}, phrase {opened.phrase_score:.2f}")
    stranger = lock.attempt("self_test", clip_b, speaker_threshold=0.6, phrase_threshold=0.75)
    check("lock stays shut for another speaker", not stranger.unlocked,
          f"voice {stranger.speaker_score:.2f}, phrase {stranger.phrase_score:.2f}")
    silence = lock.attempt("self_test", np.zeros(config.SAMPLE_RATE, dtype=np.float32))
    check("silence is rejected", not silence.unlocked and silence.issue is not None)
    check("attempts are logged", config.ATTEMPTS_LOG.exists())

    try:
        import sounddevice as sd
        device = sd.query_devices(kind="input")
        print(f"  [info] default microphone: {device['name']}")
    except Exception:
        print("  [info] no microphone found by Python. The app records through the "
              "browser, so this only matters for eval/collect.py.")

    if failures:
        print(f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    code = main()
    _scratch.cleanup()
    sys.exit(code)
