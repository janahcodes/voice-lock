"""Score every test recording and write the results tables and plots.

    python -m eval.evaluate                 # evaluate the enrolled user
    python -m eval.evaluate --apply         # ...and save the measured threshold
    python -m eval.evaluate --compare       # ...and compare speaker models

Outputs (in results/):
    summary.md             tables and findings, ready for the report and slides
    trials.csv             one row per recording with both scores
    metrics.json           the same numbers, machine-readable
    scores_by_type.png     voice-match score of every clip, by kind of attempt
    far_frr_threshold.png  FAR and FRR as the threshold moves, EER marked
    roc.png                ROC curve of the voice factor
    unlock_rates.png       how often each kind of attempt unlocked, per system
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from eval import metrics, plots
from eval.trials import TRIAL_TYPES, Trial, list_trials
from src import audio, config, models, phrase, speaker
from src.lock import VoiceLock

MIN_FOR_THRESHOLD = 5   # fewer genuine or impostor clips than this: only warn


# ------------------------------------------------------------------ scoring
def score_trials(lock: VoiceLock, profile: speaker.Profile, trials: List[Trial],
                 verbose: bool = True) -> pd.DataFrame:
    """Run both models on every trial. One row per recording."""
    rows = []
    rng = random.Random(0)
    for i, trial in enumerate(trials, start=1):
        row = {"file": trial.path.name, "type": trial.type, "speaker": trial.speaker,
               "challenge": " ".join(trial.challenge or []), "seconds": 0.0, "issue": "",
               "speaker_score": 0.0, "heard": "", "phrase_score": 0.0,
               "challenge_score": np.nan}
        try:
            clip, issue = audio.prepare(trial.path)
        except Exception as exc:
            clip, issue = np.zeros(0, dtype=np.float32), f"unreadable: {exc}"
        row["seconds"] = round(len(clip) / config.SAMPLE_RATE, 2)
        if issue:
            row["issue"] = issue      # unusable clip: the lock would stay locked
        else:
            score, heard = lock.score_clip(profile, clip)
            row["speaker_score"] = round(score, 4)
            row["heard"] = heard
            expected = phrase.expected_text(profile.passphrase, trial.challenge)
            row["phrase_score"] = round(phrase.phrase_score(heard, expected), 4)
            if trial.type == "replay":
                # What challenge mode would have asked for at that moment.
                words = phrase.new_challenge(rng=rng)
                row["challenge_score"] = round(phrase.phrase_score(
                    heard, phrase.expected_text(profile.passphrase, words)), 4)
        rows.append(row)
        if verbose:
            print(f"  [{i:3d}/{len(trials)}] {trial.type:17s} {trial.path.name:32s} "
                  f"voice {row['speaker_score']:.2f}  phrase {row['phrase_score']:.2f}  "
                  f"heard: {row['heard'][:50]!r}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- analysis
def unlock_table(df: pd.DataFrame, s_thr: float, p_thr: float) -> pd.DataFrame:
    """How many clips of each type each system would let in."""
    out = []
    for trial_type, (label, should) in TRIAL_TYPES.items():
        part = df[df["type"] == trial_type]
        if part.empty:
            continue
        voice = (part["speaker_score"] >= s_thr) & (part["issue"] == "")
        said = (part["phrase_score"] >= p_thr) & (part["issue"] == "")
        out.append({"type": trial_type, "label": label, "should": should, "n": len(part),
                    "voice_only": int(voice.sum()), "phrase_only": int(said.sum()),
                    "both": int((voice & said).sum())})
    return pd.DataFrame(out)


def analyse(df: pd.DataFrame, s_thr: float, p_thr: float) -> Dict:
    """All headline numbers as one dictionary."""
    table = unlock_table(df, s_thr, p_thr)
    result: Dict = {"speaker_threshold": s_thr, "phrase_threshold": p_thr,
                    "n_trials": int(len(df)), "unlock_table": table.to_dict("records")}

    usable = df[df["issue"] == ""]
    genuine = usable[usable["type"] == "genuine_correct"]["speaker_score"].to_numpy()
    impostor = usable[usable["type"] == "impostor_correct"]["speaker_score"].to_numpy()
    result["n_genuine"], result["n_impostor"] = int(len(genuine)), int(len(impostor))
    if len(genuine) and len(impostor):
        rate, threshold = metrics.eer(genuine, impostor)
        loo_far, loo_frr = metrics.leave_one_out(genuine, impostor)
        far_now, frr_now = metrics.far_frr(genuine, impostor, s_thr)
        result["speaker"] = {
            "eer": rate, "eer_threshold": threshold,
            "far_at_threshold": far_now, "frr_at_threshold": frr_now,
            "loo_far": loo_far, "loo_frr": loo_frr,
            "genuine_mean": float(genuine.mean()), "genuine_min": float(genuine.min()),
            "impostor_mean": float(impostor.mean()), "impostor_max": float(impostor.max()),
        }

    right = usable[usable["type"].isin(["genuine_correct", "impostor_correct"])]["phrase_score"].to_numpy()
    wrong = usable[usable["type"].isin(["genuine_wrong", "impostor_wrong"])]["phrase_score"].to_numpy()
    if len(right) and len(wrong):
        rate, threshold = metrics.eer(right, wrong)
        result["phrase"] = {
            "eer": rate, "eer_threshold": threshold,
            "right_mean": float(right.mean()), "right_min": float(right.min()),
            "wrong_mean": float(wrong.mean()), "wrong_max": float(wrong.max()),
            "n_right": int(len(right)), "n_wrong": int(len(wrong)),
        }

    replay = df[df["type"] == "replay"]
    if len(replay):
        voice = (replay["speaker_score"] >= s_thr) & (replay["issue"] == "")
        result["replay"] = {
            "n": int(len(replay)),
            "accepted_standard": int((voice & (replay["phrase_score"] >= p_thr)).sum()),
            "accepted_challenge": int((voice & (replay["challenge_score"] >= p_thr)).sum()),
        }
    return result


def lock_errors(df: pd.DataFrame, s_thr: float, p_thr: float) -> pd.DataFrame:
    """Every clip the full lock got wrong (for the error analysis)."""
    unlocked = (df["speaker_score"] >= s_thr) & (df["phrase_score"] >= p_thr) & (df["issue"] == "")
    should = df["type"].map(lambda t: TRIAL_TYPES[t][1] == "unlock")
    wrong = df[unlocked != should].copy()
    wrong["error"] = np.where(should[unlocked != should], "false reject", "false accept")
    return wrong[["file", "type", "error", "speaker_score", "phrase_score", "heard", "issue"]]


def compare_models(profile_user: str, trials: List[Trial]) -> pd.DataFrame:
    """EER of every downloaded speaker model on the same clips (voice factor only)."""
    wanted = [t for t in trials if t.type in ("genuine_correct", "impostor_correct")]
    clips = {}
    for trial in wanted:
        try:
            clip, issue = audio.prepare(trial.path)
        except Exception:
            continue
        if not issue:
            clips[trial.path] = (trial.type, clip)
    rows = []
    for name, info in config.SPEAKER_MODELS.items():
        if not models.speaker_ready(name):
            continue
        encoder = speaker.SpeakerEncoder(name)
        profile = speaker.load_profile(profile_user, encoder)
        start = time.perf_counter()
        scored = [(kind, profile.score(encoder.embed(clip))) for kind, clip in clips.values()]
        ms = 1000.0 * (time.perf_counter() - start) / max(1, len(scored))
        genuine = [s for kind, s in scored if kind == "genuine_correct"]
        impostor = [s for kind, s in scored if kind == "impostor_correct"]
        rate, threshold = metrics.eer(genuine, impostor)
        rows.append({"model": info["label"], "key": name, "eer": rate, "threshold": threshold,
                     "genuine_mean": float(np.mean(genuine)) if genuine else np.nan,
                     "impostor_mean": float(np.mean(impostor)) if impostor else np.nan,
                     "ms_per_clip": ms})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- report
def _md_table(header: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def describe_setup(profile: speaker.Profile, lock: VoiceLock, df: pd.DataFrame,
                   s_thr: float, p_thr: float) -> List[str]:
    """The bullet list at the top of the report."""
    return [f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
            f"- Enrolled user: {profile.display_name} ({len(profile.embeddings)} enrollment recordings)",
            f"- Passphrase: \"{profile.passphrase}\"",
            f"- Factor 1 (who): {lock.encoder.label}, accept if cosine similarity >= {s_thr:.2f}",
            f"- Factor 2 (what): {lock.transcriber.label}, accept if phrase score >= {p_thr:.2f}",
            f"- Test recordings: {len(df)} from {df['speaker'].nunique()} speakers"]


def write_summary(path: Path, setup: List[str], result: Dict, errors: pd.DataFrame,
                  comparison: Optional[pd.DataFrame] = None,
                  title: str = "Voice Lock evaluation", max_errors: int = 40,
                  notes: Optional[List[str]] = None) -> None:
    s_thr, p_thr = result["speaker_threshold"], result["phrase_threshold"]
    md: List[str] = [f"# {title}", ""] + setup + [""]
    counter = iter(range(1, 20))

    def heading(text: str) -> str:
        return f"## {next(counter)}. {text}"

    md += [heading("How often each kind of attempt unlocked"), "",
           "Each cell is unlocked / total. \"Voice only\" and \"Passphrase only\" are the two "
           "factors on their own; \"Both\" is the actual lock.", ""]
    rows = [[r["label"], r["should"], metrics.pct(r["voice_only"], r["n"]),
             metrics.pct(r["phrase_only"], r["n"]), f"**{metrics.pct(r['both'], r['n'])}**"]
            for r in result["unlock_table"]]
    md += [_md_table(["Attempt", "Should", "Voice only", "Passphrase only", "Both (the lock)"], rows), ""]

    md += [heading("Error rates of the lock (both factors)"), ""]
    rate_rows = []
    for r in result["unlock_table"]:
        if r["should"] == "unlock":
            rate_rows.append([f"FRR: {r['label'].lower()} rejected",
                              metrics.pct_ci(r["n"] - r["both"], r["n"])])
        else:
            rate_rows.append([f"FAR: {r['label'].lower()} accepted",
                              metrics.pct_ci(r["both"], r["n"])])
    md += [_md_table(["Metric", "Result"], rate_rows), "",
           "The 95% confidence interval (Wilson) shows how far the true rate could be "
           "from the measured one given the number of recordings.", ""]

    if "speaker" in result:
        s = result["speaker"]
        md += [heading("Voice factor: choosing the threshold"), "",
               f"Scores compared: {result['n_genuine']} owner clips vs {result['n_impostor']} "
               "impostor clips, all saying the right passphrase.", "",
               _md_table(["Quantity", "Value"], [
                   ["Owner scores (mean / lowest)", f"{s['genuine_mean']:.2f} / {s['genuine_min']:.2f}"],
                   ["Impostor scores (mean / highest)", f"{s['impostor_mean']:.2f} / {s['impostor_max']:.2f}"],
                   ["Equal error rate (EER)", f"{100 * s['eer']:.1f}%"],
                   ["Threshold at the EER", f"{s['eer_threshold']:.2f}"],
                   [f"FAR / FRR at the threshold in use ({s_thr:.2f})",
                    f"{100 * s['far_at_threshold']:.1f}% / {100 * s['frr_at_threshold']:.1f}%"],
                   ["Leave-one-out FAR / FRR",
                    "n/a" if np.isnan(s["loo_far"]) else f"{100 * s['loo_far']:.1f}% / {100 * s['loo_frr']:.1f}%"],
               ]), "",
               "Leave-one-out sets the threshold without the clip being tested, so it is the "
               "fairer estimate of how the lock behaves on new recordings.", ""]

    if "phrase" in result:
        p = result["phrase"]
        md += [heading("Passphrase factor"), "",
               _md_table(["Quantity", "Value"], [
                   [f"Right phrase: score mean / lowest (n={p['n_right']})", f"{p['right_mean']:.2f} / {p['right_min']:.2f}"],
                   [f"Wrong phrase: score mean / highest (n={p['n_wrong']})", f"{p['wrong_mean']:.2f} / {p['wrong_max']:.2f}"],
                   ["Equal error rate (EER)", f"{100 * p['eer']:.1f}%"],
               ]), ""]

    if "replay" in result:
        r = result["replay"]
        md += [heading("Replay attack"), "",
               f"A recording of the owner saying the passphrase was played into the microphone "
               f"{r['n']} times.", "",
               _md_table(["Mode", "Recordings that unlocked"], [
                   ["Standard (fixed passphrase)", metrics.pct_ci(r["accepted_standard"], r["n"])],
                   ["Challenge mode (passphrase + 2 random words)", metrics.pct_ci(r["accepted_challenge"], r["n"])],
               ]), "",
               "A replayed recording carries the right voice and the right words, so the two "
               "factors alone cannot stop it. Challenge mode asks for two random words that "
               "an old recording cannot contain.", ""]

    if comparison is not None and not comparison.empty:
        md += [heading("Speaker model comparison (voice factor only)"), "",
               _md_table(["Model", "EER", "EER threshold", "Owner mean", "Impostor mean", "ms / clip"],
                         [[c["model"], f"{100 * c['eer']:.1f}%", f"{c['threshold']:.2f}",
                           f"{c['genuine_mean']:.2f}", f"{c['impostor_mean']:.2f}", f"{c['ms_per_clip']:.0f}"]
                          for c in comparison.to_dict("records")]), ""]

    md += [heading("Errors made by the lock"), ""]
    if errors.empty:
        md += ["None: every recording was handled correctly at these thresholds.", ""]
    else:
        shown = errors.head(max_errors)
        md += [_md_table(["File", "Attempt", "Error", "Voice score", "Phrase score", "Whisper heard"],
                         [[e["file"], e["type"], e["error"], f"{e['speaker_score']:.2f}",
                           f"{e['phrase_score']:.2f}", e["heard"] or e["issue"]]
                          for e in shown.to_dict("records")]), ""]
        if len(errors) > len(shown):
            md += [f"Showing {len(shown)} of {len(errors)}; the full list is in trials.csv.", ""]

    notes = notes or [
        "The test set is small, so read the confidence intervals, not just the percentages.",
        "The EER threshold was chosen on these same recordings; the leave-one-out row corrects for that.",
        "Impostors recorded on a different microphone are easier to reject than ones using the owner's microphone.",
    ]
    md += ["## Reading these numbers", ""] + [f"- {note}" for note in notes] + [""]
    path.write_text("\n".join(md), encoding="utf-8")


# --------------------------------------------------------------------- main
def run(user: str, trials_dir: Optional[Path] = None, out_dir: Optional[Path] = None,
        speaker_threshold: Optional[float] = None, phrase_threshold: Optional[float] = None,
        apply: bool = False, compare: bool = False, verbose: bool = True,
        lock: Optional[VoiceLock] = None) -> Dict:
    settings = config.load_settings()
    s_thr = settings["speaker_threshold"] if speaker_threshold is None else speaker_threshold
    p_thr = settings["phrase_threshold"] if phrase_threshold is None else phrase_threshold
    out_dir = Path(out_dir) if out_dir else config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    trials = list_trials(trials_dir)
    if not trials:
        raise SystemExit(
            f"No test recordings found in {trials_dir or config.TRIALS_DIR}.\n"
            "Record some first:  python -m eval.collect --type genuine_correct --speaker <name>")

    lock = lock or VoiceLock()
    profile = lock.profile(user)
    if verbose:
        print(f"Scoring {len(trials)} recordings against {profile.display_name}'s voiceprint ...")
    df = score_trials(lock, profile, trials, verbose=verbose)

    first = analyse(df, s_thr, p_thr)
    if apply and "speaker" in first:
        if min(first["n_genuine"], first["n_impostor"]) < MIN_FOR_THRESHOLD:
            print(f"Warning: fewer than {MIN_FOR_THRESHOLD} genuine or impostor clips; "
                  "the saved threshold is a rough estimate.")
        s_thr = round(float(first["speaker"]["eer_threshold"]), 2)
        config.save_settings(speaker_threshold=s_thr)
        print(f"Saved speaker threshold {s_thr:.2f} to {config.SETTINGS_FILE}")
    result = analyse(df, s_thr, p_thr)
    errors = lock_errors(df, s_thr, p_thr)
    comparison = compare_models(profile.user, trials) if compare else None

    df.to_csv(out_dir / "trials.csv", index=False)
    plots.make_all(df, result, out_dir)
    write_summary(out_dir / "summary.md", describe_setup(profile, lock, df, s_thr, p_thr),
                  result, errors, comparison)
    payload = dict(result)
    payload.update({"user": profile.user, "passphrase": profile.passphrase,
                    "speaker_model": lock.encoder.model, "whisper_model": lock.transcriber.model})
    if comparison is not None:
        payload["model_comparison"] = comparison.to_dict("records")
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    if verbose:
        print()
        for r in result["unlock_table"]:
            print(f"  {r['label']:38s} should {r['should']:11s}  voice {r['voice_only']:3d}/{r['n']:<3d} "
                  f"phrase {r['phrase_only']:3d}/{r['n']:<3d}  both {r['both']:3d}/{r['n']:<3d}")
        if "speaker" in result:
            s = result["speaker"]
            print(f"\n  Voice factor EER {100 * s['eer']:.1f}% at threshold {s['eer_threshold']:.2f} "
                  f"(in use: {s_thr:.2f})")
        print(f"\nReport written to {out_dir / 'summary.md'}")
    return result


def main() -> int:
    config.safe_console()
    parser = argparse.ArgumentParser(description="Evaluate the voice lock on the test recordings.")
    parser.add_argument("--user", help="enrolled user to test against (default: the only one)")
    parser.add_argument("--trials", type=Path, help="folder of test recordings (default: data/trials)")
    parser.add_argument("--out", type=Path, help="output folder (default: results)")
    parser.add_argument("--speaker-threshold", type=float)
    parser.add_argument("--phrase-threshold", type=float)
    parser.add_argument("--apply", action="store_true",
                        help="save the measured EER threshold so the lock uses it")
    parser.add_argument("--compare", action="store_true",
                        help="also compare all downloaded speaker models")
    args = parser.parse_args()

    user = args.user
    if not user:
        users = speaker.list_users()
        if len(users) != 1:
            print("Enrolled users:", ", ".join(users) or "none",
                  "\nPick one with --user <name>." if users else "\nEnroll first in the app.")
            return 1
        user = users[0]
    try:
        run(user, args.trials, args.out, args.speaker_threshold, args.phrase_threshold,
            apply=args.apply, compare=args.compare)
    except (models.ModelMissing, FileNotFoundError) as exc:
        print(exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
