"""Voice Lock: the lock screen.

Start it with  python run.py  (or run.bat on Windows).

Tabs
    Unlock      the lock itself: speak, and see both factors decide
    Enroll      record the passphrase five times to create a voiceprint
    Test clips  record or upload the trials used by the evaluation
    Results     run the evaluation and see the tables, plots and attempt log
"""
from __future__ import annotations

import hashlib
import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from eval.trials import TRIAL_TYPES, list_trials, next_path
from src import audio, config, models, phrase, speaker
from src.lock import VoiceLock, log_attempt, read_attempts

st.set_page_config(page_title="Voice Lock", page_icon="🔒", layout="centered")

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 820px;}
.lock-card {border-radius: 18px; padding: 30px 26px; text-align: center; margin: 4px 0 18px 0;
            border: 2px solid #3a4150; background: #171b24;}
.lock-card .icon {font-size: 64px; line-height: 1.1;}
.lock-card .state {font-size: 34px; font-weight: 800; letter-spacing: 3px; margin-top: 6px;}
.lock-card .why {font-size: 17px; margin-top: 8px; color: #c9d1e0;}
.lock-card .say {font-size: 15px; margin-top: 14px; color: #9aa4b8;}
.lock-card .words {display: inline-block; margin-top: 8px; padding: 6px 16px; border-radius: 999px;
                   background: #26304a; color: #ffffff; font-size: 22px; font-weight: 700; letter-spacing: 1px;}
.lock-card.open {border-color: #2ecc71; background: #10261a;}
.lock-card.open .state {color: #2ecc71;}
.lock-card.denied {border-color: #ff5c5c; background: #2a1416;}
.lock-card.denied .state {color: #ff5c5c;}
.factor {border-radius: 14px; padding: 16px 18px; border: 1px solid #3a4150; background: #171b24; height: 100%;}
.factor .name {font-size: 13px; text-transform: uppercase; letter-spacing: 1.5px; color: #9aa4b8;}
.factor .verdict {font-size: 22px; font-weight: 700; margin: 4px 0 10px 0;}
.factor .pass {color: #2ecc71;}
.factor .fail {color: #ff5c5c;}
.factor .detail {font-size: 14px; color: #c9d1e0; margin-top: 10px; word-wrap: break-word;}
.meter {position: relative; height: 12px; border-radius: 6px; background: #2b3242; margin-top: 6px;}
.meter .fill {position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px;}
.meter .tick {position: absolute; top: -5px; bottom: -5px; width: 3px; background: #ffffff; border-radius: 2px;}
.meter-legend {display: flex; justify-content: space-between; font-size: 12px; color: #9aa4b8; margin-top: 8px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading the speech models ...")
def get_lock(speaker_model: str, whisper_model: str) -> VoiceLock:
    return VoiceLock(speaker_model, whisper_model)


def audio_id(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def meter(score: float, threshold: float, ok: bool) -> str:
    fill = 100.0 * min(1.0, max(0.0, score))
    tick = 100.0 * min(1.0, max(0.0, threshold))
    colour = "#2ecc71" if ok else "#ff5c5c"
    return (f'<div class="meter"><div class="fill" style="width:{fill:.1f}%;background:{colour}"></div>'
            f'<div class="tick" style="left:calc({tick:.1f}% - 1px)"></div></div>'
            f'<div class="meter-legend"><span>score {score:.2f}</span>'
            f'<span>needs {threshold:.2f} (white mark)</span></div>')


def factor_card(name: str, ok: bool, score: float, threshold: float, detail: str) -> str:
    verdict = '<span class="pass">✓ Pass</span>' if ok else '<span class="fail">✗ Fail</span>'
    return (f'<div class="factor"><div class="name">{name}</div><div class="verdict">{verdict}</div>'
            f'{meter(score, threshold, ok)}<div class="detail">{detail}</div></div>')


def lock_card(kind: str, icon: str, state: str, why: str, say: str = "", words: str = "") -> str:
    extra = f'<div class="say">{say}</div>' if say else ""
    if words:
        extra += f'<div class="words">{html.escape(words)}</div>'
    return (f'<div class="lock-card {kind}"><div class="icon">{icon}</div>'
            f'<div class="state">{state}</div><div class="why">{html.escape(why)}</div>{extra}</div>')


def show_sound(clip: np.ndarray) -> None:
    """Draw the waveform and log-mel spectrogram of the cleaned clip."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted, surface = "#e6e9f0", "#9aa4b8", "#0e1117"
    blues = LinearSegmentedColormap.from_list("blues", [surface, "#1b64be", "#84b9f3", "#e8f2fe"])
    seconds = np.arange(len(clip)) / config.SAMPLE_RATE
    mel = audio.log_mel_spectrogram(clip)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.4, 4.2), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 2]})
    fig.patch.set_facecolor(surface)
    top.plot(seconds, clip, color="#84b9f3", linewidth=0.6)
    top.set_ylabel("Amplitude", color=muted, fontsize=9)
    bottom.imshow(mel, origin="lower", aspect="auto", cmap=blues,
                  extent=[0, len(clip) / config.SAMPLE_RATE, 0, mel.shape[0]],
                  vmin=mel.max() - 70, vmax=mel.max())
    bottom.set_ylabel("Mel band (low to high pitch)", color=muted, fontsize=9)
    bottom.set_xlabel("Time (s)", color=muted, fontsize=9)
    for ax in (top, bottom):
        ax.set_facecolor(surface)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    top.set_title("Waveform (top) and log-mel spectrogram (bottom): the input both models start from",
                  color=ink, fontsize=10, loc="left")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def reset_unlock() -> None:
    """Arm the lock again: forget the last attempt and draw new challenge words."""
    st.session_state.unlock_round = st.session_state.get("unlock_round", 0) + 1
    st.session_state.pop("unlock_result", None)
    st.session_state.challenge_words = phrase.new_challenge()


# ------------------------------------------------------------------- set-up
config.ensure_dirs()
settings = config.load_settings()

try:
    lock = get_lock(settings["speaker_model"], settings["whisper_model"])
except models.ModelMissing as exc:
    st.error(f"{exc}")
    st.info("The model files are missing. In the project folder run:  "
            "`python scripts/download_models.py`  and then reload this page.")
    st.stop()
except Exception as exc:  # e.g. the library failed to load
    st.error(f"Could not load the speech models: {exc}")
    st.stop()

if "challenge_words" not in st.session_state:
    reset_unlock()

users = speaker.list_users()
# Widget state may only be changed before the widget is drawn, so a newly
# enrolled (or deleted) user is applied here, at the start of the next run.
if "pending_user" in st.session_state:
    st.session_state.active_user = st.session_state.pop("pending_user")
if st.session_state.get("active_user") not in users:
    st.session_state.pop("active_user", None)

with st.sidebar:
    st.header("Voice Lock")
    if users:
        active_user = st.selectbox("Locked account", users, key="active_user",
                                   format_func=speaker.display_name, on_change=reset_unlock)
    else:
        active_user = None
        st.caption("No one is enrolled yet. Start in the Enroll tab.")
    challenge_on = st.toggle(
        "Challenge mode (anti-replay)", value=False, on_change=reset_unlock,
        help="Adds two random words to say after the passphrase, so a recording "
             "of the owner made earlier cannot unlock.")
    reveal = st.toggle("Show the passphrase on screen", value=False,
                       help="Handy while rehearsing. Leave off in the demo.")
    st.divider()
    st.subheader("Thresholds")
    s_thr = st.slider("Voice match needs", 0.0, 1.0, float(settings["speaker_threshold"]), 0.01,
                      help="Cosine similarity between the attempt and the voiceprint. "
                           "Higher = stricter: fewer impostors get in, the owner is rejected more often.")
    p_thr = st.slider("Passphrase match needs", 0.0, 1.0, float(settings["phrase_threshold"]), 0.01,
                      help="How closely the transcript must match the passphrase.")
    if st.button("Save as default"):
        config.save_settings(speaker_threshold=round(s_thr, 2), phrase_threshold=round(p_thr, 2))
        st.success("Saved.")
    st.divider()
    with st.expander("Models"):
        ready_speaker = [m for m in config.SPEAKER_MODELS if models.speaker_ready(m)]
        ready_whisper = [m for m in config.WHISPER_MODELS if models.whisper_ready(m)]
        pick_speaker = st.selectbox(
            "Voice model", ready_speaker, index=ready_speaker.index(lock.encoder.model),
            format_func=lambda m: config.SPEAKER_MODELS[m]["label"],
            help="Each model scores on its own scale, so re-run the evaluation and "
                 "re-apply the threshold after switching.")
        pick_whisper = st.selectbox(
            "Speech recognition", ready_whisper, index=ready_whisper.index(lock.transcriber.model),
            format_func=lambda m: config.WHISPER_MODELS[m]["label"],
            help="small.en is slower but copes better with accents and unusual words.")
        if (pick_speaker, pick_whisper) != (lock.encoder.model, lock.transcriber.model):
            config.save_settings(speaker_model=pick_speaker, whisper_model=pick_whisper)
            reset_unlock()
            st.rerun()
        st.caption("More models: python scripts/download_models.py --all  "
                   "or  --whisper small.en")
    st.caption("Everything runs on this computer.")

tab_unlock, tab_enroll, tab_trials, tab_results = st.tabs(["Unlock", "Enroll", "Test clips", "Results"])


# =================================================================== UNLOCK
with tab_unlock:
    if not active_user:
        st.markdown(lock_card("", "🔒", "NO OWNER YET", "Enroll a voice in the Enroll tab to arm the lock."),
                    unsafe_allow_html=True)
    else:
        profile = lock.profile(active_user)
        challenge = st.session_state.challenge_words if challenge_on else None
        round_id = st.session_state.get("unlock_round", 0)
        card_slot = st.empty()

        recorded = st.audio_input("Record your attempt", key=f"unlock_mic_{round_id}")
        with st.expander("Or upload a recording instead"):
            uploaded = st.file_uploader("Audio file", key=f"unlock_file_{round_id}",
                                        type=["wav", "flac", "ogg", "mp3", "m4a", "opus", "webm"])
        source = recorded or uploaded

        if source is not None:
            data = source.getvalue()
            key = audio_id(data)
            cached = st.session_state.get("unlock_result")
            if not cached or cached["id"] != key:
                try:
                    with st.spinner("Checking voice and passphrase ..."):
                        measurement = lock.measure(profile, data if recorded else source)
                    st.session_state.unlock_result = {"id": key, "m": measurement}
                    log_attempt(lock.decide(profile, measurement, challenge, s_thr, p_thr))
                except Exception as exc:
                    st.session_state.pop("unlock_result", None)
                    st.error(f"Could not read that recording: {exc}")

        result = st.session_state.get("unlock_result") if source is not None else None
        if result is None:
            say = "Say your passphrase"
            words = ""
            if reveal:
                say = f"Say: “{html.escape(profile.passphrase)}”"
            if challenge:
                say += ", then these two words:"
                words = " ".join(challenge).upper()
            card_slot.markdown(
                lock_card("", "🔒", "LOCKED", f"{profile.display_name}'s account", say, words),
                unsafe_allow_html=True)
        else:
            m = result["m"]
            decision = lock.decide(profile, m, challenge, s_thr, p_thr)
            if decision.unlocked:
                card_slot.markdown(lock_card("open", "🔓", "UNLOCKED", decision.reason),
                                   unsafe_allow_html=True)
            else:
                card_slot.markdown(lock_card("denied", "🔒", "ACCESS DENIED", decision.reason),
                                   unsafe_allow_html=True)

            if m.issue is None:
                left, right = st.columns(2)
                left.markdown(factor_card(
                    "Factor 1 · Who is speaking", decision.speaker_ok, decision.speaker_score,
                    decision.speaker_threshold,
                    f"Similarity to {html.escape(profile.display_name)}'s voiceprint."),
                    unsafe_allow_html=True)
                heard = html.escape(decision.heard) or "(nothing)"
                detail = f"Whisper heard: “{heard}”"
                if reveal:
                    detail += f"<br>Expected: “{html.escape(decision.expected)}”"
                right.markdown(factor_card(
                    "Factor 2 · What was said", decision.phrase_ok, decision.phrase_score,
                    decision.phrase_threshold, detail), unsafe_allow_html=True)
                st.caption(f"{m.seconds:.1f} s of speech · both models answered in {m.latency_ms:.0f} ms")
                with st.expander("What the models saw"):
                    show_sound(m.clip)
            if decision.unlocked:
                vault = config.DATA_DIR / f"vault_{profile.user}.txt"
                with st.container(border=True):
                    st.markdown("**Vault** · only visible while unlocked")
                    note = st.text_area("Secret note", value=vault.read_text(encoding="utf-8") if vault.exists() else
                                        "This note is protected by my voice.", label_visibility="collapsed")
                    if st.button("Save note"):
                        vault.write_text(note, encoding="utf-8")
                        st.success("Saved.")
            st.button("Lock again", on_click=reset_unlock, type="primary")


# =================================================================== ENROLL
with tab_enroll:
    st.subheader("Create a voiceprint")
    st.write(f"Record the passphrase {config.N_ENROLL} times in your normal voice, on the "
             "microphone you will use for the demo. Each take is checked before it is kept.")
    name = st.text_input("Your name", value=st.session_state.get("enroll_name", ""))
    passphrase_text = st.text_input(
        "Passphrase", value=st.session_state.get("enroll_phrase", config.DEFAULT_PASSPHRASE),
        help="Pick 4 or more everyday words. Longer phrases give the voice check more to work with. "
             "If a take keeps being misheard, swap the word Whisper gets wrong.")
    st.session_state.enroll_name, st.session_state.enroll_phrase = name, passphrase_text
    takes = st.session_state.setdefault("enroll_takes", [])
    enroll_round = st.session_state.get("enroll_round", 0)

    if len(takes) < config.N_ENROLL:
        take_audio = st.audio_input(f"Take {len(takes) + 1} of {config.N_ENROLL}",
                                    key=f"enroll_mic_{enroll_round}")
        if take_audio is not None:
            take_bytes = take_audio.getvalue()
            take_key = audio_id(take_bytes) + passphrase_text
            rejected = st.session_state.get("enroll_rejected", {})
            if not passphrase_text.strip():
                st.error("Type the passphrase first.")
            elif rejected.get("id") == take_key:
                st.error(rejected["why"])
            else:
                try:
                    clip, issue = audio.prepare(take_bytes)
                except Exception as exc:
                    clip, issue = None, f"Could not read that recording: {exc}"
                why = None
                if issue:
                    why = f"Take not kept. {issue}"
                else:
                    with st.spinner("Checking the take ..."):
                        heard = lock.transcriber.transcribe(clip)
                    score = phrase.phrase_score(heard, passphrase_text)
                    if score < p_thr:
                        why = (f"Take not kept. Whisper heard “{heard}”, which does not match the "
                               f"passphrase (score {score:.2f}). Try again, a little slower and clearer.")
                if why:
                    st.session_state.enroll_rejected = {"id": take_key, "why": why}
                    st.error(why)
                else:
                    takes.append({"clip": clip, "heard": heard, "score": score,
                                  "embedding": lock.encoder.embed(clip)})
                    st.session_state.enroll_round = enroll_round + 1
                    st.rerun()

    if takes:
        st.progress(min(1.0, len(takes) / config.N_ENROLL),
                    text=f"{len(takes)} of {config.N_ENROLL} takes recorded")
        agreement = speaker.consistency(np.stack([t["embedding"] for t in takes]))
        for i, take in enumerate(takes):
            cols = st.columns([6, 1])
            line = f"**Take {i + 1}** · heard “{take['heard']}” · {len(take['clip']) / config.SAMPLE_RATE:.1f} s"
            if len(takes) > 1:
                line += f" · agrees with the other takes: {agreement[i]:.2f}"
                if agreement[i] < 0.5:
                    line += " ⚠️ sounds different from the rest; consider redoing it"
            cols[0].markdown(line)
            if cols[1].button("Redo", key=f"redo_{i}"):
                takes.pop(i)
                st.rerun()

    ready = len(takes) >= config.N_ENROLL and name.strip() and passphrase_text.strip()
    if st.button("Save voiceprint", type="primary", disabled=not ready):
        try:
            saved = lock.enroll(name, passphrase_text, [t["clip"] for t in takes])
            st.session_state.enroll_takes = []
            st.session_state.enroll_round = enroll_round + 1
            st.session_state.pending_user = saved.user
            reset_unlock()
            st.session_state.enroll_done = saved.display_name
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save: {exc}")
    if st.session_state.get("enroll_done"):
        st.success(f"{st.session_state.pop('enroll_done')} is enrolled. Go to the Unlock tab and try it.")

    if users:
        st.divider()
        st.subheader("Enrolled voices")
        for user in users:
            cols = st.columns([5, 2])
            try:
                info = lock.profile(user)
                cols[0].write(f"**{info.display_name}** · enrolled {info.created} · "
                              f"{len(info.embeddings)} takes")
            except Exception as exc:
                cols[0].write(f"**{user}** · could not load ({exc})")
            if cols[1].button("Delete", key=f"delete_{user}"):
                speaker.delete_user(user)
                reset_unlock()
                st.rerun()


# =============================================================== TEST CLIPS
with tab_trials:
    st.subheader("Record the test set")
    if not active_user:
        st.info("Enroll first, then come back to record test clips.")
    else:
        profile = lock.profile(active_user)
        st.write("The evaluation needs recordings of each kind of attempt. Aim for at least "
                 "10 owner clips and 10 impostor clips; more people is better than more takes.")
        kind = st.selectbox("Kind of attempt", list(TRIAL_TYPES),
                            format_func=lambda t: f"{TRIAL_TYPES[t][0]}  (should {TRIAL_TYPES[t][1]})")
        is_owner = kind.startswith("genuine") or kind == "replay"
        who = profile.display_name if is_owner else st.text_input(
            "Who is speaking? (first name)", key="trial_speaker")
        existing = [t for t in list_trials() if t.type == kind]
        trial_round = st.session_state.get("trial_round", 0)

        trial_challenge = None
        if kind.endswith("wrong"):
            to_say = config.WRONG_PHRASES[len(existing) % len(config.WRONG_PHRASES)]
        elif kind == "genuine_challenge":
            pending = st.session_state.setdefault("trial_challenge", phrase.new_challenge())
            trial_challenge = pending
            to_say = f"{profile.passphrase} ... {' '.join(pending)}"
        else:
            to_say = profile.passphrase
        if kind == "replay":
            st.info("Play a recording of the owner saying the passphrase (for example from a phone) "
                    "into the microphone while recording here.")
        else:
            st.markdown(f"Say: **“{to_say}”**")

        trial_audio = st.audio_input("Record the clip", key=f"trial_mic_{trial_round}")
        extra_files = st.file_uploader(
            "Or add recordings people sent you (voice notes work)", accept_multiple_files=True,
            type=["wav", "flac", "ogg", "mp3", "m4a", "opus", "webm"], key=f"trial_files_{trial_round}")
        incoming = ([trial_audio] if trial_audio is not None else []) + list(extra_files or [])
        if incoming and st.button(f"Add {len(incoming)} clip(s) to the test set", type="primary"):
            if not str(who).strip():
                st.error("Enter the speaker's name first.")
            else:
                added, messages = 0, []
                for item in incoming:
                    try:
                        clip, issue = audio.prepare(item)
                    except Exception as exc:
                        clip, issue = None, str(exc)
                    if issue:
                        messages.append(f"Skipped {getattr(item, 'name', 'recording')}: {issue}")
                        continue
                    audio.save_wav(next_path(kind, who, trial_challenge), clip)
                    score, heard = lock.score_clip(profile, clip)
                    messages.append(f"Saved. Voice score {score:.2f}, Whisper heard “{heard}”")
                    added += 1
                st.session_state.trial_messages = messages
                st.session_state.trial_round = trial_round + 1
                st.session_state.pop("trial_challenge", None)
                st.rerun()
        for message in st.session_state.pop("trial_messages", []):
            (st.warning if message.startswith("Skipped") else st.success)(message)

        counts = pd.Series([t.type for t in list_trials()]).value_counts() if list_trials() else pd.Series(dtype=int)
        table = pd.DataFrame({
            "Kind of attempt": [TRIAL_TYPES[t][0] for t in TRIAL_TYPES],
            "Should": [TRIAL_TYPES[t][1] for t in TRIAL_TYPES],
            "Clips": [int(counts.get(t, 0)) for t in TRIAL_TYPES],
            "Speakers": [len({x.speaker for x in list_trials() if x.type == t}) for t in TRIAL_TYPES],
        })
        st.dataframe(table, hide_index=True)
        st.caption(f"Clips are saved in {config.TRIALS_DIR}")


# ================================================================== RESULTS
with tab_results:
    st.subheader("Evaluation")
    if not active_user:
        st.info("Enroll and record test clips first.")
    else:
        apply_threshold = st.checkbox(
            "Save the measured threshold as the lock's default", value=False,
            help="Sets the voice threshold to the equal-error-rate point found on your test clips.")
        compare = st.checkbox("Also compare speaker models", value=False,
                              help="Needs the extra models: python scripts/download_models.py --all")
        if st.button("Run the evaluation", type="primary"):
            if not list_trials():
                st.error("No test clips yet. Record some in the Test clips tab.")
            else:
                from eval import evaluate
                with st.spinner("Scoring every test clip ..."):
                    try:
                        outcome = evaluate.run(active_user, apply=apply_threshold, compare=compare,
                                               verbose=False, lock=lock)
                        few = min(outcome.get("n_genuine", 0), outcome.get("n_impostor", 0)) < 5
                        st.session_state.eval_note = (
                            "Fewer than 5 owner or impostor clips with the right passphrase: "
                            "treat the threshold and error rates as rough." if few else "")
                        if apply_threshold:
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Evaluation failed: {exc}")
        if st.session_state.get("eval_note"):
            st.warning(st.session_state.eval_note)
        summary = config.RESULTS_DIR / "summary.md"
        if summary.exists():
            for image in ("unlock_rates.png", "scores_by_type.png", "far_frr_threshold.png", "roc.png"):
                if (config.RESULTS_DIR / image).exists():
                    st.image(str(config.RESULTS_DIR / image))
            st.markdown(summary.read_text(encoding="utf-8"))
            st.caption(f"Files are in {config.RESULTS_DIR}")
        else:
            st.caption("No results yet.")

    st.divider()
    st.subheader("Attempt log")
    attempts = read_attempts()
    if attempts:
        log = pd.DataFrame(attempts)[["time", "user", "unlocked", "speaker_score", "phrase_score", "heard", "reason"]]
        st.dataframe(log.iloc[::-1].head(50), hide_index=True)
        if st.button("Clear the log"):
            config.ATTEMPTS_LOG.unlink(missing_ok=True)
            st.rerun()
    else:
        st.caption("No attempts yet.")
