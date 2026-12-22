# Voice Lock

A lock that opens only when the **right person** says the **right passphrase**.

| Factor | Question | Model | Passes when |
|---|---|---|---|
| 1. Voice | Who is speaking? | Speaker-embedding network (WeSpeaker ResNet34, trained on VoxCeleb) | cosine similarity to the owner's voiceprint is above a threshold |
| 2. Passphrase | What was said? | Whisper base.en speech recognition | the transcript matches the passphrase |

Either factor alone is weak. A voice match alone opens for the owner saying
anything; a passphrase alone opens for anyone who overheard it. The lock needs
both, and the evaluation measures how much that helps.

Everything runs locally on the CPU. No GPU, no PyTorch, no account or API key.

## Results

On a public benchmark ([Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset),
6 speakers, 1,080 trials, passphrase "three one four one five nine"):

| Attempt | The lock should | What happened |
|---|---|---|
| Someone else, right passphrase | stay locked | **0 / 600 opened** |
| Someone else, wrong phrase | stay locked | 0 / 300 opened |
| Owner, wrong phrase | stay locked | 0 / 60 opened |
| Owner, right passphrase | unlock | 111 / 120 opened (7.5% locked out) |

The voice check alone already tells the six speakers apart perfectly (equal
error rate 0%). The passphrase check alone lets in 555 of the 600 impostors who
know the code. Together, nobody else gets in. Full report:
[results/fsdd/summary.md](results/fsdd/summary.md).

### Why the owner is sometimes locked out

The voice check accepted the owner all 120 times. Every lockout came from the
passphrase check, and almost all of them came from the first digit. Whisper
either dropped "three" (it wrote "1 4 1 5 9") or heard it as "2" or "B".

I tested three explanations before changing anything:

| Idea | Test | Result |
|---|---|---|
| The clips start too abruptly, so Whisper skips the first word | add 0.2 / 0.4 / 0.6 s of silence before the audio | no help: 111 → 110 → 109 / 120. "Three" became "B" or "2" instead of disappearing |
| Whisper hears this owner's "three" the same wrong way every time, so learn it from their 5 enrollment takes | also accept transcripts heard during enrollment | no help: enrollment was heard correctly. And one noisy enrollment transcript let wrong codes through 9 times, so the idea was dropped |
| The app's silence trimming cuts off the soft "th" | compare raw and trimmed recordings | not the cause: the dataset's recordings are already cut tight, and one speaker's "three" lasts 0.2 s. Played alone, Whisper base recognises only about 1 in 4 of them, trimmed or not |

So the 7.5% mostly reflects this benchmark, which joins very short 8 kHz
digits spoken one at a time, rather than a bug in the lock. A naturally spoken
phrase at 16 kHz gives Whisper far more to go on. The phrase check stays
strict on purpose: a code with one wrong digit is a wrong code, and a test
(`test_digit_codes_use_what_whisper_really_wrote`) keeps it that way. The
remaining lever is a larger speech model (`small.en`, see below).

## Quick start

**Windows:** double-click `setup.bat` (one time, downloads about 235 MB of
models), then `run.bat`.

**macOS / Linux:** `sh setup.sh`, then `sh run.sh`.

The app opens at http://localhost:8501. Use it on the computer that runs it:
browsers only allow the microphone on `localhost`.

Then, in the app:

1. **Enroll**: type your name and passphrase, record five takes.
2. **Unlock**: record an attempt. The screen shows both factors and why the
   lock opened or stayed shut.
3. **Test clips**: record the trials for the evaluation (you, friends, wrong
   phrases, a replayed recording). Friends can also send voice notes to upload.
4. **Results**: run the evaluation and read the tables and plots.

Enroll on the microphone and in the kind of room you will demo in. A voiceprint
made on one microphone scores lower on a different one.

## How it works

```
recording
   -> audio.prepare()      mono, 16 kHz, trim silence, check quality, normalise level
   -> speaker.embed()      256-number voice embedding      -> cosine vs voiceprint -> factor 1
   -> phrase.transcribe()  Whisper transcript              -> fuzzy match          -> factor 2
   -> lock.decide()        unlocked = factor 1 AND factor 2
```

- **Enrollment** averages the embeddings of five takes into one voiceprint.
  Each take is transcribed first and rejected if it is not the passphrase, and
  a take that disagrees with the others is flagged.
- **Voice score** is the cosine similarity between the attempt's embedding and
  the voiceprint (1 = identical direction, 0 = unrelated).
- **Phrase score** compares the transcript to the passphrase with spaces
  removed, so small recognition slips ("opens esame") still pass. Every
  passphrase word must also appear somewhere in the transcript, so changing
  one word ("close sesame ...") fails. Whisper is never told the passphrase.
- **Challenge mode** (sidebar switch) adds two random words to say after the
  passphrase. A recording of the owner made earlier cannot contain them, which
  defeats the replay attack that two fixed factors cannot stop.

## Project layout

```
app.py                  the lock screen (Streamlit)
run.py                  starts the app and opens the browser
src/
  config.py             paths, passphrase defaults, thresholds, model list
  audio.py              reading, resampling, trimming, quality checks, recording
  speaker.py            factor 1: embeddings, enrollment, voiceprints
  phrase.py             factor 2: Whisper, phrase matching, challenge words
  lock.py               combines both factors, logs every attempt
  models.py             model file locations and downloads
eval/
  trials.py             the kinds of test recordings and where they live
  collect.py            record or import test clips from the command line
  evaluate.py           FAR / FRR / EER, tables, summary.md
  plots.py              the four figures
  metrics.py            error rates, EER, confidence intervals
  benchmark_fsdd.py     the same evaluation on a public dataset
scripts/
  bootstrap.py          one-time setup (called by setup.bat / setup.sh)
  download_models.py    fetches the model files
  selftest.py           checks the installation without a microphone
tests/test_logic.py     fast tests of matching, metrics and audio clean-up
data/                   your enrollment, test clips, settings (created on use)
results/                evaluation output (created on use)
```

## Evaluation

Record test clips of each kind (in the app, or with `eval/collect.py`):

| Folder in `data/trials/` | Who and what | The lock should |
|---|---|---|
| `genuine_correct` | owner, right passphrase | unlock |
| `genuine_wrong` | owner, wrong phrase | stay locked |
| `impostor_correct` | someone else, right passphrase | stay locked |
| `impostor_wrong` | someone else, wrong phrase | stay locked |
| `replay` | a recording of the owner played into the mic | stay locked |
| `genuine_challenge` | owner, passphrase + challenge words | unlock |

Aim for at least 10 `genuine_correct` and 10 `impostor_correct` clips, from as
many different people as you can get. Then:

```
python -m eval.evaluate              # tables + plots in results/
python -m eval.evaluate --apply      # also save the measured threshold
python -m eval.evaluate --compare    # also compare speaker models
                                     # (first: python scripts/download_models.py --all)
python -m eval.benchmark_fsdd        # same analysis on a public dataset, 1,080 trials
```

(Use `.venv\Scripts\python` on Windows or `.venv/bin/python` on macOS/Linux, or
press the button in the Results tab.)

`results/summary.md` contains:

- how often each kind of attempt unlocked with the voice factor alone, the
  passphrase factor alone, and both together
- FAR and FRR of the lock with 95% confidence intervals
- the equal error rate (EER) of the voice factor, the threshold at that point,
  and a leave-one-out estimate that does not reuse the test clips to set it
- the replay attack result with and without challenge mode
- every clip the lock got wrong, with what Whisper heard

Figures: `unlock_rates.png`, `scores_by_type.png`, `far_frr_threshold.png`,
`roc.png`.

## Command reference

```
python scripts/selftest.py                          check the installation
python tests/test_logic.py                          run the logic tests
python -m eval.collect --type genuine_correct --n 10
python -m eval.collect --type impostor_correct --speaker ali --n 5
python -m eval.collect --type impostor_correct --speaker sara --import notes/*.m4a
```

Settings live in `src/config.py`. Thresholds saved from the app or by
`--apply` go to `data/settings.json`.

If Whisper keeps mishearing your passphrase, download the larger model with
`python scripts/download_models.py --whisper small.en` (636 MB) and pick it
under Models in the app's sidebar. It is roughly four times slower and more
accurate with accents. `tiny.en` is the faster, less accurate option.

## Known limits

- **Replay**: a good recording of the owner saying the passphrase passes both
  fixed factors. Challenge mode is the countermeasure here; real products add
  liveness detection.
- **Voice cloning**: not tested. A cloned voice could defeat factor 1, and
  with challenge mode off, factor 2 as well.
- **Speech recognition slips** cause most false rejects. Passphrases made of
  everyday words are transcribed more reliably than rare ones.
- **Microphone and room changes** lower the owner's voice score. Enroll where
  you will use the lock, or re-run the evaluation and re-apply the threshold.
- **Small test sets** give wide confidence intervals; the report shows them.

## Models and data

- Speaker models: WeSpeaker ResNet34 and CAM++, NVIDIA TitaNet-small, all
  trained on VoxCeleb, in ONNX format.
- Speech recognition: OpenAI Whisper base.en, ONNX export.
- Both run through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), which
  also hosts the model files used here.
- Public benchmark: [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset).
