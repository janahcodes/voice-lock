# Voice Lock benchmark on the Free Spoken Digit Dataset

- Date: 2026-12-11 20:54
- Dataset: Free Spoken Digit Dataset (public, 8 kHz), 6 speakers: george, jackson, lucas, nicolas, theo, yweweler
- Passphrase: the digit code "three one four one five nine", built from single-digit recordings
- Each speaker is the owner once; enrolled with 5 utterances, tested on recordings never used for enrollment
- Factor 1 (who): WeSpeaker ResNet34 (256-d), accept if cosine similarity >= 0.69 (this dataset's EER threshold)
- Factor 2 (what): Whisper base.en, accept if phrase score >= 0.75
- Trials: 1080 (120 genuine, 600 impostor with the right code)

## 1. How often each kind of attempt unlocked

Each cell is unlocked / total. "Voice only" and "Passphrase only" are the two factors on their own; "Both" is the actual lock.

| Attempt | Should | Voice only | Passphrase only | Both (the lock) |
|---|---|---|---|---|
| Owner, right passphrase | unlock | 120/120 (100.0%) | 111/120 (92.5%) | **111/120 (92.5%)** |
| Owner, wrong phrase | stay locked | 46/60 (76.7%) | 0/60 (0.0%) | **0/60 (0.0%)** |
| Impostor, right passphrase | stay locked | 0/600 (0.0%) | 555/600 (92.5%) | **0/600 (0.0%)** |
| Impostor, wrong phrase | stay locked | 0/300 (0.0%) | 0/300 (0.0%) | **0/300 (0.0%)** |

## 2. Error rates of the lock (both factors)

| Metric | Result |
|---|---|
| FRR: owner, right passphrase rejected | 9/120 = 7.5% (95% CI 4.0-13.6%) |
| FAR: owner, wrong phrase accepted | 0/60 = 0.0% (95% CI 0.0-6.0%) |
| FAR: impostor, right passphrase accepted | 0/600 = 0.0% (95% CI 0.0-0.6%) |
| FAR: impostor, wrong phrase accepted | 0/300 = 0.0% (95% CI 0.0-1.3%) |

The 95% confidence interval (Wilson) shows how far the true rate could be from the measured one given the number of recordings.

## 3. Voice factor: choosing the threshold

Scores compared: 120 owner clips vs 600 impostor clips, all saying the right passphrase.

| Quantity | Value |
|---|---|
| Owner scores (mean / lowest) | 0.85 / 0.75 |
| Impostor scores (mean / highest) | 0.38 / 0.63 |
| Equal error rate (EER) | 0.0% |
| Threshold at the EER | 0.69 |
| FAR / FRR at the threshold in use (0.69) | 0.0% / 0.0% |
| Leave-one-out FAR / FRR | 0.0% / 0.0% |

Leave-one-out sets the threshold without the clip being tested, so it is the fairer estimate of how the lock behaves on new recordings.

## 4. Passphrase factor

| Quantity | Value |
|---|---|
| Right phrase: score mean / lowest (n=720) | 0.95 / 0.29 |
| Wrong phrase: score mean / highest (n=360) | 0.39 / 0.57 |
| Equal error rate (EER) | 3.8% |

## 5. Speaker model comparison (voice factor only)

| Model | EER | EER threshold | Owner mean | Impostor mean | ms / clip |
|---|---|---|---|---|---|
| WeSpeaker ResNet34 (256-d) | 0.0% | 0.69 | 0.85 | 0.38 | 49 |
| WeSpeaker CAM++ (512-d) | 0.0% | 0.69 | 0.85 | 0.35 | 36 |
| NVIDIA TitaNet-small (192-d) | 0.0% | 0.64 | 0.88 | 0.36 | 25 |

## 6. Errors made by the lock

| File | Attempt | Error | Voice score | Phrase score | Whisper heard |
|---|---|---|---|---|---|
| owner=george speaker=george correct#6 | genuine_correct | false reject | 0.87 | 0.44 | 1 4 1 5 9 |
| owner=george speaker=george correct#11 | genuine_correct | false reject | 0.78 | 0.40 | 24.59 |
| owner=jackson speaker=jackson correct#14 | genuine_correct | false reject | 0.89 | 0.44 | 1 4 1 5 9 |
| owner=nicolas speaker=nicolas correct#3 | genuine_correct | false reject | 0.79 | 0.44 | 1 4 1 5 9 |
| owner=nicolas speaker=nicolas correct#7 | genuine_correct | false reject | 0.83 | 0.29 | 3 1 call 1 5 9 |
| owner=nicolas speaker=nicolas correct#11 | genuine_correct | false reject | 0.80 | 0.44 | 214159 |
| owner=nicolas speaker=nicolas correct#12 | genuine_correct | false reject | 0.78 | 0.44 | 2 1 4 1 5 9 |
| owner=nicolas speaker=nicolas correct#13 | genuine_correct | false reject | 0.82 | 0.44 | 1 4 1 5 9 |
| owner=nicolas speaker=nicolas correct#14 | genuine_correct | false reject | 0.86 | 0.44 | 2 1 4 1 5 9 |

## Reading these numbers

- Each speaker's enrollment and test recordings come from the same microphone and sessions, which makes speakers easier to tell apart than in everyday use.
- The audio is 8 kHz and the code is joined from digits spoken in isolation, which makes both factors harder than a naturally spoken phrase.
- The speaker threshold is this dataset's own EER threshold; the leave-one-out row shows the error when the threshold is set without the clip being tested.
