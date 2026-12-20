# Hey Cora v2 (2026-12-20)

How `hey_cora.tflite` v2 was built. Run from a clone of OHF-Voice/micro-wake-word with this folder copied in as `hey_cora_v2/`.

| Source | Positives (kept) | Negatives |
|---|---|---|
| Operator recordings (`record_samples.py`), 2/3 train | 81 | 70 + 2 min reading/TV |
| ElevenLabs, 35 voices (20 British), 3 models | 1,702 | 2,869 sound-alikes and sentences |
| Piper libritts_r, length 0.8-1.6 | 15,077 of 20,000 | 16,398 |

Every synthetic clip was Whisper-checked (`filter_gpu.py`): positives must be heard as Hey Cora, negatives must not.
Features: RIR, fma + recorded room noise at -5 to 10 dB SNR. Training: mixednet (unchanged architecture), 30k steps at
1e-3 + 10k at 1e-4, SpecAugment on, plus the stock speech / dinner party / no-speech negatives.

Held-out operator clips (never trained on), sliding window 10:

| | v1 at 0.96 | v2 at 0.86 |
|---|---|---|
| Hey Cora recall | 68% (25/37) | 97% (36/37) |
| Sound-alike / sentence false wakes | 10/35 | 0/35 (max score 0.08) |

Stock test (`tflite_streaming_roc.txt`): 0 false accepts/hour on dinner-party ambient at 0.86.
