"""Batched GPU Whisper check of synthetic clips. Positives must be heard as Hey Cora; negatives must not.
Rejects move to samples/_rejected (log.tsv records what Whisper heard). Run with the piper venv (torch + CUDA)."""
import re, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
from transformers import AutoProcessor, WhisperForConditionalGeneration
S = Path(__file__).parent / "samples"
HC = re.compile(r"\b(hey|hay|ay|eh|hi)\b\W*(c|k|qu)w?or+a+h?\b|\bheycora", re.I)
MID = "openai/whisper-small.en"
proc = AutoProcessor.from_pretrained(MID)
model = WhisperForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.float16).cuda().eval()
def load(p):
    x, sr = sf.read(str(p), dtype="float32")
    return resample_poly(x, 320, 441).astype(np.float32) if sr == 22050 else x
for g in sys.argv[1:] or ["el_pos", "el_neg", "piper_pos", "piper_neg"]:
    files = sorted((S / g).rglob("*.wav")); pos = g.endswith("_pos"); bad = 0
    for i in range(0, len(files), 64):
        batch = files[i:i + 64]
        feats = proc([load(p) for p in batch], sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = model.generate(feats.to("cuda", torch.float16), max_new_tokens=24)
        for p, t in zip(batch, proc.batch_decode(ids, skip_special_tokens=True)):
            if bool(HC.search(t)) != pos:
                dst = S / "_rejected" / p.relative_to(S); dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(p, dst); bad += 1
                with open(S / "_rejected" / "log.tsv", "a") as f: f.write(f"{p.relative_to(S)}\t{t.strip()}\n")
        if (i // 64) % 50 == 0: print(f"{g}: {i + len(batch)}/{len(files)}, rejected {bad}", flush=True)
    print(f"{g}: kept {len(files) - bad}/{len(files)}", flush=True)
