"""Piper (libritts_r, ~900 US speakers blended) samples for Hey Cora v2. Resumable per phrase."""
import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from phrases import SOUNDALIKES, SENTENCES
P = Path.home() / "code/piper-sample-generator"; OUT = Path(__file__).parent / "samples"
JOBS = [("piper_pos/a", "hey cora", 8000), ("piper_pos/b", "hey, cora", 4000), ("piper_pos/c", "hey cora?", 4000),
        ("piper_pos/d", "hey cora!", 4000)]
JOBS += [(f"piper_neg/s{i:03d}", t.lower(), 200) for i, t in enumerate(SOUNDALIKES)]
JOBS += [(f"piper_neg/t{i:03d}", t.lower(), 100) for i, t in enumerate(SENTENCES)]
for sub, text, n in JOBS:
    d = OUT / sub
    if d.exists() and len(list(d.glob("*.wav"))) >= n: continue
    print(f"{sub}: {text!r} x{n}", flush=True)
    subprocess.run([str(P / ".venv/bin/python"), "-m", "piper_sample_generator", text, "--model",
                    str(P / "models/en_US-libritts_r-medium.pt"), "--max-samples", str(n), "--batch-size", "100",
                    "--length-scales", "0.8", "1.0", "1.2", "1.4", "1.6", "--output-dir", str(d)],
                   check=True, cwd=P, stdout=subprocess.DEVNULL)
print("piper done")
