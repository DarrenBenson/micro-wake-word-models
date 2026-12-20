"""Split the operator's recordings: every third clip (and the tail of the long files) is held out for testing only."""
import shutil, wave
from pathlib import Path
SRC = Path.home() / "code/micro-wake-word/personal/hey_cora"
DST = Path(__file__).parent / "personal"
shutil.rmtree(DST, ignore_errors=True)
n = {}
for kind in ["positive", "negative"]:
    for s in sorted(p for p in (SRC / kind).iterdir() if p.is_dir()):
        for f in sorted(s.glob("*.wav")):
            split = "test" if int(f.stem) % 3 == 2 else "train"
            d = DST / split / kind / s.name; d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d / f.name); n[(split, kind)] = n.get((split, kind), 0) + 1
        if (s / "labels.txt").exists():
            for split in ["train", "test"]: shutil.copy2(s / "labels.txt", DST / split / kind / s.name / "labels.txt")
def chop(src, train_s):  # long files: first part train, rest test; cut into 3 s pieces for the negative pool
    with wave.open(str(src)) as w: data = w.readframes(w.getnframes())
    b = 32000; cut = train_s * b
    for split, seg in [("train", data[:cut]), ("test", data[cut:])]:
        d = DST / split / "long" / src.stem; d.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(seg) - 3 * b + 1, 3 * b):
            with wave.open(str(d / f"{i // (3 * b):03d}.wav"), "wb") as o:
                o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(seg[i:i + 3 * b])
        with wave.open(str(DST / split / "long" / f"{src.stem}.wav"), "wb") as o:
            o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(seg)
chop(SRC / "speech/reading.wav", 40); chop(SRC / "ambient/room.wav", 120)
print(n)
