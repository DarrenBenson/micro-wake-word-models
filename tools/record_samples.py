#!/usr/bin/env python3
"""Hands-free recorder for personal wake word samples (Hey Cora).

Each section is one continuous recording. The script reads the instruction aloud, then beeps at a
steady pace and you say the phrase once after each beep. The beeps double as markers: the take is cut
at them into one clip per phrase, each clip is checked, and any that fail are topped up straight away.

Run in a normal terminal (uses PipeWire's pw-record / pw-play):
    uv run --with numpy --with faster-whisper \
        ~/code/DarrenBenson/micro-wake-word-models/tools/record_samples.py [--only SET] [--device 4K_Stream] [--list-devices]
faster-whisper is optional: when present, each Hey Cora clip is transcribed and refused if it is not Hey Cora.

Output (16 kHz mono 16-bit WAV) under ~/code/micro-wake-word/personal/hey_cora/:
  positive/<set>/NNN.wav   negative/<set>/NNN.wav (+ labels.txt)   speech/reading.wav   ambient/room.wav
  raw/<set>-<time>.wav     every whole take, kept for inspection
Resumable: a rerun records only the clips still missing. Ctrl-C stops at any time.
"""
import argparse, re, signal, subprocess, sys, tempfile, time, wave
from dataclasses import dataclass
from pathlib import Path
import numpy as np

OUT = Path.home() / "code/micro-wake-word/personal/hey_cora"
SR = 16000
BEEP_HZ, BEEP_S = 2000, 0.12        # the marker beep: a pure tone that is easy to find in the recording
OK_HZ, RETRY_HZ = 660, 330

@dataclass
class Section:
    kind: str           # positive | negative
    name: str
    how: str            # instruction, read aloud
    phrases: list       # one per beep
    gap: float = 2.5    # seconds per phrase
    prep: int = 3       # seconds to get into position
    check: bool = False # Whisper-check for "Hey Cora"

HC = "Hey Cora"
POSITIVE = [  # (name, how, count, prep)
    ("desk_normal", "Sitting at the desk, normal voice", 15, 3),
    ("two_metres",  "Stand two to three metres from the webcam, normal voice", 15, 8),
    ("across_room", "Go to the far side of the room or the doorway", 10, 8),
    ("quiet",       "Quietly, as if someone nearby is asleep", 10, 3),
    ("loud",        "Loudly, as if calling from another room", 10, 3),
    ("fast",        "Quickly, run together, heycora", 10, 3),
    ("slow",        "Slowly, tired or drawn out", 10, 3),
    ("question",    "As a question, Hey Cora?", 10, 3),
    ("facing_away", "Turn and face away from the computer", 10, 6),
    ("with_media",  "Put music or the TV on at normal volume, and leave it on", 10, 12),
    ("moods",       "Mix it up, cheerful, irritated, mumbled, mid-yawn", 10, 3),
]
SOUNDALIKES = [
    "Hey Laura", "Hey Nora", "Hey Dora", "Hey Clara", "Hey Kara", "Hey Tara", "Hey Lorna",
    "Hey Cory", "Hey core", "Hey cola", "Hey coral", "Cora", "Hey Google", "Alexa", "Hey Siri",
    "Hey Jarvis", "Okay Nabu", "A quarter", "Corner", "Decorate", "Aurora", "Pandora", "Andorra",
    "Theodora", "Hey, come here", "Hey, are you okay?", "Hey there", "Hey Mum", "Hey Joe", "Hey, hold on",
]
SENTENCES = [
    "Have you seen the score for the match?", "The coral reef was stunning.",
    "Put it in the corner by the door.", "It's a quarter past four.",
    "Laura said she'd ring later.", "Hey, can you pass me the remote?",
    "Okay, that's enough for today.", "Turn the cooker off before you go out.",
    "We're decorating the hall this weekend.", "Cora isn't here at the moment.",
    "I'll order a Coke and a pizza.", "Hey, what time is it?",
    "The chorus of that song is brilliant.", "Close the door, it's cold.", "Hey, look at that!",
]

def sections():
    s = [Section("positive", n, how, [HC] * c, prep=p, check=True) for n, how, c, p in POSITIVE]
    s.append(Section("negative", "soundalikes", "Turn the TV off. Read each phrase on screen after its beep, normally. "
                     "Some sound like Hey Cora, that is the point", [w for w in SOUNDALIKES for _ in range(3)], gap=3.0))
    s.append(Section("negative", "sentences", "Read each sentence on screen after its beep",
                     SENTENCES, gap=5.0))
    return s

TMP = Path(tempfile.mkdtemp(prefix="wakerec-"))
TARGET = None
CHECKER = None
COR = re.compile(r"(c|k|qu)or+a", re.I)

def load(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768

def save(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())

def play(hz, dur=BEEP_S):
    f = TMP / f"tone{hz}.wav"
    if not f.exists():
        t = np.arange(int(SR * dur)) / SR
        save(f, 0.3 * np.minimum(1, np.minimum(t, dur - t) / 0.01) * np.sin(2 * np.pi * hz * t))
    subprocess.run(["pw-play", str(f)], check=False)

def say(text):
    try: subprocess.run(["spd-say", "-w", text], check=False, stderr=subprocess.DEVNULL)
    except FileNotFoundError: pass

def countdown(n):
    for i in range(n, 0, -1): print(f"  starting in {i} ", end="\r", flush=True); time.sleep(1)
    print(" " * 24, end="\r")

def sources():
    out = subprocess.run(["pw-cli", "ls", "Node"], capture_output=True, text=True).stdout
    return re.findall(r'node.name = "(alsa_input[^"]+)"', out)

def start_rec(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(["pw-record", "--target", TARGET, "--rate", str(SR), "--channels", "1",
                             "--format", "s16", str(path)], stderr=subprocess.DEVNULL)

def stop_rec(p):
    p.send_signal(signal.SIGINT); p.wait(timeout=5)

def record_take(phrases, gap, path):
    """One continuous take with a beep per phrase. Returns (audio, beep onsets in s, found_in_audio)."""
    p = start_rec(path)
    t0 = time.monotonic(); lead = 0.8; marks = []
    for i, ph in enumerate(phrases):
        while time.monotonic() < t0 + lead + i * gap: time.sleep(0.005)
        print(f"  [{i + 1}/{len(phrases)}]  {ph}", flush=True)
        marks.append(time.monotonic() - t0); play(BEEP_HZ)
    while time.monotonic() < t0 + lead + len(phrases) * gap: time.sleep(0.005)
    wall = time.monotonic() - t0; stop_rec(p)
    audio = load(path)
    lag = min(max(wall - len(audio) / SR, 0), 1.0)   # recorder start-up delay
    marks = [m - lag for m in marks]
    found = find_beeps(audio)
    if len(found) == len(marks) and all(abs(f - m) < 0.5 for f, m in zip(found, marks)):
        return audio, found, True
    return audio, marks, False

def find_beeps(x):
    """Onsets of the marker tone: frames whose energy sits almost all at BEEP_HZ."""
    f = int(0.01 * SR); n = len(x) // f
    if n < 4: return []
    spec = np.abs(np.fft.rfft(x[: n * f].reshape(n, f) * np.hanning(f), axis=1)) ** 2
    freqs = np.fft.rfftfreq(f, 1 / SR)
    tot = spec.sum(1) + 1e-12
    ratio = spec[:, (freqs > BEEP_HZ - 150) & (freqs < BEEP_HZ + 150)].sum(1) / tot
    hit = (ratio > 0.6) & (tot > np.percentile(tot, 30) * 8)
    out = []
    for i in range(n - 3):
        if hit[i:i + 4].all() and (not out or i * 0.01 - out[-1] > 0.6):
            out.append(i * 0.01)
    return out

def frame_rms(x):
    f = int(0.02 * SR); n = len(x) // f
    return np.sqrt((x[: n * f].reshape(n, f) ** 2).mean(axis=1) + 1e-12) if n else np.zeros(1)

def trim(x, pad=0.2):
    rms = frame_rms(x); f = int(0.02 * SR)
    on = np.where(rms > max(np.percentile(rms, 20) * 4, 0.01))[0]
    if len(on) == 0: return None
    return x[max(0, on[0] * f - int(pad * SR)): min(len(x), (on[-1] + 1) * f + int(pad * SR))]

def cut(audio, marks, found, gap):
    clips = []
    for i, m in enumerate(marks):
        s = m + (BEEP_S + 0.05 if found else 0.3)
        e = marks[i + 1] - 0.02 if i + 1 < len(marks) else m + gap
        clips.append(audio[int(s * SR): int(e * SR)])
    return clips

def judge(seg, check, max_len):
    if len(seg) < 0.3 * SR: return None, "nothing heard"
    rms = frame_rms(seg)
    if rms[-4:].max() > max(np.percentile(rms, 20) * 4, 0.02): return None, "still speaking at the next beep"
    x = trim(seg)
    if x is None or np.abs(x).max() < 0.02: return None, "nothing heard"
    if np.abs(x).max() > 0.98: return None, "clipped, too loud or too close"
    if not 0.4 <= len(x) / SR <= max_len: return None, f"odd length {len(x) / SR:.1f}s"
    if check and CHECKER is not None:
        segs, _ = CHECKER.transcribe(x, language="en", beam_size=3)
        t = " ".join(s.text.strip() for s in segs)
        if not COR.search(t): return None, f"heard {t!r}"
    return x, "ok"

def do_section(sec):
    folder = OUT / sec.kind / sec.name
    if sec.kind == "negative":
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "labels.txt").write_text("".join(f"{i:03d}\t{p}\n" for i, p in enumerate(sec.phrases)))
    for attempt in range(3):
        todo = [i for i in range(len(sec.phrases)) if not (folder / f"{i:03d}.wav").exists()]
        if not todo: return
        n = len(todo)
        if attempt == 0:
            what = f"say {HC} {n} times, once after each beep" if sec.kind == "positive" else ""
            msg = f"{sec.how}. {what}".strip(". ") if what else sec.how
        else:
            msg = f"{n} more, same as before"
        print(f"\n=== {sec.name}: {msg}")
        say(msg); countdown(sec.prep if attempt == 0 else 2)
        raw = OUT / "raw" / f"{sec.name}-{time.strftime('%H%M%S')}.wav"
        audio, marks, found = record_take([sec.phrases[i] for i in todo], sec.gap, raw)
        kept = 0
        for i, seg in zip(todo, cut(audio, marks, found, sec.gap)):
            x, why = judge(seg, sec.check, sec.gap - 0.2)
            if x is not None: save(folder / f"{i:03d}.wav", x); kept += 1
            else: print(f"  #{todo.index(i) + 1}: {why}")
        print(f"  kept {kept}/{n}" + ("" if found else "  (beeps not heard by the mic; cut by timing)"))
        play(OK_HZ if kept == n else RETRY_HZ, 0.25)
    print("  moving on; a rerun will pick up any still missing")

def do_long(rel, secs, msg, prep):
    p = OUT / rel
    if p.exists(): return
    print(f"\n=== {msg}"); say(msg); countdown(prep)
    play(BEEP_HZ); r = start_rec(TMP / "long.wav"); time.sleep(secs); stop_rec(r); play(OK_HZ, 0.25)
    save(p, load(TMP / "long.wav")); print(f"  saved {p}")

def main():
    global TARGET, CHECKER
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="4K_Stream", help="part of the PipeWire mic name (default: the BRIO)")
    ap.add_argument("--only", help="record just this set, e.g. desk_normal")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()
    if a.list_devices: print("\n".join(sources())); return
    TARGET = next((n for n in sources() if a.device.lower() in n.lower()), None)
    if TARGET is None: sys.exit(f"No microphone matching {a.device!r}; try --list-devices")
    try:
        from faster_whisper import WhisperModel
        CHECKER = WhisperModel("base.en", device="cpu", compute_type="int8")
        print("Live check on: each Hey Cora clip is transcribed.")
    except Exception:
        print("Live check off (run with: uv run --with numpy --with faster-whisper ...).")
    todo = [s for s in sections() if not a.only or s.name == a.only]
    print(f"Mic: {TARGET}\nSaving to: {OUT}\nSections: {', '.join(s.name for s in todo)}")
    input("\nPress Enter once to begin. After that it runs by itself: listen, wait for each beep, speak.\n"
          "Ctrl-C stops at any time; rerun to carry on. ")
    for s in todo: do_section(s)
    if not a.only:
        do_long("speech/reading.wav", 60, "Read anything aloud, a book or the news, for one minute, starting at the beep", 5)
        do_long("ambient/room.wav", 180, "Put the TV or music on, then say nothing for three minutes, starting at the beep", 12)
    say("All done, thank you"); print("\nAll done. Thank you!")

if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: print("\nStopped. Rerun to carry on where you left off.")
