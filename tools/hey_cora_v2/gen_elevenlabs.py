"""Generate Hey Cora v2 samples with every voice on the ElevenLabs account. Resumable; stops at a credit budget."""
import glob, json, random, sys, threading, time, urllib.error, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from phrases import POSITIVE, SOUNDALIKES, SENTENCES
sys.path[:0] = [p.rsplit("/", 1)[0] for p in glob.glob("/home/darren/code/DarrenBenson/homelab/utilities/**/homelab_secrets.py", recursive=True)]
from homelab_secrets import load_secret

KEY = load_secret("ELEVEN_LABS_API_KEY")
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 60000   # credits to spend in this run, at most
OUT = Path(__file__).parent / "samples"
MODELS = [("eleven_flash_v2_5", 0.5), ("eleven_turbo_v2_5", 0.5), ("eleven_multilingual_v2", 1.0)]
POS_PER_VOICE = 50
rng = random.Random(20261220)

def api(path, body=None):
    req = urllib.request.Request("https://api.elevenlabs.io" + path, data=json.dumps(body).encode() if body else None,
                                 headers={"xi-api-key": KEY, "Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=60)

voices = [v["voice_id"] for v in json.load(api("/v2/voices?page_size=100"))["voices"]]
jobs = []
for vi, v in enumerate(voices):
    for k in range(POS_PER_VOICE):
        jobs.append(("el_pos", f"{vi:02d}_{k:03d}", v, POSITIVE[k % len(POSITIVE)]))
    for k, t in enumerate(SOUNDALIKES):
        jobs.append(("el_neg", f"{vi:02d}_s{k:03d}", v, t))
    for k, t in enumerate(SENTENCES):
        if (k + vi) % 2 == 0:  # half the sentences per voice, rotating
            jobs.append(("el_neg", f"{vi:02d}_t{k:03d}", v, t))
rng.shuffle(jobs)
plan = [(j, rng.choice(MODELS)) for j in jobs]
lock = threading.Lock(); spent = [0.0]; done = [0]; fail = [0]

def trim(x):
    f = 160; n = len(x) // f
    if n == 0: return x
    rms = np.sqrt((x[: n * f].astype(np.float32).reshape(n, f) ** 2).mean(1))
    on = np.flatnonzero(rms > max(rms.max() * 0.03, 30))
    return x[max(0, on[0] * f - 1600): (on[-1] + 1) * f + 1600] if len(on) else x

def run(item):
    (kind, name, voice, text), (model, factor) = item
    path = OUT / kind / f"{name}.wav"
    if path.exists(): return
    cost = len(text) * factor
    with lock:
        if spent[0] + cost > BUDGET: return
        spent[0] += cost
    body = {"text": text, "model_id": model, "seed": rng.randrange(1 << 31),
            "voice_settings": {"stability": round(rng.uniform(0.25, 0.85), 2), "similarity_boost": 0.75,
                               "style": round(rng.choice([0, 0, 0.2, 0.4]), 2), "speed": round(rng.uniform(0.8, 1.15), 2)}}
    for attempt in range(5):
        try:
            pcm = api(f"/v1/text-to-speech/{voice}?output_format=pcm_16000", body).read(); break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503): time.sleep(2 ** attempt); continue
            with lock: fail[0] += 1
            print("fail", e.code, model, text, e.read()[:200]); return
        except Exception as e:
            time.sleep(2 ** attempt)
    else:
        with lock: fail[0] += 1
        return
    x = trim(np.frombuffer(pcm, dtype=np.int16))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())
    with lock:
        done[0] += 1
        if done[0] % 250 == 0: print(f"{done[0]} clips, ~{spent[0]:.0f} credits", flush=True)

print(f"{len(voices)} voices, {len(plan)} jobs, budget {BUDGET}")
with ThreadPoolExecutor(4) as ex: list(ex.map(run, plan))
print(f"done {done[0]} new clips, ~{spent[0]:.0f} credits, {fail[0]} failures")
