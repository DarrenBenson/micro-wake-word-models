"""Augmented spectrogram features for one Hey Cora v2 source: python gen_features.py <name>."""
import os, sys
from pathlib import Path
import datasets, librosa, soundfile as sf
from mmap_ninja.ragged import RaggedMmap
from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.clips import Clips
from microwakeword.audio.spectrograms import SpectrogramGeneration

# datasets 5 decodes audio only through torchcodec (+ torch). Every clip here is 16 kHz mono WAV, so keep the
# column as plain paths and read with soundfile instead (resampling anything not at 16 kHz).
datasets.Audio = lambda *a, **k: datasets.Value("string")

def _audio_generator(self, split=None, repeat=1):
    clip_list = self.clips if split is None else self.split_clips[split]
    for _ in range(repeat):
        for clip in clip_list:
            x, sr = sf.read(clip["audio"], dtype="float32")
            if x.ndim > 1: x = x.mean(axis=1)
            if sr != 16000: x = librosa.resample(x, orig_sr=sr, target_sr=16000)  # Piper writes 22.05 kHz
            yield self.repeat_clip(x)
Clips.audio_generator = _audio_generator

H = Path(__file__).parent; MWW = H.parent
# name: (input dir, pattern, train repetition, train slide_frames)
SOURCES = {
    "piper_pos":     (H / "samples/piper_pos", "**/*.wav", 1, 5),
    "el_pos":        (H / "samples/el_pos", "*.wav", 3, 5),
    "personal_pos":  (H / "personal/train/positive", "**/*.wav", 40, 5),
    "piper_neg":     (H / "samples/piper_neg", "**/*.wav", 1, 3),
    "el_neg":        (H / "samples/el_neg", "*.wav", 3, 3),
    "personal_neg":  (H / "personal/train/negative", "**/*.wav", 30, 3),
    "personal_long": (H / "personal/train/long", "*/*.wav", 20, 1),
}
name = sys.argv[1]; src, pattern, rep, slide = SOURCES[name]
clips = Clips(input_directory=str(src), file_pattern=pattern, max_clip_duration_s=None, remove_silence=False,
              random_split_seed=10, split_count=0.1)
aug = Augmentation(
    augmentation_duration_s=3.2,
    augmentation_probabilities={"SevenBandParametricEQ": 0.15, "TanhDistortion": 0.1, "PitchShift": 0.15,
                                "BandStopFilter": 0.1, "AddColorNoise": 0.15, "AddBackgroundNoise": 0.75,
                                "Gain": 1.0, "RIR": 0.6},
    impulse_paths=[str(MWW / "mit_rirs")],
    background_paths=[str(MWW / "fma_16k"), str(H / "personal/train/long/room")],
    background_min_snr_db=-5, background_max_snr_db=10,
    min_jitter_s=0.195, max_jitter_s=0.205,
)
out = H / "features" / name
for split, sname, r, s in [("training", "train", rep, slide), ("validation", "validation", 1, slide), ("testing", "test", 1, 1)]:
    d = out / split; d.mkdir(parents=True, exist_ok=True)
    if (d / "wakeword_mmap").exists(): print(name, split, "exists, skipping"); continue
    gen = SpectrogramGeneration(clips=clips, augmenter=aug, slide_frames=s, step_ms=10)
    print(f"{name}: {split} ...", flush=True)
    RaggedMmap.from_generator(out_dir=str(d / "wakeword_mmap"), sample_generator=gen.spectrogram_generator(split=sname, repeat=r),
                              batch_size=100, verbose=False)
print(name, "done", flush=True)
