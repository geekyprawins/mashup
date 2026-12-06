"""Analyze source tracks: tempo, key, loudness, energy and hook candidates.

Writes /tmp/mashup_work/analysis.json, which scripts/build_mashups.py consumes.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import pyloudnorm as pyln

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Krumhansl-Schmuckler key profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def estimate_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=36).mean(axis=1)
    chroma = chroma / (chroma.sum() + 1e-9)
    best = (-2.0, "C", "major", 0)
    for root in range(12):
        for mode, prof in (("major", MAJOR), ("minor", MINOR)):
            p = np.roll(prof, root)
            p = p / p.sum()
            r = float(np.corrcoef(chroma, p)[0, 1])
            if r > best[0]:
                best = (r, NOTES[root], mode, root)
    return {"key": f"{best[1]} {best[2]}", "root": best[3], "mode": best[2], "confidence": round(best[0], 3)}


def hook_segments(y, sr, rms_times, rms, tempo):
    """Find repeated high-energy sections (chorus/hook candidates)."""
    hop = 512
    cens = librosa.feature.chroma_cens(y=y, sr=sr, hop_length=hop)
    n = cens.shape[1]
    # Agglomerative segmentation, ~1 section per 15 s, bounded
    k = int(np.clip(round(librosa.get_duration(y=y, sr=sr) / 18), 4, 14))
    bounds = librosa.segment.agglomerative(cens, k)
    bounds = np.unique(np.concatenate(([0], bounds, [n])))
    fps = sr / hop
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        t0, t1 = a / fps, b / fps
        if t1 - t0 < 4:
            continue
        e0, e1 = int(t0), min(int(t1), len(rms))
        energy = float(np.mean(rms[e0:e1])) if e1 > e0 else 0.0
        vec = cens[:, a:b].mean(axis=1)
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        segs.append({"start": round(float(t0), 2), "end": round(float(t1), 2),
                     "energy": round(energy, 4), "vec": vec})
    # repetition: count neighbours with cosine similarity > .82
    for i, s in enumerate(segs):
        sims = [float(s["vec"] @ o["vec"]) for j, o in enumerate(segs) if j != i]
        s["repetition"] = int(sum(v > 0.82 for v in sims))
    scored = []
    for s in segs:
        dur = min(s["end"] - s["start"], 24)
        score = s["energy"] * (1 + 0.35 * s["repetition"]) * (dur / 24)
        scored.append({"start": s["start"], "end": s["end"],
                       "energy": s["energy"], "repetition": s["repetition"],
                       "score": round(float(score), 4)})
    scored.sort(key=lambda x: -x["score"])
    for s in segs:
        del s["vec"]
    return scored[:6], segs


def decode(path):
    """Decode to a cached mono WAV via ffmpeg (soundfile's mp3 path is flaky)."""
    import hashlib
    import subprocess

    cache = "/tmp/mashup_work/cache"
    os.makedirs(cache, exist_ok=True)
    key = hashlib.md5(path.encode()).hexdigest()[:10]
    wav = os.path.join(cache, key + ".wav")
    if not os.path.exists(wav):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path,
                        "-ac", "1", "-ar", "22050", wav], check=True)
    return wav


def analyze(path):
    name = os.path.basename(path)
    try:
        y, sr = librosa.load(decode(path), sr=22050, mono=True)
        duration = len(y) / sr
        meter = pyln.Meter(sr)
        loudness = float(meter.integrated_loudness(y))

        y_h, y_p = librosa.effects.hpss(y)
        tempo, beats = librosa.beat.beat_track(y=y_p, sr=sr, units="time")
        tempo = float(np.atleast_1d(tempo)[0])

        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
        # resample envelope to 1 Hz for compactness
        grid = np.arange(0, duration, 1.0)
        env = np.interp(grid, rms_times, rms)

        key = estimate_key(y_h, sr)
        hooks, segs = hook_segments(y_h, sr, rms_times, env, tempo)

        return {
            "file": name, "duration": round(duration, 2), "sr": sr,
            "loudness_lufs": round(loudness, 2), "tempo": round(tempo, 1),
            "beat_count": int(len(beats)), "key": key,
            "beats": [round(float(b), 3) for b in beats],
            "energy_mean": round(float(np.mean(env)), 4),
            "energy_p90": round(float(np.percentile(env, 90)), 4),
            "hooks": hooks, "sections": segs,
        }
    except Exception as e:  # keep batch running
        return {"file": name, "error": repr(e)}


def main():
    files = sorted(f for f in os.listdir(ROOT) if f.lower().endswith(".mp3"))
    # The long jukebox is the reference mix, not a source track.
    paths = [os.path.join(ROOT, f) for f in files
             if os.path.getsize(os.path.join(ROOT, f)) < 20_000_000]
    out = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(analyze, paths):
            key = res["key"]["key"] if "key" in res else res.get("error")
            print(res.get("file"), res.get("tempo"), key, flush=True)
            out[res["file"]] = res
            with open("/tmp/mashup_work/analysis.json", "w") as fh:
                json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
