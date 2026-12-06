"""Build long-form haldi mashups from the source MP3s.

Run scripts/analyze.py first (it writes /tmp/mashup_work/analysis.json).

Each song contributes one continuous, downbeat-aligned window of ~2:13-2:15
(the loudest stretch of the track, which contains its main hook and the
surrounding energetic parts). Windows are time-stretched to the mix tempo,
loudness-matched, then joined with two-bar EQ crossfades so no song is cut
abruptly. The finished mix is mastered to a 320 kbps MP3.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

SR = 44100
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "/tmp/mashup_work"
CACHE = os.path.join(WORK, "cache")
OUT_DIR = os.path.join(ROOT, "mashups")
ANALYSIS = json.load(open(os.path.join(WORK, "analysis.json")))

XFADE_BARS = 2          # two-bar blend between songs
SECTION_LUFS = -15.0

MASHUPS = [
    {
        "name": "Haldi Dhamaka Extended",
        "bpm": 130,
        "bars": 72,
        "songs": [
            "Balam Pichkari Remix (Remix By Dj Star,Dj Harsh Bhutani) [xi8nZ9DjYbw].mp3",
            "Nachde Ne Saare [D_DGB6-gYRU].mp3",
            "Amit Trivedi, Sunidhi Chauhan, Swanand Kirkire & Neelambari Kirkire - Navrai Maajhi.mp3",
            "Sadi Gali [HfaC9nWKrxw].mp3",
            "Param Sundari [7Hhg6bXOZnQ].mp3",
            "Show Me The Thumka [4dvPgVeKgbc].mp3",
            "Kissik [49K7xq8tsGs].mp3",
            "Daavudi [MATiepxZ1X0].mp3",
            "Sai Abhyankkar, Shruti Haasan & Vivek - Pavazha Malli (From Think Indie).mp3",
            "Golden Sparrow (From _Jaabilamma Neeku Antha Kopama_) [0B5nR7hwnIc].mp3",
        ],
    },
    {
        "name": "Haldi Rangilo Extended",
        "bpm": 145,
        "bars": 80,
        "songs": [
            "Aaj Ki Raat - New Year Mix [aIwu1IhfWhM].mp3",
            "LABH JANJUA, SONU KAKKAR, NEHA KAKKAR & AMIT TRIVEDI - LONDON THUMAKDA.mp3",
            "Ra Ra Rakkamma [1oTyGkdOl3I].mp3",
            "Sukhbir & Ikka - Oh Ho Ho Ho.mp3",
            "Monica (From _Coolie_) (Tamil) [pgMCk_T5jnU].mp3",
            "ARJN, KDS, FIFTY4 & Shreya Ghoshal - KALYANI (Remix).mp3",
            "Kaavaali (From _Jailer_) [Vz8hUW0L3QI].mp3",
            "Shararat (From _Dhurandhar_) [Gayw5AQvWcQ].mp3",
            "Yeshanagula (From _The Paradise_) (Telugu) [IcLdJ93eP18].mp3",
            "P.N. Lingaraju - Mayadari Maisamma (DJ Remix Song Version 7).mp3",
        ],
    },
]


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stereo_wav(name):
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.md5(name.encode()).hexdigest()[:10]
    wav = os.path.join(CACHE, key + "_44k.wav")
    if not os.path.exists(wav):
        run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(ROOT, name),
             "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", wav])
    return wav


def mono_22k(name):
    key = hashlib.md5(os.path.join(ROOT, name).encode()).hexdigest()[:10]
    return os.path.join(CACHE, key + ".wav")


def beat_multiplier(song_bpm, target_bpm):
    """Pick the tempo octave (0.5x/1x/2x) closest to the target."""
    return float(2 ** np.round(np.log2(target_bpm / song_bpm)))


def extend_beats(beats, mult):
    beats = np.asarray(beats, dtype=float)
    if mult == 2:
        mid = (beats[:-1] + beats[1:]) / 2
        out = np.empty(len(beats) + len(mid))
        out[0::2] = beats
        out[1::2] = mid
        return out
    if mult == 0.5:
        return beats[::2]
    return beats


_RMS = {}


def rms_env(name):
    if name not in _RMS:
        y, sr = librosa.load(mono_22k(name), sr=22050, mono=True)
        rms = librosa.feature.rms(y=y, hop_length=512)[0]
        _RMS[name] = (librosa.frames_to_time(np.arange(len(rms)), sr=sr,
                                             hop_length=512), rms)
    return _RMS[name]


_ONSET = {}


def onset_env(name):
    if name not in _ONSET:
        y, sr = librosa.load(mono_22k(name), sr=22050, mono=True)
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512,
                                           fmax=180, n_mels=64)
        _ONSET[name] = (librosa.times_like(env, sr=sr, hop_length=512), env)
    return _ONSET[name]


def downbeat_indices(name, beats, mult):
    times, env = onset_env(name)
    vals = np.interp(beats, times, env)
    phase = int(np.argmax([vals[p::4].sum() for p in range(4)]))
    if mult == 2:
        # Original beats sit at even indices of the doubled grid.
        idx = [int(np.argmin(np.abs(beats - b))) for b in beats[phase::4]]
        return np.array(sorted({i - (i % 2) for i in idx}), dtype=int)
    return np.arange(phase, len(beats), 4)


def pick_long_window(name, bars, target_bpm):
    meta = ANALYSIS[name]
    mult = beat_multiplier(meta["tempo"], target_bpm)
    beats = extend_beats(meta["beats"], mult)
    times, rms = rms_env(name)
    win = bars * 4
    best = (None, -1.0)
    for i in downbeat_indices(name, beats, mult):
        j = i + win
        if j >= len(beats):
            continue
        mask = (times >= beats[i]) & (times < beats[j])
        v = rms[mask]
        if len(v) < 8:
            continue
        # Reward consistently loud windows, not just a single loud drop.
        score = 0.5 * float(np.mean(v)) + 0.5 * float(np.percentile(v, 25))
        if score > best[1]:
            best = (i, score)
    if best[0] is None:
        raise ValueError(f"{name}: no full {bars}-bar window")
    i = best[0]
    return beats[i], beats[i + win], mult


def one_pole_lp(x, fc_start, fc_end):
    n = x.shape[0]
    fc = np.geomspace(fc_start, fc_end, n)
    alpha = np.exp(-2 * np.pi * fc / SR)
    y = np.empty_like(x)
    state = np.zeros(x.shape[1])
    for i in range(n):
        state = (1 - alpha[i]) * x[i] + alpha[i] * state
        y[i] = state
    return y


def process_section(name, bars, target_bpm):
    start, end, mult = pick_long_window(name, bars, target_bpm)
    data, _ = sf.read(stereo_wav(name), dtype="float32", always_2d=True)
    cut = data[int(start * SR):int(end * SR)].copy()
    if len(cut) < SR:
        raise ValueError(f"{name}: cut too short")

    target_dur = bars * 4 * 60.0 / target_bpm
    ratio = target_dur / (len(cut) / SR)

    with tempfile.TemporaryDirectory(dir=WORK) as td:
        inp, out = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
        sf.write(inp, cut, SR, subtype="FLOAT")
        run(["rubberband", "-3", "-F", "-q", "-t", f"{ratio:.8f}", inp, out])
        seg, _ = sf.read(out, dtype="float32", always_2d=True)

    n = int(round(target_dur * SR))
    if len(seg) >= n:
        seg = seg[:n]
    else:
        seg = np.pad(seg, ((0, n - len(seg)), (0, 0)))

    meter = pyln.Meter(SR)
    lufs = meter.integrated_loudness(seg)
    seg *= 10 ** ((SECTION_LUFS - lufs) / 20)
    peak = float(np.abs(seg).max())
    if peak > 0.9:
        seg *= 0.9 / peak
    return {
        "seg": seg, "file": name, "start": start, "end": end,
        "mult": mult, "ratio": ratio, "lufs_in": lufs, "dur": n / SR,
    }


def assemble(parts, bpm):
    xf = int(round(XFADE_BARS * 4 * 60.0 / bpm * SR))
    total = sum(len(p["seg"]) for p in parts) - (len(parts) - 1) * xf + int(4 * SR)
    buf = np.zeros((total, 2), dtype=np.float32)
    fade_in = np.sin(np.linspace(0, np.pi / 2, xf))[:, None]
    fade_out = np.cos(np.linspace(0, np.pi / 2, xf))[:, None]

    pos = 0
    for i, p in enumerate(parts):
        seg = p["seg"]
        if i == 0:
            buf[pos:pos + len(seg)] += seg
            pos += len(seg)
            continue
        tail = buf[pos - xf:pos].copy()
        head = seg[:xf].copy()
        tail = one_pole_lp(tail, 20000, 500)          # outgoing loses highs
        head = head - one_pole_lp(head, 800, 20)      # incoming gains bass
        buf[pos - xf:pos] = tail * fade_out + head * fade_in
        buf[pos:pos + len(seg) - xf] += seg[xf:]
        pos += len(seg) - xf

    out = buf[:pos]
    n0 = int(0.5 * SR)
    out[:n0] *= np.sin(np.linspace(0, np.pi / 2, n0))[:, None] ** 2
    n1 = int(4.0 * SR)
    out[-n1:] *= np.cos(np.linspace(0, np.pi / 2, n1))[:, None] ** 2

    peak = float(np.abs(out).max())
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def master(wav_in, mp3_out, title, comment):
    pre = ("highpass=f=35,"
           "acompressor=threshold=-16dB:ratio=2.5:attack=8:release=120:makeup=1,")
    base = "loudnorm=I=-9.5:TP=-1.0:LRA=9"
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", wav_in, "-af",
         f"{pre}{base}:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True)
    txt = probe.stderr
    stats = json.loads(txt[txt.rfind("{"):txt.rfind("}") + 1])
    ln = (f"{pre}{base}"
          f":measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}"
          f":measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}"
          f":offset={stats['target_offset']}:linear=true")
    run(["ffmpeg", "-v", "error", "-y", "-i", wav_in, "-af",
         f"{ln},alimiter=limit=0.89:level=false:attack=5:release=80",
         "-c:a", "libmp3lame", "-b:a", "320k", "-ar", "44100",
         "-metadata", f"title={title}", "-metadata", "artist=Haldi Mashup",
         "-metadata", "album=Haldi Function Mixes", "-metadata", "genre=Bollywood Dance",
         "-metadata", f"comment={comment}", mp3_out])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report = []
    only = sys.argv[1].lower() if len(sys.argv) > 1 else None
    for m in MASHUPS:
        if only and only not in m["name"].lower():
            continue
        print(f"\n=== {m['name']} ({m['bpm']} BPM) ===", flush=True)
        parts = []
        for name in m["songs"]:
            p = process_section(name, m["bars"], m["bpm"])
            parts.append(p)
            print(f"  {os.path.basename(name)[:42]:42s} "
                  f"{p['start']:6.1f}-{p['end']:6.1f}s "
                  f"x{p['mult']:.1f} stretch={p['ratio']:.3f} "
                  f"{p['lufs_in']:5.1f}->{SECTION_LUFS:.0f} LUFS "
                  f"{p['dur']:.1f}s", flush=True)
        mix = assemble(parts, m["bpm"])
        wav = os.path.join(WORK, m["name"].replace(" ", "_") + ".wav")
        sf.write(wav, mix, SR, subtype="FLOAT")
        mp3 = os.path.join(OUT_DIR, m["name"].replace(" ", "_") + ".mp3")
        comment = " | ".join(os.path.splitext(os.path.basename(p["file"]))[0] for p in parts)
        master(wav, mp3, m["name"], comment)
        dur = len(mix) / SR
        print(f"  -> {os.path.basename(mp3)}  {dur/60:.1f} min", flush=True)
        report.append({"name": m["name"], "bpm": m["bpm"],
                       "duration_sec": round(dur, 1),
                       "songs": [os.path.basename(p["file"]) for p in parts]})
    json.dump(report, open(os.path.join(WORK, "report_long.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
