"""Build beat-matched haldi mashups from the source MP3s.

Run scripts/analyze.py first (it writes /tmp/mashup_work/analysis.json).
Per section the build picks a loud, beat-aligned hook window, time-stretches
it to the mashup BPM with rubberband, loudness-matches it, then assembles the
mix with filter-sweep transitions and masters it to 320 kbps MP3.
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

MASHUPS = [
    {
        "name": "Haldi Dhamaka",
        "bpm": 130,
        "key": "D major",
        "songs": [
            ("Balam Pichkari Remix (Remix By Dj Star,Dj Harsh Bhutani) [xi8nZ9DjYbw].mp3", 52.5, 8),
            ("Nachde Ne Saare [D_DGB6-gYRU].mp3", 98.3, 8),
            ("Amit Trivedi, Sunidhi Chauhan, Swanand Kirkire & Neelambari Kirkire - Navrai Maajhi.mp3", 116.3, 8),
            ("Param Sundari [7Hhg6bXOZnQ].mp3", 137.6, 8),
            ("Sadi Gali [HfaC9nWKrxw].mp3", 48.1, 8),
            ("Show Me The Thumka [4dvPgVeKgbc].mp3", 133.4, 8),
            ("Kissik [49K7xq8tsGs].mp3", 179.0, 8),
            ("Aaj Ki Raat - New Year Mix [aIwu1IhfWhM].mp3", 155.7, 8),
            ("LABH JANJUA, SONU KAKKAR, NEHA KAKKAR & AMIT TRIVEDI - LONDON THUMAKDA.mp3", 154.5, 8),
            ("Daavudi [MATiepxZ1X0].mp3", 131.5, 12),
        ],
    },
    {
        "name": "Haldi Masti",
        "bpm": 120,
        "key": "F major",
        "songs": [
            ("Jalebi Baby [Jk10NSyYTcU].mp3", 146.4, 8),
            ("Param Sundari [7Hhg6bXOZnQ].mp3", 137.6, 8),
            ("Gongoora Thota [LTlzWFsPYI8].mp3", 175.5, 8),
            ("ARJN, KDS, FIFTY4 & Shreya Ghoshal - KALYANI (Remix).mp3", 160.3, 8),
            ("Kaavaali (From _Jailer_) [Vz8hUW0L3QI].mp3", 125.4, 8),
            ("Shararat (From _Dhurandhar_) [Gayw5AQvWcQ].mp3", 167.2, 8),
            ("Kissik [49K7xq8tsGs].mp3", 103.7, 8),
            ("Show Me The Thumka [4dvPgVeKgbc].mp3", 39.7, 12),
        ],
    },
    {
        "name": "Haldi South Beat",
        "bpm": 145,
        "key": "A major",
        "songs": [
            ("Kurchi Madathapetti [hYmBxERujs8].mp3", 161.5, 8),
            ("Tillu Anna DJ Pedithe [VnyjlvHJQiw].mp3", 30.6, 8),
            ("Monica (From _Coolie_) (Tamil) [pgMCk_T5jnU].mp3", 126.4, 8),
            ("ARJN, KDS, FIFTY4 & Shreya Ghoshal - KALYANI (Remix).mp3", 160.3, 8),
            ("Sai Abhyankkar, Shruti Haasan & Vivek - Pavazha Malli (From Think Indie).mp3", 191.5, 8),
            ("Kaavaali (From _Jailer_) [Vz8hUW0L3QI].mp3", 125.4, 8),
            ("Ra Ra Rakkamma [1oTyGkdOl3I].mp3", 150.3, 8),
            ("Shararat (From _Dhurandhar_) [Gayw5AQvWcQ].mp3", 167.2, 8),
            ("Aaj Ki Raat - New Year Mix [aIwu1IhfWhM].mp3", 155.7, 8),
            ("Sukhbir & Ikka - Oh Ho Ho Ho.mp3", 117.6, 12),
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


def pick_window(name, hook, bars, target_bpm):
    meta = ANALYSIS[name]
    mult = beat_multiplier(meta["tempo"], target_bpm)
    beats = extend_beats(meta["beats"], mult)
    times, rms = rms_env(name)
    win = bars * 4
    anchor = int(np.argmin(np.abs(beats - hook)))
    # Search around the detected section boundary for the loudest complete
    # phrase, so the excerpt lands on the chorus drop rather than a build-up.
    best = (None, -1.0)
    for i in range(max(0, anchor - 16), min(anchor + 17, len(beats) - win)):
        j = i + win
        mask = (times >= beats[i]) & (times < beats[j])
        e = float(rms[mask].mean()) if mask.any() else 0.0
        if e > best[1]:
            best = (i, e)
    i = best[0] if best[0] is not None else anchor
    j = min(i + win, len(beats) - 1)
    return beats[i], beats[j], mult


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


def riser(dur):
    n = int(dur * SR)
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, (n, 2))
    hp = noise - one_pole_lp(noise, 400, 9000)
    env = np.linspace(0, 1, n) ** 2
    return hp * env[:, None] * 0.045


def impact(dur=0.35):
    n = int(dur * SR)
    t = np.arange(n) / SR
    freq = 32 + 55 * np.exp(-t * 12)
    sine = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 10)
    rng = np.random.default_rng(11)
    click = rng.normal(0, 1, n) * np.exp(-t * 70) * 0.25
    return ((sine * 0.5 + click)[:, None] * 0.09)


def process_section(name, hook, bars, target_bpm):
    meta = ANALYSIS[name]
    start, end, mult = pick_window(name, hook, bars, target_bpm)
    data, _ = sf.read(stereo_wav(name), dtype="float32", always_2d=True)
    a, b = int(start * SR), int(end * SR)
    cut = data[a:b].copy()
    if len(cut) < SR:
        raise ValueError(f"{name}: cut too short")

    target_dur = bars * 4 * 60.0 / target_bpm
    ratio = target_dur / (len(cut) / SR)

    # Keys are deliberately left untouched: source key estimates are not
    # reliable enough to transpose vocals without artefacts, and hard
    # beat-matched cuts make key changes between songs musically safe.
    shift = 0

    with tempfile.TemporaryDirectory(dir=WORK) as td:
        inp, out = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
        sf.write(inp, cut, SR, subtype="FLOAT")
        run(["rubberband", "-3", "-F", "-q", "-t", f"{ratio:.8f}",
             "-p", str(shift), inp, out])
        seg, _ = sf.read(out, dtype="float32", always_2d=True)

    n = int(round(target_dur * SR))
    if len(seg) >= n:
        seg = seg[:n]
    else:
        seg = np.pad(seg, ((0, n - len(seg)), (0, 0)))

    meter = pyln.Meter(SR)
    lufs = meter.integrated_loudness(seg)
    seg *= 10 ** ((-14.0 - lufs) / 20)
    peak = float(np.abs(seg).max())
    if peak > 0.95:
        seg *= 0.95 / peak
    return {
        "seg": seg, "file": name, "start": start, "end": end,
        "mult": mult, "ratio": ratio, "shift": shift,
        "lufs_in": lufs, "dur": n / SR,
    }


def assemble(parts, bpm):
    total = sum(len(p["seg"]) for p in parts) + int(2.0 * SR)
    buf = np.zeros((total, 2), dtype=np.float32)
    pos = 0
    for i, p in enumerate(parts):
        seg = p["seg"].copy()
        if i > 0:
            n_in = int(0.10 * SR)
            seg[:n_in] *= np.sin(np.linspace(0, np.pi / 2, n_in))[:, None] ** 2
        buf[pos:pos + len(seg)] += seg
        pos += len(seg)

        if i < len(parts) - 1:
            n = min(int(0.22 * SR), pos)
            tail = buf[pos - n:pos]
            faded = one_pole_lp(tail, 14000, 2500)
            faded *= np.cos(np.linspace(0, np.pi / 2, n))[:, None] ** 2
            buf[pos - n:pos] = faded
            r = riser(2 * 60.0 / bpm)
            buf[pos - len(r):pos] += r
            im = impact()
            buf[pos:pos + len(im)] += im[:len(buf) - pos]

    out = buf[:pos]
    n0 = int(0.3 * SR)
    out[:n0] *= np.sin(np.linspace(0, np.pi / 2, n0))[:, None] ** 2
    fade = int(2.5 * SR)
    out[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None] ** 2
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
        print(f"\n=== {m['name']} ({m['bpm']} BPM, {m['key']}) ===", flush=True)
        parts = []
        for name, hook, bars in m["songs"]:
            p = process_section(name, hook, bars, m["bpm"])
            parts.append(p)
            print(f"  {os.path.basename(name)[:44]:44s} {p['start']:6.1f}-{p['end']:6.1f}s "
                  f"x{p['mult']:.1f} stretch={p['ratio']:.3f} shift={p['shift']:+d} "
                  f"{p['lufs_in']:.1f}->-14 LUFS {p['dur']:.1f}s", flush=True)
        mix = assemble(parts, m["bpm"])
        peak = float(np.abs(mix).max())
        wav = os.path.join(WORK, m["name"].replace(" ", "_") + ".wav")
        sf.write(wav, mix, SR, subtype="FLOAT")
        mp3 = os.path.join(OUT_DIR, m["name"].replace(" ", "_") + ".mp3")
        comment = " | ".join(os.path.splitext(os.path.basename(p["file"]))[0] for p in parts)
        master(wav, mp3, m["name"], comment)
        dur = len(mix) / SR
        print(f"  -> {os.path.basename(mp3)}  {dur:.1f}s  pre-master peak {peak:.2f}", flush=True)
        report.append({"name": m["name"], "bpm": m["bpm"], "key": m["key"],
                       "duration": round(dur, 1), "peak": round(peak, 3),
                       "songs": [os.path.basename(p["file"]) for p in parts]})
    json.dump(report, open(os.path.join(WORK, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
