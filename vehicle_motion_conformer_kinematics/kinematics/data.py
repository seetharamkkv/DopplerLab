import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

FEATURES = dict(spec_sr=22050, n_fft=2048, hop=512, centered=True,
                transform="log1p_magnitude", padding="constant")
STATE_ORDER = ["x", "vx", "y", "vy"]


def discover(root):
    root = Path(root).expanduser().resolve()
    paths = sorted(p.parent.parent for p in root.rglob("metadata/motion.json"))
    if not paths:
        raise ValueError("No metadata/motion.json files found. Point --data at the generated 5k dataset.")
    for p in paths:
        if not (p/"audio.wav").is_file():
            raise ValueError(f"Missing audio.wav in {p}")
    return paths


def info(path):
    return json.loads((Path(path)/"metadata/motion.json").read_text())


def evaluate_motion(schedule, times):
    """Reconstruct exact analytical state/acceleration, including compact mode."""
    edges = np.asarray(schedule["boundaries_s"], dtype=np.float64)
    acceleration = np.asarray(schedule["acceleration_vectors_mps2"], dtype=np.float64)
    p0 = np.asarray(schedule["initial_position_m"], dtype=np.float64)
    v0 = np.asarray(schedule["initial_velocity_mps"], dtype=np.float64)
    if (edges.ndim != 1 or len(edges) < 2 or acceleration.shape != (len(edges)-1, 2)
            or p0.shape != (2,) or v0.shape != (2,) or np.any(np.diff(edges) <= 0)
            or not all(np.isfinite(a).all() for a in (edges, acceleration, p0, v0))):
        raise ValueError("Invalid analytical motion schedule")
    steps = np.diff(edges)[:, None]
    velocities = np.vstack((v0, v0+np.cumsum(acceleration*steps, axis=0)))
    positions = np.vstack((p0, p0+np.cumsum(velocities[:-1]*steps+.5*acceleration*steps**2, axis=0)))
    t = np.asarray(times, dtype=np.float64)
    clipped = np.clip(t, edges[0], edges[-1])
    i = np.searchsorted(edges[1:-1], clipped, side="right")
    dt = (clipped-edges[i])[..., None]
    v = velocities[i]+acceleration[i]*dt
    p = positions[i]+velocities[i]*dt+.5*acceleration[i]*dt**2
    p += v*(t-clipped)[..., None]
    a = np.where(((t >= edges[0]) & (t <= edges[-1]))[..., None], acceleration[i], 0.)
    return np.stack((p[..., 0], v[..., 0], p[..., 1], v[..., 1]), -1), a


def read_wav(path, sr):
    source_sr, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(audio.dtype).max+1)/2
        audio = (audio.astype(np.float64)-midpoint)/midpoint
    elif np.issubdtype(audio.dtype, np.signedinteger):
        audio = audio.astype(np.float64)/abs(np.iinfo(audio.dtype).min)
    else:
        audio = audio.astype(np.float64)
    if audio.ndim == 2:
        audio = audio.mean(1)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Invalid WAV")
    if source_sr != sr:
        gcd = math.gcd(source_sr, sr)
        audio = resample_poly(audio, sr//gcd, source_sr//gcd)
    return np.asarray(audio, dtype=np.float32)


def features(path, cfg=FEATURES, cache_root=None):
    """WAV -> original log1p magnitude frontend, at dataset frame centers.

    A centered window needs n_fft/(2*sample_rate) seconds of lookahead.
    The causal Conformer is causal relative to these acoustic frames.
    """
    import torch
    wav = Path(path)/"audio.wav" if Path(path).is_dir() else Path(path)
    key = json.dumps(dict(path=str(wav.resolve()), size=wav.stat().st_size,
                          mtime=wav.stat().st_mtime_ns, settings=cfg), sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()
    cache = Path(cache_root)/(digest+".npy") if cache_root else None
    if cache is not None and cache.is_file():
        return np.load(cache, allow_pickle=False)
    audio = torch.from_numpy(read_wav(wav, cfg["spec_sr"]))
    spectrum = torch.stft(audio, n_fft=cfg["n_fft"], hop_length=cfg["hop"],
        window=torch.hann_window(cfg["n_fft"]), center=cfg["centered"],
        pad_mode=cfg["padding"], return_complex=True)
    x = torch.log1p(spectrum.abs()).T.numpy().astype(np.float32)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Training uses one data-reader process. Atomic rename also tolerates a second writer.
        import os
        import tempfile
        with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npy", delete=False) as f:
            temp = Path(f.name)
            np.save(f, x)
        os.replace(temp, cache)
    return x


def load(path, cfg=FEATURES, cache_root=None):
    path = Path(path)
    meta = info(path)
    times = np.load(path/"metadata/frame_times.npy").astype(np.float64)
    state = np.load(path/"metadata/state_frames.npy").astype(np.float64)
    acc = np.load(path/"metadata/accel_frames.npy").astype(np.float64)
    x = features(path, cfg, cache_root)
    expected_times = np.arange(len(x))*cfg["hop"]/cfg["spec_sr"]
    if (times.shape != (len(x),) or not np.allclose(times, expected_times, rtol=0, atol=1e-8)
            or state.shape != (len(x), 4) or acc.shape != (len(x), 2)
            or not np.isfinite(state).all() or not np.isfinite(acc).all()):
        raise ValueError(f"{path}: metadata and frontend frame grids do not align")
    truth, analytical_acc = evaluate_motion(meta["motion"], times)
    if not np.allclose(state, truth, rtol=1e-6, atol=1e-5):
        raise ValueError(f"{path}: frame states disagree with analytical motion")
    if not np.allclose(acc, analytical_acc, rtol=1e-6, atol=1e-5):
        raise ValueError(f"{path}: acceleration labels disagree with analytical motion")
    return dict(x=x, times=times, position=state[:, [0, 2]].astype(np.float32),
                velocity=state[:, [1, 3]].astype(np.float32),
                acceleration=acc.astype(np.float32), p0=state[0, [0, 2]].astype(np.float32))


def partition(paths, root, seed=42):
    """Group by source recording hash before any optimizer updates."""
    root = Path(root).resolve()
    groups = {}
    for p in paths:
        meta = info(p)
        key = meta.get("source_sha256")
        if not key:
            raise ValueError(f"{p}: missing source_sha256 needed for leakage-safe grouping")
        groups.setdefault(key, []).append(p)
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError("Need >=3 distinct source WAV hashes for train/val/test source holdouts.")
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n = max(1, round(.15*len(keys)))
    n = min(n, (len(keys)-1)//2)
    buckets = dict(train=keys[2*n:], val=keys[n:2*n], test=keys[:n])
    return {tag: [str(p.resolve().relative_to(root)) for k in group for p in groups[k]]
            for tag, group in buckets.items()}
