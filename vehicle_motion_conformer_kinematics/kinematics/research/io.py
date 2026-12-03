"""Append-only experiment ledger, atomic artifacts, fingerprints, and split checks."""
import datetime
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    os.replace(temp, path)


def split_hash(split):
    return hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()


def append_event(name, status, **fields):
    record = dict(name=name, status=status,
                  timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), **fields)
    path = Path('runs/drift_ablation_manifest.jsonl')
    path.parent.mkdir(parents=True, exist_ok=True)
    # One append per event, flushed. Concurrent local processes use advisory file lock.
    import fcntl
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(record, sort_keys=True, allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())
    with Path('runs/DRIFT_ABLATION_LOG.md').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write('\n### '+name+' | '+status+' | '+record['timestamp']+'\n\n')
        f.write('```json\n'+json.dumps(fields, indent=2, allow_nan=False)+'\n```\n')


def provenance():
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    paths = list(Path('kinematics/research').glob('*.py'))
    paths += [Path(p) for p in ('config.py','model.py','kinematics/model.py','kinematics/run.py','kinematics/objective.py','kinematics/data.py')]
    sources = {str(p): sha256(p) for p in sorted(paths) if p.is_file()}
    import torch, scipy
    return dict(git_commit=commit, python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, scipy=scipy.__version__, source_hashes=sources)


def validate_split(checkpoint, root):
    from ..data import info
    split = checkpoint['split']
    if set(split) != {'train', 'val', 'test'} or any(not split[k] for k in split):
        raise ValueError('Expected nonempty train/val/test checkpoint split')
    seen, groups = set(), {}
    for tag, paths in split.items():
        hashes = set()
        for relative in paths:
            path = (root/relative).resolve()
            if not path.is_relative_to(root.resolve()) or path in seen:
                raise ValueError('Invalid or duplicated split path')
            seen.add(path)
            key = info(path).get('source_sha256')
            if not key:
                raise ValueError('Missing source hash')
            hashes.add(key)
        groups[tag] = hashes
    for a, b in [('train','val'), ('train','test'), ('val','test')]:
        if groups[a] & groups[b]:
            raise ValueError(f'Source leakage: {a}/{b}')
    return {tag: len(keys) for tag, keys in groups.items()}


def mean_metrics(records):
    if not records:
        raise ValueError('Empty metric set')
    keys = records[0]['metrics']
    return {key: float(np.mean([r['metrics'][key] for r in records])) for key in keys}


def bootstrap_difference(candidate, baseline, iterations=2000, seed=42):
    """Source-group bootstrap with clip-weighted means, matched paths required."""
    a = {r['path']: r for r in candidate}
    b = {r['path']: r for r in baseline}
    if set(a) != set(b):
        raise ValueError('Bootstrap requires identical evaluation clips')
    groups = {}
    for key, record in a.items():
        if record['source_sha256'] != b[key]['source_sha256']:
            raise ValueError('Source mismatch')
        groups.setdefault(record['source_sha256'], []).append(key)
    rng = np.random.default_rng(seed)
    names = sorted(groups)
    result = {}
    for metric in ('ade_m', 'fde_m'):
        diffs = []
        for _ in range(iterations):
            keys = [key for name in rng.choice(names, size=len(names), replace=True) for key in groups[name]]
            diffs.append(np.mean([a[k]['metrics'][metric]-b[k]['metrics'][metric] for k in keys]))
        result[metric] = dict(delta=float(np.mean([a[k]['metrics'][metric]-b[k]['metrics'][metric] for k in a])),
                              ci95=np.percentile(diffs, [2.5,97.5]).tolist())
    return result
