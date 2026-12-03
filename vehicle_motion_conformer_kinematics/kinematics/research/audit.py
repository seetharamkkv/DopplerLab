"""Train/validation spline capacity and timing diagnostics; never selects on test."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from .geometry import basis, fit_controls, trajectory_metrics
from .io import append_event, write_json, sha256, split_hash, validate_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--controls', type=int, nargs='+', default=[8,16,32])
    a = p.parse_args()
    if a.output.exists():
        p.error('Audit output already exists')
    from ..data import load
    from ..run import data_fingerprint
    a.data = a.data.resolve()
    base = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    name = 'research_audit_'+a.output.stem
    append_event(name, 'started', checkpoint_sha256=sha256(a.checkpoint))
    try:
        if data_fingerprint(a.data) != base['data_fingerprint']:
            raise ValueError('Dataset fingerprint mismatch')
        counts = validate_split(base, a.data)
        from ..data import info
        motions = {}
        for tag in ('train','val'):
            motions[tag] = {hashlib.sha256(json.dumps(info(a.data/path)['motion'],sort_keys=True).encode()).hexdigest() for path in base['split'][tag]}
        duplicate_motion_count = len(motions['train'] & motions['val'])
        reconstruction, timing = {}, []
        chosen = None
        # Choose on TRAIN ONLY, validate chosen capacity separately.
        for controls in a.controls:
            rows = []
            for path in base['split']['train']:
                d = load(a.data/path, base['feature_config'])
                t = torch.tensor(d['times'], dtype=torch.float64)
                truth = torch.tensor(d['position'], dtype=torch.float64)
                b, _, _ = basis(t, controls)
                c = fit_controls(truth, t, controls)
                rows.append(trajectory_metrics(b@c, truth, t))
                if controls == a.controls[0]:
                    delay = np.linalg.norm(d['position'], axis=1)/343.
                    timing.append(dict(path=path, delay_p50_s=float(np.median(delay)),
                        delay_max_s=float(delay.max()),
                        motion_during_delay_p95_m=float(np.percentile(np.linalg.norm(d['velocity'],axis=1)*delay,95))))
            summary = {key: float(np.mean([r[key] for r in rows])) for key in ('ade_m','fde_m')}
            reconstruction[str(controls)] = summary
            if chosen is None and summary['ade_m'] < .25 and summary['fde_m'] < .5:
                chosen = controls
        val = []
        if chosen is not None:
            for path in base['split']['val']:
                d = load(a.data/path, base['feature_config'])
                t = torch.tensor(d['times'], dtype=torch.float64)
                truth = torch.tensor(d['position'], dtype=torch.float64)
                b, _, _ = basis(t, chosen)
                val.append(trajectory_metrics(b@fit_controls(truth,t,chosen), truth,t))
        result = dict(split_hash=split_hash(base['split']), source_groups=counts,
            identical_motion_schedules_train_val=duplicate_motion_count,
            training_reconstruction=reconstruction, selected_controls=chosen,
            validation_reconstruction={key:float(np.mean([r[key] for r in val])) for key in ('ade_m','fde_m')} if val else None,
            training_timing=timing,
            warning='Delay estimates flag a clock audit, NOT a proven label bug. Inspect renderer before changing labels. Reception-time endpoint labels may require extrapolation beyond audible emissions.')
        write_json(a.output, result)
        append_event(name, 'complete', result=result)
        print(json.dumps(result, indent=2))
    except BaseException as exc:
        append_event(name, 'failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
