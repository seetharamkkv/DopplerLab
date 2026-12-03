"""Per-clip exports and diagnostics. Test evaluation requires a frozen protocol lock."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .geometry import trajectory_metrics, physical_fit
from .io import append_event, write_json, sha256, split_hash, mean_metrics, bootstrap_difference
from .runtime import restore, external_features
from .train import tensor_target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--partition', choices=['train','val','test'], default='val')
    p.add_argument('--final-lock', type=Path)
    p.add_argument('--fresh-data', action='store_true', help='--data contains a completely new source-disjoint final benchmark')
    p.add_argument('--external-features', type=Path)
    p.add_argument('--shuffle-audio', action='store_true', help='Deterministic within-clip frame permutation, diagnostic only')
    p.add_argument('--physical-fit', action='store_true')
    p.add_argument('--fidelity', type=float, default=1.)
    p.add_argument('--smoothness', type=float, default=.001)
    p.add_argument('--radial-weight', type=float, default=1.)
    p.add_argument('--postprocess',type=Path)
    p.add_argument('--ensemble-checkpoints',type=Path,nargs='*',default=[])
    p.add_argument('--compare', type=Path, help='Matched baseline evaluation JSON for source-group bootstrap')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    if min(a.fidelity,a.smoothness,a.radial_weight)<0:
        p.error('Physical objective weights must be nonnegative')
    if a.shuffle_audio and a.ensemble_checkpoints:
        p.error('Run matched shuffle diagnostics on each individual model')
    if a.output.exists():
        p.error('Use a new evaluation output directory')
    model, cp, base = restore(a.checkpoint, a.device)
    from .inference import read_postprocess,combine
    ensemble=[restore(path,a.device) for path in a.ensemble_checkpoints]
    for _,other,original in ensemble:
        if other['diagnostic_only'] or other['split_hash']!=cp['split_hash'] or other['data_fingerprint']!=cp['data_fingerprint'] or original['feature_config']!=base['feature_config']:
            raise ValueError('Ensemble checkpoint/split/frontend mismatch')
    post=read_postprocess(a.postprocess,[sha256(path) for path in [a.checkpoint,*a.ensemble_checkpoints]])
    if a.physical_fit and post is not None:
        p.error('Evaluate physical fitting separately before composing postprocessing')
    a.data = a.data.resolve()
    from ..run import data_fingerprint
    from ..data import info
    if not a.fresh_data and data_fingerprint(a.data) != cp['data_fingerprint']:
        raise ValueError('Dataset fingerprint mismatch')
    if split_hash(base['split']) != cp['split_hash']:
        raise ValueError('Split mismatch')
    lock_options = dict(partition=a.partition, physical_fit=a.physical_fit, fidelity=a.fidelity,
                        smoothness=a.smoothness, radial_weight=a.radial_weight,
                        external_features=str(a.external_features),postprocess_sha256=sha256(a.postprocess) if a.postprocess else None,
                        ensemble_sha256=[sha256(path) for path in a.ensemble_checkpoints])
    if a.fresh_data and a.partition != 'test':
        p.error('Fresh data is a locked final test only')
    paths = base['split'][a.partition]
    if a.partition == 'test':
        if not a.final_lock or cp['diagnostic_only'] or a.shuffle_audio:
            p.error('Test requires --final-lock and a deployable model without diagnostic inputs')
        lock = json.loads(a.final_lock.read_text())
        if lock['checkpoint_sha256'] != sha256(a.checkpoint) or lock['split_hash'] != cp['split_hash'] or lock['evaluation'] != lock_options:
            p.error('Final lock does not match frozen model/split/evaluation settings')
        if a.fresh_data:
            from ..data import discover
            if lock.get('benchmark_status') != 'fresh-source-holdout' or lock.get('fresh_data_fingerprint') != data_fingerprint(a.data):
                p.error('Fresh dataset does not match frozen fingerprint')
            paths = [str(path.relative_to(a.data)) for path in discover(a.data)]
            hashes = {info(a.data/path)['source_sha256'] for path in paths}
            inventories=[cp,*[other for _,other,_ in ensemble]]
            if any(not item.get('development_source_hashes') or hashes & set(item['development_source_hashes']) for item in inventories):
                p.error('Fresh sources overlap development or original source inventory is missing')
        elif lock.get('benchmark_status') != 'existing-development-test':
            p.error('Lock benchmark status differs')
        # Create a receipt before reading test labels; retry needs explicit review of a failed receipt.
        receipt = a.final_lock.with_suffix(a.final_lock.suffix+'.receipt')
        with receipt.open('x') as f:
            json.dump(dict(status='started', checkpoint=str(a.checkpoint), output=str(a.output)), f)
    name = 'research_eval_'+a.output.name
    append_event(name, 'started', checkpoint_sha256=sha256(a.checkpoint), evaluation=lock_options)
    a.output.mkdir(parents=True)
    model.eval()
    for other,_,_ in ensemble: other.eval()
    records, baseline_records = [], {k: [] for k in ('direct','integrated','anchored')}
    try:
        for index, path in enumerate(paths):
            target = tensor_target(a.data, path, base['feature_config'], a.device, foundation_rate=cp['config'].get('foundation_sample_rate',0) if cp['config'].get('foundation_adapter') else 0)
            ext = external_features(a.external_features, path, target['times'], cp['config']['external_dim'])
            shuffled = None
            if a.shuffle_audio:
                if model.foundation is not None:
                    raise ValueError('Foundation waveform shuffle needs a matched waveform-level diagnostic; use prior baseline')
                # No cross-partition input use. Permute both acoustic branches together.
                permutation = torch.randperm(len(target['x']), generator=torch.Generator().manual_seed(1000+index)).to(a.device)
                shuffled = target['x'][permutation]
                if ext is not None:
                    ext = ext[permutation]
            with torch.no_grad():
                out, baselines = model(target, ext, shuffled)
            outputs=[out]
            for other,othercp,_ in ensemble:
                other_target=dict(target)
                if other.foundation is not None:
                    from ..data import read_wav
                    other_target['waveform']=torch.tensor(read_wav(a.data/path/'audio.wav',othercp['config']['foundation_sample_rate']),device=a.device)
                other_ext=external_features(a.external_features,path,target['times'],othercp['config']['external_dim'])
                with torch.no_grad(): outputs.append(other(other_target,other_ext,shuffled)[0])
            position = combine(outputs,target['times'],target['p0'],post,cp['config']['controls']).detach()
            if a.physical_fit:
                if 'range' not in out:
                    raise ValueError('Physical fit needs learned cue heads; not an oracle decoder')
                position = physical_fit(position, target['times'], target['p0'],
                    ranges=out['range'], radial_speeds=out['radial_speed'],
                    range_sigma=out['log_sigma'][:, 0].exp()*25,
                    radial_sigma=out['log_sigma'][:, 1].exp()*10,
                    controls=cp['config']['controls'], fidelity=a.fidelity,
                    smoothness=a.smoothness, radial_weight=a.radial_weight)
            source = info(a.data/path)['source_sha256']
            record = dict(path=path, source_sha256=source,
                          metrics=trajectory_metrics(position, target['position'], target['times']))
            records.append(record)
            for key, value in baselines.items():
                baseline_records[key].append(dict(path=path, source_sha256=source,
                    metrics=trajectory_metrics(value, target['position'], target['times'])))
            arrays = dict(times=target['times'].cpu().numpy(), position=position.cpu().numpy(),
                          truth=target['position'].cpu().numpy(), p0=target['p0'].cpu().numpy(),
                          velocity=out['velocity'].detach().cpu().numpy())
            for key in ('range','radial_speed','log_sigma'):
                if key in out:
                    arrays[key] = out[key].detach().cpu().numpy()
            for key, value in baselines.items():
                arrays[key] = value.detach().cpu().numpy()
            dest = a.output/'predictions'/path/'prediction.npz'
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, **arrays)
        result = dict(partition=a.partition, checkpoint_sha256=sha256(a.checkpoint), split_hash=cp['split_hash'],
                      diagnostic_only=cp['diagnostic_only'] or a.shuffle_audio, metrics=mean_metrics(records), clips=records,
                      baselines={k: dict(metrics=mean_metrics(v), clips=v) for k,v in baseline_records.items() if v},
                      evaluation=lock_options, benchmark_status=lock.get('benchmark_status') if a.partition=='test' else 'development')
        if a.compare:
            result['bootstrap'] = bootstrap_difference(records, json.loads(a.compare.read_text())['clips'])
        write_json(a.output/'metrics.json', result)
        append_event(name, 'complete', metrics=result['metrics'], diagnostic_only=result['diagnostic_only'])
        if a.partition == 'test':
            write_json(receipt, dict(status='complete', metrics=result['metrics'], output=str(a.output)))
        print(json.dumps(result['metrics'], indent=2))
    except BaseException as exc:
        append_event(name, 'failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
