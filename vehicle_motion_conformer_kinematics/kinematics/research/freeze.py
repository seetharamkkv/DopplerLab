"""Create an immutable final-evaluation protocol lock. Does not read test labels."""
import argparse
from pathlib import Path
import torch
from .io import write_json, sha256, append_event


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--benchmark-status',choices=['existing-development-test','fresh-source-holdout'],required=True)
    p.add_argument('--fresh-data',type=Path)
    p.add_argument('--physical-fit',action='store_true')
    p.add_argument('--fidelity',type=float,default=1.)
    p.add_argument('--smoothness',type=float,default=.001)
    p.add_argument('--radial-weight',type=float,default=1.)
    p.add_argument('--external-features',type=Path)
    p.add_argument('--postprocess',type=Path)
    p.add_argument('--ensemble-checkpoints',type=Path,nargs='*',default=[])
    a=p.parse_args()
    if a.output.exists(): p.error('Lock exists; do not replace after looking at outcomes')
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if cp['diagnostic_only']: p.error('Cannot freeze an oracle/prior/debug model')
    if bool(a.fresh_data)!=(a.benchmark_status=='fresh-source-holdout'):
        p.error('Fresh benchmark requires --fresh-data; existing benchmark must not specify it')
    from .inference import read_postprocess
    read_postprocess(a.postprocess,[sha256(path) for path in [a.checkpoint,*a.ensemble_checkpoints]])
    if a.physical_fit and a.postprocess: p.error('Physical fit and saved postprocess must be evaluated separately')
    evaluation=dict(partition='test',physical_fit=a.physical_fit,fidelity=a.fidelity,
                    smoothness=a.smoothness,radial_weight=a.radial_weight,
                    external_features=str(a.external_features),postprocess_sha256=sha256(a.postprocess) if a.postprocess else None,
                    ensemble_sha256=[sha256(path) for path in a.ensemble_checkpoints])
    lock=dict(checkpoint_sha256=sha256(a.checkpoint),split_hash=cp['split_hash'],evaluation=evaluation,
              benchmark_status=a.benchmark_status,fresh_data_fingerprint=None,
              warning='Existing-development-test is NOT a new untouched test benchmark')
    if a.fresh_data:
        from ..run import data_fingerprint
        # Fingerprint metadata without examining prediction errors.
        lock['fresh_data_fingerprint']=data_fingerprint(a.fresh_data.resolve())
    write_json(a.output,lock)
    append_event('research_final_lock','frozen',lock=lock)


if __name__=='__main__': main()
