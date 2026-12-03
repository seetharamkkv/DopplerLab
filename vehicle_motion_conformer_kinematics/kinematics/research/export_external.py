"""Export explicitly supplied TorchScript audio embeddings; no model downloads.

Required adapter contract:
  forward(waveform: [1,N] float32, sample_rate: scalar int64)
     -> (features: [T,D] float32, feature_times_seconds: [T])
The adapter owns foundation-model normalization and sample-rate requirements.
Its feature times must cover the full requested output grid, with real context.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .io import append_event, write_json, sha256, split_hash, validate_split


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--sample-rate',type=int,required=True)
    p.add_argument('--partitions',nargs='+',choices=['train','val'],default=['train','val'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if a.output.exists(): p.error('Use a new external feature directory')
    from ..data import read_wav
    base=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    a.data=a.data.resolve()
    validate_split(base,a.data)
    name='export_external_'+a.output.name
    append_event(name,'started',adapter_sha256=sha256(a.adapter),partitions=a.partitions)
    try:
        adapter=torch.jit.load(str(a.adapter),map_location=a.device).eval()
        a.output.mkdir(parents=True)
        dimension=None
        for tag in a.partitions:
            for relative in base['split'][tag]:
                path=a.data/relative
                wav=torch.tensor(read_wav(path/'audio.wav',a.sample_rate),device=a.device)[None]
                with torch.inference_mode():
                    values,ts=adapter(wav,torch.tensor(a.sample_rate,device=a.device))
                values,ts=values.cpu().numpy(),ts.cpu().numpy()
                target=np.load(path/'metadata/frame_times.npy')
                if values.ndim!=2 or ts.shape!=(len(values),) or len(ts)<2 or np.any(np.diff(ts)<=0) or not np.isfinite(values).all() or not np.isfinite(ts).all():
                    raise ValueError('Adapter output violates contract')
                if ts[0]>target[0]+1e-6 or ts[-1]<target[-1]-1e-6:
                    raise ValueError('Adapter times do not cover labels. Implement padding/context in adapter, never extrapolate silently')
                aligned=np.stack([np.interp(target,ts,values[:,j]) for j in range(values.shape[1])],-1).astype(np.float32)
                if dimension is not None and dimension!=aligned.shape[1]:
                    raise ValueError('External feature dimension changed')
                dimension=aligned.shape[1]
                dest=a.output/relative/'features.npz'
                dest.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest,features=aligned,times=target)
        write_json(a.output/'provenance.json',dict(adapter_sha256=sha256(a.adapter),dimension=dimension,
                   split_hash=split_hash(base['split']),partitions=a.partitions,
                   warning='Adapter pretraining data/normalization provenance must be audited separately'))
        append_event(name,'complete',dimension=dimension)
    except BaseException as exc:
        append_event(name,'failed',error=repr(exc))
        raise


if __name__=='__main__': main()
