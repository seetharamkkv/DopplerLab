"""Deployable WAV + known-p0 inference. No trajectory labels are read."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .geometry import derivative
from .io import sha256
from .runtime import restore
from .inference import read_postprocess, combine


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('wav',type=Path)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--p0',type=float,nargs=2,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--postprocess',type=Path)
    p.add_argument('--ensemble-checkpoints',type=Path,nargs='*',default=[])
    p.add_argument('--external-features',type=Path,help='One precomputed features.npz on the same grid')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists')
    from ..data import features,read_wav
    paths=[a.checkpoint,*a.ensemble_checkpoints]
    restored=[restore(path,a.device) for path in paths]
    if any(cp['diagnostic_only'] for _,cp,_ in restored): p.error('Cannot deploy oracle/prior/debug checkpoints')
    post=read_postprocess(a.postprocess,[sha256(path) for path in paths])
    base=restored[0][2]
    x=features(a.wav,base['feature_config'])
    t=torch.arange(len(x),device=a.device,dtype=torch.float32)*base['feature_config']['hop']/base['feature_config']['spec_sr']
    target=dict(x=torch.tensor(x,device=a.device),times=t,p0=torch.tensor(a.p0,device=a.device))
    if not torch.isfinite(target['p0']).all(): p.error('p0 must be finite')
    ext=None
    if a.external_features:
        with np.load(a.external_features,allow_pickle=False) as f:
            if not np.allclose(f['times'],t.cpu().numpy(),atol=1e-6): raise ValueError('External times mismatch')
            ext=torch.tensor(f['features'],device=a.device)
    outputs=[]
    for model,cp,original in restored:
        if original['feature_config']!=base['feature_config']: raise ValueError('Ensemble frontends differ')
        if cp['config']['external_dim'] and ext is None: raise ValueError('Missing external embeddings')
        if model.foundation is not None:
            sr=cp['config']['foundation_sample_rate']
            target['waveform']=torch.tensor(read_wav(a.wav,sr),device=a.device)
        model.eval()
        with torch.no_grad(): outputs.append(model(target,ext)[0])
    position=combine(outputs,t,target['p0'],post,restored[0][1]['config']['controls'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,times=t.cpu().numpy(),position=position.detach().cpu().numpy(),
        velocity=derivative(position,t).detach().cpu().numpy(),p0=np.asarray(a.p0),
        checkpoint_hashes=np.asarray([sha256(path) for path in paths]))
    print(a.output)


if __name__=='__main__': main()
