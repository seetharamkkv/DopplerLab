"""Apply frozen deployment postprocessing without ground-truth access."""
import json
from pathlib import Path
import torch


def read_postprocess(path,checkpoint_hashes):
    if path is None:
        if len(checkpoint_hashes)>1: raise ValueError('Ensemble weights must come from a saved validation selection')
        return None
    result=json.loads(Path(path).read_text())
    if result['method']=='anchored_affine':
        if checkpoint_hashes!=[result['checkpoint_sha256']]: raise ValueError('Calibration checkpoint mismatch')
    elif result['method']=='ensemble_spline':
        if checkpoint_hashes!=result['checkpoint_hashes']: raise ValueError('Ensemble checkpoint order/hash mismatch')
    else: raise ValueError('Unknown frozen postprocess')
    return result


def combine(outputs,times,p0,postprocess,controls=16):
    if postprocess is None: return outputs[0]['position']
    if postprocess['method']=='anchored_affine':
        coef=outputs[0]['position'].new_tensor(postprocess['coefficients'])
        return (outputs[0]['position']-p0)@coef+p0
    selected=postprocess['selected']
    weights=selected['weights']
    if len(weights)!=len(outputs): raise ValueError('Ensemble size mismatch')
    p=sum(w*out['position'] for w,out in zip(weights,outputs))
    if selected['smoothness']>0:
        from .geometry import physical_fit
        p=physical_fit(p,times,p0,controls=postprocess.get('controls',controls),steps=60,
                       smoothness=selected['smoothness'])
    return p
