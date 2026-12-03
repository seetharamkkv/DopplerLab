"""No-training matched validation baselines and geometry diagnostics.

Never reads test examples. Separates true RANGE error from the old radial-axis
position error, which can be nonzero even for exactly correct range.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from .geometry import basis, integrate, trajectory_metrics, derivative
from .structured import anchored_projection
from .io import append_event,write_json,mean_metrics,sha256,split_hash
from .train import tensor_target


def geometry_errors(prediction,target):
    p,truth,t=prediction,target['position'],target['times']
    from .geometry import weights
    w=weights(t)
    radius=truth.norm(dim=-1).clamp_min(1e-5)
    pred_radius=p.norm(dim=-1)
    cross=p[:,0]*truth[:,1]-p[:,1]*truth[:,0]
    dot=(p*truth).sum(-1)
    angle=torch.atan2(cross,dot).abs()
    result=trajectory_metrics(p,truth,t)
    result.update(range_mae_m=float(((pred_radius-radius).abs()*w).sum()),
                  range_fde_m=float((pred_radius[-1]-radius[-1]).abs()),
                  bearing_mae_deg=float((angle*w).sum()*180/torch.pi),
                  bearing_fde_deg=float(angle[-1]*180/torch.pi),
                  initial_error_m=float((p[0]-target['p0']).norm()))
    return result


def source_groups(rows):
    result={}
    for group in sorted({r['source_sha256'] for r in rows}):
        subset=[r for r in rows if r['source_sha256']==group]
        result[group]=dict(clips=len(subset),metrics=mean_metrics(subset))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--base-checkpoint',type=Path,required=True)
    p.add_argument('--research-checkpoints',type=Path,nargs='*',default=[])
    p.add_argument('--controls',type=int,default=16)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.output.exists(): p.error('Use new audit output directory')
    a.data=a.data.resolve()
    name='batch3_matched_audit_'+a.output.name
    append_event(name,'started',base_sha256=sha256(a.base_checkpoint))
    try:
        from ..run import model_from_checkpoint,data_fingerprint
        from ..data import info
        from .runtime import restore
        base=torch.load(a.base_checkpoint,map_location='cpu',weights_only=True)
        if base['data_fingerprint']!=data_fingerprint(a.data): raise ValueError('Dataset mismatch')
        model=model_from_checkpoint(base,a.device).eval()
        research=[restore(path,a.device) for path in a.research_checkpoints]
        for other,cp,_ in research:
            if cp['split_hash']!=split_hash(base['split']) or cp['data_fingerprint']!=base['data_fingerprint']:
                raise ValueError('Research split mismatch')
            if cp['config'].get('external_dim') or cp['config'].get('foundation_adapter'):
                raise ValueError('This diagnostic supports baseline and native research branches only')
            other.eval()
        labels=['direct','anchored','taper_0p25s','spline_free','spline_p0','oracle_residual_fit','oracle_smooth_fit']
        labels += ['research_'+str(i)+'_'+path.parent.name for i,path in enumerate(a.research_checkpoints)]
        rows={key:[] for key in labels}
        a.output.mkdir(parents=True)
        for relative in base['split']['val']:
            target=tensor_target(a.data,relative,base['feature_config'],a.device)
            extra_outputs={}
            with torch.no_grad():
                raw,_=model(target['x'][None],target['p0'][None])
                direct=raw['direct_position'][0]
                t,p0=target['times'],target['p0']
                b,_,_=basis(t,a.controls)
                free=b@torch.linalg.lstsq(b.double(),direct.double()).solution.to(direct)
                smooth,_,_=anchored_projection(direct,t,p0,a.controls)
                anchored=p0+direct-direct[0]
                correction,_,_=anchored_projection(target['position']-anchored,t,torch.zeros_like(p0),a.controls)
                oracle_smooth,_,_=anchored_projection(target['position'],t,p0,a.controls)
                positions=dict(direct=direct,anchored=anchored,
                    oracle_residual_fit=anchored+correction,oracle_smooth_fit=oracle_smooth,
                    taper_0p25s=direct+(p0-direct[0])*torch.exp(-(t-t[0])[:,None]/.25),
                    spline_free=free,spline_p0=smooth)
                for index,(other,cp,_) in enumerate(research):
                    out,_=other(target)
                    key=labels[7+index]
                    positions[key]=out['position']
                    if 'backward_position' in out:
                        extra_outputs[key]=out
            group=info(a.data/relative)['source_sha256']
            arrays=dict(times=t.cpu().numpy(),truth=target['position'].cpu().numpy(),p0=p0.cpu().numpy())
            for key,position in positions.items():
                m=geometry_errors(position,target)
                extra_out=extra_outputs.get(key)
                if extra_out is not None:
                    from .geometry import weights as _weights
                    w=_weights(t)
                    p_back=extra_out['backward_position']
                    m.update(backward_p0_error_m=float((p_back[0]-p0).norm()),
                             backward_endpoint_error_m=float((extra_out['backward_endpoint']-target['position'][-1]).norm()),
                             backward_ade_m=float(((p_back-target['position']).norm(dim=-1)*w).sum()),
                             branch_disagreement_m=float(((position-p_back).norm(dim=-1)*w).sum()))
                    arrays[key+'_backward']=p_back.cpu().numpy()
                row=dict(path=relative,source_sha256=group,metrics=m)
                rows[key].append(row)
                arrays[key]=position.cpu().numpy()
            dest=a.output/'predictions'/relative/'comparison.npz'
            dest.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest,**arrays)
        result=dict(partition='val',base_sha256=sha256(a.base_checkpoint),split_hash=split_hash(base['split']),
            controls=a.controls,models={key:dict(metrics=mean_metrics(value),source_groups=source_groups(value),clips=value) for key,value in rows.items()},
            diagnostic_only_models=['oracle_residual_fit','oracle_smooth_fit'],
            metric_note='radial_mae_m projects Cartesian error onto true radial axis; range_mae_m measures absolute radius error. They are different.',
            warning='Taper time and spline capacity are fixed diagnostic choices; do not tune on test.')
        write_json(a.output/'metrics.json',result)
        append_event(name,'complete',summary={key:value['metrics'] for key,value in result['models'].items()})
        print({key:value['metrics'] for key,value in result['models'].items()})
    except BaseException as exc:
        append_event(name,'failed',error=repr(exc));raise


if __name__=='__main__':main()
