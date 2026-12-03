"""Ideal-monopole counterfactuals preserving r(t), radial speed, p0 and CPA frame.

These pairs test broad kinematic constraints, NOT membership in the original
piecewise-acceleration generator. No audio equivalence is claimed for directional
or extended sound sources. Re-render before making dataset-specific conclusions.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from .geometry import radial_cues, trajectory_metrics
from .io import append_event, write_json


def rotate(x,phi):
    c,s=torch.cos(phi),torch.sin(phi)
    return torch.stack((c*x[:,0]-s*x[:,1],s*x[:,0]+c*x[:,1]),-1)


def counterfactual(position,velocity,acceleration,times,angle):
    tau=(times-times[0])/(times[-1]-times[0]);duration=times[-1]-times[0]
    cpa=tau[position.norm(dim=-1).argmin()]
    # phi(0)=phi(CPA)=phi'(CPA)=0. Preserve CPA orientation and velocity.
    f=tau.square()*(tau-cpa).square()
    first=(4*tau**3-6*cpa*tau**2+2*cpa**2*tau)/duration
    second=(12*tau**2-12*cpa*tau+2*cpa**2)/duration**2
    scale=angle/f.max().clamp_min(1e-8)
    phi,dphi,ddphi=f*scale,first*scale,second*scale
    jp=torch.stack((-position[:,1],position[:,0]),-1)
    jv=torch.stack((-velocity[:,1],velocity[:,0]),-1)
    p=rotate(position,phi)
    v=rotate(velocity+dphi[:,None]*jp,phi)
    a=rotate(acceleration+2*dphi[:,None]*jv+ddphi[:,None]*jp-dphi[:,None].square()*position,phi)
    return p,v,a


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--angle-deg',type=float,default=15.)
    p.add_argument('--max-speed',type=float,default=30.)
    p.add_argument('--max-acceleration',type=float,default=5.)
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists')
    from ..data import load
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    append_event('research_ambiguity','started',angle_deg=a.angle_deg)
    rows=[]
    for path in cp['split']['val']:
        d=load(a.data/path,cp['feature_config'])
        t=torch.tensor(d['times']);pos=torch.tensor(d['position']);vel=torch.tensor(d['velocity']);acc=torch.tensor(d['acceleration'])
        pp,vv,aa=counterfactual(pos,vel,acc,t,np.deg2rad(a.angle_deg))
        r,vr=radial_cues(pos,vel);rr,vrr=radial_cues(pp,vv)
        m=trajectory_metrics(pp,pos,t)
        rows.append(dict(path=path,range_max_difference_m=float((r-rr).abs().max()),
            radial_speed_max_difference_mps=float((vr-vrr).abs().max()),
            maximum_speed_mps=float(vv.norm(dim=-1).max()),maximum_acceleration_mps2=float(aa.norm(dim=-1).max()),
            passes_broad_bounds=bool(vv.norm(dim=-1).max()<=a.max_speed and aa.norm(dim=-1).max()<=a.max_acceleration),
            pair_separation=m,ideal_equal_pair_ade_lower_bound_m=m['ade_m']/2,
            ideal_equal_pair_fde_lower_bound_m=m['fde_m']/2))
    result=dict(rows=rows,qualification=__doc__)
    write_json(a.output,result)
    append_event('research_ambiguity','complete',output=str(a.output))


if __name__=='__main__': main()
