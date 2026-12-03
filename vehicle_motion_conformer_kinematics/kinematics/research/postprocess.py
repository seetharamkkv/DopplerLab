"""Validation-only ensembles and train-fitted anchored affine calibration.

Inputs are prediction export directories from research.evaluate. No test input
is accepted in this development tool. Save selected parameters before final use.
"""
import argparse
import json
import itertools
from pathlib import Path
import numpy as np
import torch
from .geometry import physical_fit, trajectory_metrics
from .io import append_event, write_json, mean_metrics, sha256


def index(directory, partition):
    record=json.loads((directory/'metrics.json').read_text())
    if record['partition']!=partition:
        raise ValueError(f'Expected {partition} exports at {directory}')
    if record.get('diagnostic_only'):
        raise ValueError('Diagnostic oracle/shuffled exports cannot be used in deployable ensemble')
    return record,{r['path']:r for r in record['clips']}


def read_arrays(directory,path):
    with np.load(directory/'predictions'/path/'prediction.npz',allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def calibrate_fit(exports,ridge=1.):
    designs,targets=[],[]
    for d in exports:
        # Zero-origin features preserve p0 exactly. No constant intercept.
        x=d['position']-d['p0']
        y=d['truth']-d['p0']
        # Clip-normalized quadrature avoids overweighting longer clips.
        t=d['times'];dt=np.diff(t)
        w=np.r_[dt[0]/2,(dt[:-1]+dt[1:])/2,dt[-1]/2]/(t[-1]-t[0])
        designs.append(x*np.sqrt(w[:,None]))
        targets.append(y*np.sqrt(w[:,None]))
    x,y=np.vstack(designs),np.vstack(targets)
    # Ridge toward identity, not toward zero displacement.
    return np.linalg.solve(x.T@x+ridge*np.eye(2),x.T@y+ridge*np.eye(2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('calibrate')
    c.add_argument('--train-export',type=Path,required=True)
    c.add_argument('--val-export',type=Path,required=True)
    c.add_argument('--ridge',type=float,default=1.)
    c.add_argument('--output',type=Path,required=True)
    e=sub.add_parser('ensemble')
    e.add_argument('--val-exports',type=Path,nargs='+',required=True)
    e.add_argument('--smoothness-grid',type=float,nargs='+',default=[0.,.001,.01])
    e.add_argument('--controls',type=int,default=16)
    e.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): p.error('Use a new output file')
    name='research_postprocess_'+a.output.stem
    append_event(name,'started',command=a.command)
    try:
        if a.command=='calibrate':
            train,ti=index(a.train_export,'train');val,vi=index(a.val_export,'val')
            if train['checkpoint_sha256']!=val['checkpoint_sha256'] or train['split_hash']!=val['split_hash']:
                raise ValueError('Calibration train/val checkpoint mismatch')
            if set(ti)&set(vi): raise ValueError('Calibration fit/eval overlap')
            if a.ridge<0: raise ValueError('ridge must be nonnegative')
            coef=calibrate_fit([read_arrays(a.train_export,k) for k in ti],a.ridge)
            rows=[]
            for path,row in vi.items():
                d=read_arrays(a.val_export,path)
                pos=(d['position']-d['p0'])@coef+d['p0']
                m=trajectory_metrics(torch.tensor(pos),torch.tensor(d['truth']),torch.tensor(d['times']))
                rows.append(dict(path=path,source_sha256=row['source_sha256'],metrics=m))
            result=dict(method='anchored_affine',fit_partition='train',partition='val',coefficients=coef.tolist(),
                ridge=a.ridge,metrics=mean_metrics(rows),clips=rows,checkpoint_sha256=train['checkpoint_sha256'])
        else:
            if len(a.val_exports)<2 or len(a.val_exports)>4:
                raise ValueError('Use 2 to 4 diverse validation exports')
            items=[index(d,'val') for d in a.val_exports]
            paths=set(items[0][1])
            if any(set(x[1])!=paths or x[0]['split_hash']!=items[0][0]['split_hash'] for x in items):
                raise ValueError('Ensemble split mismatch')
            data={path:[read_arrays(directory,path) for directory in a.val_exports] for path in sorted(paths)}
            for path,ds in data.items():
                if any(not np.array_equal(d['times'],ds[0]['times']) or not np.array_equal(d['truth'],ds[0]['truth']) for d in ds):
                    raise ValueError('Ensemble grids/labels differ')
            # Deliberately small predeclared family, not an unrestricted coefficient search.
            count=len(items)
            candidates=[np.ones(count)/count]
            candidates += [np.eye(count)[i] for i in range(count)]
            candidates += [(np.eye(count)[i]+np.eye(count)[j])/2 for i in range(count) for j in range(i+1,count)]
            best=None;table=[]
            for w in candidates:
                for smooth in a.smoothness_grid:
                    rows=[]
                    for path,ds in data.items():
                        pos=sum(weight*d['position'] for weight,d in zip(w,ds))
                        t=torch.tensor(ds[0]['times'],dtype=torch.float32)
                        if smooth>0:
                            pos=physical_fit(torch.tensor(pos),t,torch.tensor(ds[0]['p0']),
                                controls=a.controls,steps=60,smoothness=smooth).numpy()
                        rows.append(dict(path=path,source_sha256=items[0][1][path]['source_sha256'],
                            metrics=trajectory_metrics(torch.tensor(pos),torch.tensor(ds[0]['truth']),t)))
                    metric=mean_metrics(rows);score=metric['ade_m']/2+metric['fde_m']/6
                    record=dict(weights=w.tolist(),smoothness=smooth,metrics=metric,score=score)
                    table.append(record)
                    if best is None or score<best['score']: best=dict(**record,clips=rows)
            result=dict(method='ensemble_spline',partition='val',controls=a.controls,selected=best,candidates=table,
                checkpoint_hashes=[i[0]['checkpoint_sha256'] for i in items],
                warning='Validation selection, not independent final evidence')
        write_json(a.output,result)
        append_event(name,'complete',result=result)
    except BaseException as exc:
        append_event(name,'failed',error=repr(exc))
        raise


if __name__=='__main__': main()
