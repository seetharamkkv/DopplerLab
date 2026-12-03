"""Bounded validation-only campaign. Resumable between runs, no automatic test access."""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from .io import append_event, write_json, sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--base-checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-hours',type=float,default=12.)
    p.add_argument('--max-runs',type=int,default=12)
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--device',default=None)
    a=p.parse_args()
    if min(a.max_hours,a.max_runs,a.epochs)<=0: p.error('Budgets must be positive')
    a.output.mkdir(parents=True,exist_ok=True)
    state_path=a.output/'campaign_state.json'
    immutable=dict(data=str(a.data.resolve()),base_checkpoint=str(a.base_checkpoint.resolve()),
                   base_sha256=sha256(a.base_checkpoint),epochs=a.epochs)
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(config=immutable,completed=[],elapsed_seconds=0)
    if state['config']!=immutable: p.error('Campaign configuration changed; use new output')
    started=time.monotonic()
    def used(): return state['elapsed_seconds']+time.monotonic()-started
    def launch(module,args,label):
        if used()>=a.max_hours*3600: raise TimeoutError('Campaign wall-time budget reached')
        cmd=[sys.executable,'-m',module,*map(str,args)]
        append_event(label,'campaign_command_started',command=cmd)
        log=a.output/(label+'.log')
        with log.open('a') as f:
            f.write('\n$ '+shlex.join(cmd)+'\n');f.flush()
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                rc=proc.wait(timeout=max(1,a.max_hours*3600-used()))
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                append_event(label,'budget_stopped',log=str(log))
                raise TimeoutError('Campaign budget reached during command; inspect last.pt before resuming')
        if rc: raise RuntimeError(f'{label} failed ({rc}); inspect {log}')
    try:
        audit=a.output/'audit.json'
        if not audit.exists():
            launch('kinematics.research.audit',['--data',a.data,'--checkpoint',a.base_checkpoint,'--output',audit],'audit')
        controls=json.loads(audit.read_text())['selected_controls']
        if controls is None:
            raise RuntimeError('Spline capacity gate failed: inspect audit, increase capacity or change representation')
        # Oracle/prior are diagnostics. Residual overfit is mandatory before full training.
        jobs=[('prior',42,0,None),('oracle',42,0,None),('overfit',42,0,None),
              ('residual',42,0,None),('global',42,0,None)]
        cursor=0
        while cursor<len(jobs):
            kind,seed,top,init=jobs[cursor];cursor+=1
            label=f'{kind}_s{seed}_top{top}'
            done=next((r for r in state['completed'] if r['name']==label),None)
            if done is None:
                if len(state['completed'])>=a.max_runs:
                    break
                dest=a.output/label
                args=['--data',a.data,'--base-checkpoint',a.base_checkpoint,'--output',dest,'--name',label,
                      '--kind','residual' if kind=='overfit' else kind,'--controls',controls,
                      '--epochs',min(a.epochs,10) if kind=='overfit' else a.epochs,'--seed',seed,'--unfreeze-top',top]
                if a.device: args+=['--device',a.device]
                if kind=='overfit': args+=['--overfit-clips',32]
                if init: args+=['--init-head',init]
                if dest.exists():
                    if (dest/'last.pt').exists(): args+=['--resume-run',dest/'last.pt']
                    else: raise RuntimeError(f'Incomplete run without last.pt: inspect {dest}')
                    # init-head and resume are mutually exclusive; original init is already in saved state.
                    if init:
                        j=args.index('--init-head');del args[j:j+2]
                launch('kinematics.research.train',args,label)
                result=json.loads((dest/'val_metrics.json').read_text())
                m=result['metrics']
                done=dict(name=label,kind=kind,seed=seed,top=top,metrics=m,checkpoint=str(dest/'best.pt'))
                if kind not in ('overfit','oracle','prior'):
                    ev=dest/'validation_export'
                    if not (ev/'metrics.json').exists():
                        if ev.exists(): raise RuntimeError(f'Partial evaluation directory: inspect {ev}')
                        eargs=['--data',a.data,'--checkpoint',dest/'best.pt','--output',ev]
                        if a.device: eargs+=['--device',a.device]
                        launch('kinematics.research.evaluate',eargs,label+'_eval')
                    exported=json.loads((ev/'metrics.json').read_text())
                    done['anchored_baseline']=exported['baselines']['anchored']['metrics']
                state['completed'].append(done)
                state['elapsed_seconds']=used();started=time.monotonic()
                write_json(state_path,state)
            if kind=='overfit' and done['metrics']['ade_m']>=1.:
                raise RuntimeError('32-clip overfit gate failed; debug before launching full runs')
            if kind in ('residual','global') and top==0 and seed==42:
                baseline=done['anchored_baseline'];m=done['metrics']
                if m['ade_m']<=.9*baseline['ade_m'] and m['fde_m']<=1.05*baseline['fde_m']:
                    # Replicate the SAME initialization recipe across seeds, then a new fine-tuning stage.
                    jobs.extend([(kind,43,0,None),(kind,44,0,None),(kind,42,2,done['checkpoint'])])
            if kind not in ('prior','oracle','overfit') and done['metrics']['ade_m']<2 and done['metrics']['fde_m']<6:
                state['validation_target_observed']=done
                # Continue queued replication runs, never automatically inspect test.
        state['status']='validation_target_observed' if state.get('validation_target_observed') else 'budget_or_queue_complete'
        append_event('research_campaign',state['status'],completed=state['completed'],next_action='Inspect source-group intervals, oracle/prior gap, and plan next branch. Test stays locked.')
    except BaseException as exc:
        state['status']='stopped';state['reason']=repr(exc)
        append_event('research_campaign','stopped',reason=repr(exc))
        raise
    finally:
        state['elapsed_seconds']=used()
        write_json(state_path,state)


if __name__=='__main__': main()
