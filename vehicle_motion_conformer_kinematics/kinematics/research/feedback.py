"""Collect a lightweight handoff for the next research iteration, excluding weights/audio."""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dirs',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-mib',type=float,default=64.)
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists')
    root=Path.cwd().resolve()
    candidates=[]
    for directory in a.run_dirs:
        directory=directory.resolve()
        if not directory.is_relative_to(root): p.error('Run directory must be within project')
        candidates += [path for path in directory.rglob('*') if path.is_file() and path.suffix in ('.json','.jsonl','.md','.log')]
    for path in ['AGENT_COLLABORATION_CONTEXT.md','runs/DRIFT_ABLATION_LOG.md','runs/drift_ablation_manifest.jsonl']:
        if Path(path).is_file(): candidates.append(Path(path).resolve())
    candidates += [p.resolve() for p in Path('kinematics/research').glob('*.py')]
    candidates += [p.resolve() for p in Path('research_handoff').glob('*.md')]
    candidates=sorted(set(candidates))
    total=sum(path.stat().st_size for path in candidates)
    if total>a.max_mib*1024**2: p.error('Feedback exceeds size budget; narrow --run-dirs or raise --max-mib')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,'x',zipfile.ZIP_DEFLATED) as z:
        for path in candidates: z.write(path,path.relative_to(root))
        try:
            diff=subprocess.check_output(['git','diff','--','kinematics'],text=True,stderr=subprocess.DEVNULL)
            z.writestr('working_tree_diff.patch',diff)
        except (OSError,subprocess.CalledProcessError): pass
        z.writestr('FEEDBACK_INDEX.json',json.dumps(dict(files=[str(p.relative_to(root)) for p in candidates],
                   exclusions='No checkpoint weights, audio, or prediction arrays included',uncompressed_bytes=total),indent=2))
    print(a.output)


if __name__=='__main__': main()
