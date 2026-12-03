"""Batch-3 feedback includes diagnostics omitted by the first feedback batch."""
import argparse
import json
import zipfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dirs',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Output exists')
    root=Path.cwd().resolve()
    selected=[]
    for item in a.run_dirs:
        item=item.resolve()
        if not item.exists():p.error('Requested feedback input missing: '+str(item))
        if not item.is_relative_to(root):p.error('Run path outside project')
        candidates=item.rglob('*') if item.is_dir() else [item]
        selected += [path for path in candidates if path.is_file() and path.suffix in ('.json','.jsonl','.md','.log')]
    for item in ['runs/DRIFT_ABLATION_LOG.md','runs/drift_ablation_manifest.jsonl','research_handoff/ITERATION_STATE.md']:
        if Path(item).exists():selected.append(Path(item).resolve())
    selected += [p.resolve() for p in Path('kinematics/research').glob('*.py')]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,'x',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(selected)):z.write(path,path.relative_to(root))
        z.writestr('BATCH3_FEEDBACK_NOTE.json',json.dumps(dict(note='Include capacity/ambiguity JSON paths explicitly, plus matched baseline audit and all four run directories. No weights or audio.')))
    print(a.output)


if __name__=='__main__':main()
