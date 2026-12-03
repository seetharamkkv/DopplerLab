import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class CampaignTests(unittest.TestCase):
    def test_bounded_queue_and_restart_never_launch_test(self):
        with tempfile.TemporaryDirectory() as directory:
            previous=Path.cwd();os.chdir(directory)
            try:
                base=Path(directory)/'base.pt';base.write_bytes(b'fixture')
                output=Path(directory)/'campaign'
                commands=[]
                class Process:
                    def __init__(self,command,**kwargs):
                        commands.append(command)
                        module=command[2]
                        def arg(name): return command[command.index(name)+1]
                        dest=Path(arg('--output'))
                        if module.endswith('.audit'):
                            dest.write_text(json.dumps(dict(selected_controls=4)))
                        elif module.endswith('.train'):
                            dest.mkdir(parents=True,exist_ok=True)
                            debug='--overfit-clips' in command
                            metric=dict(ade_m=.5 if debug else 3.,fde_m=1. if debug else 7.)
                            (dest/'val_metrics.json').write_text(json.dumps(dict(metrics=metric)))
                            (dest/'last.pt').write_bytes(b'fixture')
                            (dest/'best.pt').write_bytes(b'fixture')
                        elif module.endswith('.evaluate'):
                            self.assertion='--partition' not in command or arg('--partition')!='test'
                            if not self.assertion: raise AssertionError('Campaign launched test')
                            dest.mkdir(parents=True)
                            (dest/'metrics.json').write_text(json.dumps(dict(baselines=dict(anchored=dict(metrics=dict(ade_m=4.5,fde_m=8.))))))
                    def wait(self,timeout=None): return 0
                module=importlib.import_module('kinematics.research.campaign')
                args=['campaign','--data',directory,'--base-checkpoint',str(base),'--output',str(output),'--max-runs','6','--epochs','2']
                with patch.object(sys,'argv',args),patch.object(module.subprocess,'Popen',Process),contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                    count=len(commands)
                    module.main()
                state=json.loads((output/'campaign_state.json').read_text())
                self.assertEqual(len(state['completed']),6)
                self.assertEqual(len(commands),count)
                self.assertTrue(any('--unfreeze-top' in c for c in commands))
                self.assertTrue(all('--final-lock' not in c for c in commands))
            finally:
                os.chdir(previous)


if __name__=='__main__': unittest.main()
