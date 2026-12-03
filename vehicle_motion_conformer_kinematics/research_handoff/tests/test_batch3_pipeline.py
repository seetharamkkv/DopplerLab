"""End-to-end contract tests with a tiny encoder stub; NOT a NeMo integration claim."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from scipy.io import wavfile
import kinematics

# In the delivered project the original loader is already installed. During bundle
# verification, point TEST_BASELINE_SOURCE to the extracted handoff's kinematics/.
if os.environ.get('TEST_BASELINE_SOURCE'):
    kinematics.__path__.append(os.environ['TEST_BASELINE_SOURCE'])


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection=nn.Linear(1025,12)
        self.layers=nn.ModuleList([nn.Linear(12,12),nn.Linear(12,12)])
    def forward(self,audio_signal,length):
        z=self.projection(audio_signal.transpose(1,2))
        for layer in self.layers: z=torch.tanh(layer(z))
        return z.transpose(1,2),length


class FakeBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=FakeEncoder()
        self.settings={'hidden':12}
        self.feat_in=1025
        self.pos=nn.Linear(12,2)
        self.vel=nn.Linear(12,2)
    def forward(self,x,p0):
        z=self.encoder(audio_signal=x.transpose(1,2),length=torch.tensor([x.shape[1]]))[0].transpose(1,2)
        return dict(direct_position=p0[:,None]+self.pos(z),velocity=self.vel(z),logits=[]),None


@contextlib.contextmanager
def module_stub(name,value):
    old=sys.modules.get(name)
    sys.modules[name]=value
    try: yield
    finally:
        if old is None: sys.modules.pop(name,None)
        else: sys.modules[name]=old


class TinyFoundation(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(1,3)
    def forward(self,waveform: torch.Tensor,sample_rate: torch.Tensor):
        times=torch.arange(waveform.shape[1],device=waveform.device).to(waveform.dtype)/sample_rate
        return self.project(waveform[0,:,None]),times


class Batch3PipelineTests(unittest.TestCase):
    def test_training_resume_exports_pretraining_and_budgeted_tools(self):
        fake=types.ModuleType('kinematics.run')
        def model_from_checkpoint(cp,device):
            m=FakeBase().to(device);m.load_state_dict(cp['model']);return m
        def save(path,cp):
            Path(path).parent.mkdir(parents=True,exist_ok=True);torch.save(cp,path)
        fake.model_from_checkpoint=model_from_checkpoint
        fake.save_checkpoint=save
        fake.data_fingerprint=lambda root:'fixture-fingerprint'
        with tempfile.TemporaryDirectory() as directory,module_stub('kinematics.run',fake):
            previous=Path.cwd();os.chdir(directory)
            try:
                root=Path(directory)/'data';root.mkdir()
                split=dict(train=['clip0','clip1','clip2','clip3'],val=['clip4','clip5'],test=['clip6'])
                from kinematics.data import FEATURES,evaluate_motion
                for i in range(7):
                    sample=root/f'clip{i}';(sample/'metadata').mkdir(parents=True)
                    sr=22050;n=sr
                    wavfile.write(sample/'audio.wav',sr,(np.sin(np.arange(n)*(.02+i*.003))*.1).astype(np.float32))
                    times=np.arange(1+n//512)*512/sr
                    schedule=dict(boundaries_s=[0.,1.1],acceleration_vectors_mps2=[[.1,.05]],
                                  initial_position_m=[-5.,3.],initial_velocity_mps=[2.,.1])
                    state,acc=evaluate_motion(schedule,times)
                    (sample/'metadata/motion.json').write_text(json.dumps(dict(motion=schedule,source_sha256=f'source{i}')))
                    np.save(sample/'metadata/frame_times.npy',times)
                    np.save(sample/'metadata/state_frames.npy',state)
                    np.save(sample/'metadata/accel_frames.npy',acc)
                cp=dict(model=FakeBase().state_dict(),split=split,feature_config=FEATURES,data_fingerprint='fixture-fingerprint')
                base=Path(directory)/'base.pt';torch.save(cp,base)
                def call(module,argv):
                    with patch.object(sys,'argv',[module,*map(str,argv)]),contextlib.redirect_stdout(io.StringIO()):
                        importlib.import_module('kinematics.research.'+module).main()
                out=Path(directory)/'r1'
                common=['--data',root,'--base-checkpoint',base,'--output',out,'--name','fixture','--width','16','--layers','1','--controls','4','--epochs','2','--device','cpu']
                call('train',common)
                initial=torch.load(out/'last.pt',weights_only=True)
                new_checkpoints=[]
                for new_kind in ('polar_oracle','smooth_residual'):
                    new_out=Path(directory)/new_kind
                    new_args=common.copy();new_args[new_args.index('--output')+1]=new_out
                    new_args[new_args.index('--epochs')+1]='1'
                    call('train',new_args+['--kind',new_kind])
                    checkpoint=new_out/'best.pt';new_checkpoints.append(checkpoint)
                    saved=torch.load(checkpoint,weights_only=True)
                    self.assertEqual(saved['diagnostic_only'],new_kind=='polar_oracle')
                    self.assertIn('source_groups',json.loads((new_out/'val_metrics.json').read_text()))
                    call('evaluate',['--data',root,'--checkpoint',checkpoint,'--output',new_out/'val_export'])
                matched=Path(directory)/'matched_audit'
                call('batch3_audit',['--data',root,'--base-checkpoint',base,'--research-checkpoints',*new_checkpoints,'--controls','4','--output',matched])
                report=json.loads((matched/'metrics.json').read_text())
                self.assertEqual(report['partition'],'val')
                self.assertIn('oracle_residual_fit',report['diagnostic_only_models'])
                polar=next(value for name,value in report['models'].items() if name.startswith('research_0'))
                self.assertLess(polar['metrics']['range_mae_m'],1e-5)
                self.assertEqual(initial['epoch'],2)
                self.assertGreater(initial['optimizer_steps'],0)
                self.assertIsNone(initial['base_state'])
                argv=common.copy();argv[argv.index('--epochs')+1]='3'
                call('train',argv+['--resume-run',out/'last.pt'])
                resumed=torch.load(out/'last.pt',weights_only=True)
                self.assertEqual(resumed['epoch'],3)
                self.assertGreater(resumed['optimizer_steps'],initial['optimizer_steps'])
                # Uninterrupted replay must match a resumed stage exactly on CPU.
                continuous=Path(directory)/'continuous'
                argv2=argv.copy();argv2[argv2.index('--output')+1]=continuous
                call('train',argv2)
                replay=torch.load(continuous/'last.pt',weights_only=True)
                for key,value in replay['head'].items():
                    torch.testing.assert_close(value,resumed['head'][key],rtol=0,atol=0)
                val=Path(directory)/'val'
                train=Path(directory)/'train'
                call('evaluate',['--data',root,'--checkpoint',out/'best.pt','--output',val])
                call('evaluate',['--data',root,'--checkpoint',out/'best.pt','--output',train,'--partition','train'])
                call('postprocess',['calibrate','--train-export',train,'--val-export',val,'--output',Path(directory)/'calibration.json'])
                fine=Path(directory)/'fine'
                fin=common.copy();fin[fin.index('--output')+1]=fine;fin[fin.index('--epochs')+1]='1'
                call('train',fin+['--init-head',out/'best.pt','--unfreeze-top','1'])
                self.assertIsNotNone(torch.load(fine/'best.pt',weights_only=True)['base_state'])
                adapter=Path(directory)/'adapter.pt'
                torch.jit.script(TinyFoundation()).save(str(adapter))
                foundation_out=Path(directory)/'foundation'
                foundation_args=common.copy();foundation_args[foundation_args.index('--output')+1]=foundation_out
                foundation_args[foundation_args.index('--epochs')+1]='1'
                call('train',foundation_args+['--foundation-adapter',adapter,'--foundation-dim','3','--foundation-sample-rate','22050','--train-foundation'])
                foundation_cp=torch.load(foundation_out/'best.pt',weights_only=True)
                self.assertIsNotNone(foundation_cp['foundation_state'])
                call('evaluate',['--data',root,'--checkpoint',foundation_out/'best.pt','--output',Path(directory)/'foundation_val'])
                lock=Path(directory)/'lock.json'
                call('freeze',['--checkpoint',out/'best.pt','--output',lock,'--benchmark-status','existing-development-test'])
                call('evaluate',['--data',root,'--checkpoint',out/'best.pt','--output',Path(directory)/'test','--partition','test','--final-lock',lock])
                self.assertTrue(lock.with_suffix('.json.receipt').exists())
                # Label-free deployment and saved calibration must work without metadata access.
                call('predict',[root/'clip4/audio.wav','--p0','-5','3','--checkpoint',out/'best.pt','--output',Path(directory)/'prediction.npz','--postprocess',Path(directory)/'calibration.json'])
                self.assertTrue((Path(directory)/'prediction.npz').exists())
                call('ambiguity',['--data',root,'--checkpoint',base,'--output',Path(directory)/'ambiguity.json'])
                call('postprocess',['ensemble','--val-exports',val,val,'--controls','4','--smoothness-grid','0','--output',Path(directory)/'ensemble.json'])
                call('evaluate',['--data',root,'--checkpoint',out/'best.pt','--ensemble-checkpoints',out/'best.pt','--postprocess',Path(directory)/'ensemble.json','--output',Path(directory)/'ensemble_val'])
                # Fresh final data must be declared and source-disjoint.
                import shutil
                fresh=Path(directory)/'fresh';shutil.copytree(root/'clip6',fresh/'clip_fresh')
                meta=json.loads((fresh/'clip_fresh/metadata/motion.json').read_text());meta['source_sha256']='new_source'
                (fresh/'clip_fresh/metadata/motion.json').write_text(json.dumps(meta))
                fresh_lock=Path(directory)/'fresh_lock.json'
                call('freeze',['--checkpoint',out/'best.pt','--output',fresh_lock,'--benchmark-status','fresh-source-holdout','--fresh-data',fresh])
                call('evaluate',['--data',fresh,'--fresh-data','--checkpoint',out/'best.pt','--output',Path(directory)/'fresh_final','--partition','test','--final-lock',fresh_lock])
                with self.assertRaises(FileExistsError):
                    call('evaluate',['--data',root,'--checkpoint',out/'best.pt','--output',Path(directory)/'second_test','--partition','test','--final-lock',lock])
                call('audit',['--data',root,'--checkpoint',base,'--output',Path(directory)/'audit.json','--controls','4'])
                call('pretrain',['--data',root,'--base-checkpoint',base,'--output',Path(directory)/'ssl','--name','ssl_fixture','--epochs','1','--batch-clips','2'])
                self.assertTrue((Path(directory)/'ssl/best_encoder.pt').exists())
                events=[json.loads(line) for line in Path('runs/drift_ablation_manifest.jsonl').read_text().splitlines()]
                self.assertTrue(any(event['status']=='complete' for event in events))
            finally:
                os.chdir(previous)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
