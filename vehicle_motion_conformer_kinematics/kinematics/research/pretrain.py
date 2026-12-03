"""Train-only masked spectral + contrastive + simulator radial-cue pretraining.

No pitch shifting/time stretching. Optional exact-trajectory cross-source pairs
must be verified from analytical labels before being admitted as positives.
"""
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import radial_cues
from .io import append_event, write_json, sha256, split_hash, validate_split
from .train import tensor_target


def mask_view(x, generator=None):
    time_mask = torch.rand(len(x), device=x.device, generator=generator) < .15
    frequency_mask = torch.rand(x.shape[-1], device=x.device, generator=generator) < .06
    mask = time_mask[:,None] | frequency_mask[None,:]
    return x.masked_fill(mask, 0), mask


def contrastive(a, b, temperature=.1):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a@b.T/temperature
    labels = torch.arange(len(a), device=a.device)
    return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--base-checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-clips',type=int,default=4)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--pairs',type=Path,help='JSON mapping exact-trajectory training pairs from different sources')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    if a.output.exists() or a.batch_clips < 2 or a.epochs < 1 or a.lr <= 0:
        p.error('New output, batch >=2, positive epochs/lr required')
    a.data = a.data.resolve()
    a.output.mkdir(parents=True)
    append_event(a.name,'started',command=sys.argv,method='masked+contrastive+radial')
    try:
        from ..run import model_from_checkpoint, data_fingerprint, save_checkpoint
        from ..data import info
        base = torch.load(a.base_checkpoint,map_location='cpu',weights_only=True)
        if data_fingerprint(a.data) != base['data_fingerprint']:
            raise ValueError('Dataset fingerprint mismatch')
        validate_split(base,a.data)
        pairs = json.loads(a.pairs.read_text()) if a.pairs else {}
        for left,right in pairs.items():
            if left not in base['split']['train'] or right not in base['split']['train']:
                raise ValueError('Pair outside training partition')
            dl = tensor_target(a.data,left,base['feature_config'],a.device)
            dr = tensor_target(a.data,right,base['feature_config'],a.device)
            if dl['times'].shape != dr['times'].shape or not torch.allclose(dl['times'],dr['times']) or not torch.allclose(dl['position'],dr['position'],atol=1e-4) or not torch.allclose(dl['velocity'],dr['velocity'],atol=1e-4):
                raise ValueError('Cross-source pair does not have identical trajectory/timestamps')
            if info(a.data/left)['source_sha256'] == info(a.data/right)['source_sha256']:
                raise ValueError('Cross-source pair uses same source')
        torch.manual_seed(a.seed)
        random.seed(a.seed)
        model = model_from_checkpoint(base,a.device)
        model.requires_grad_(False)
        model.encoder.requires_grad_(True)
        captured = {}
        def capture(module, inputs, output):
            captured['z'] = output[0].transpose(1,2)[0]
        hook = model.encoder.register_forward_hook(capture)
        width = model.settings['hidden']
        reconstruct = nn.Linear(width,model.feat_in).to(a.device)
        project = nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,64)).to(a.device)
        cue = nn.Linear(width,2).to(a.device)
        params = [q for q in model.parameters() if q.requires_grad]+list(reconstruct.parameters())+list(project.parameters())+list(cue.parameters())
        optimizer = torch.optim.AdamW(params,lr=a.lr,weight_decay=1e-4)
        best = float('inf')
        history = []
        def run(paths,training,index):
            model.eval()
            model.encoder.train(training)
            reconstruct.train(training)
            project.train(training)
            cue.train(training)
            metrics = []
            generator = torch.Generator(device=a.device).manual_seed(a.seed+index if training else 12345)
            for start in range(0,len(paths),a.batch_clips):
                batch = paths[start:start+a.batch_clips]
                if len(batch)<2:
                    continue
                if training:
                    optimizer.zero_grad(set_to_none=True)
                embeddings = [[],[]]
                losses = []
                with torch.set_grad_enabled(training):
                    for path in batch:
                        target = tensor_target(a.data,path,base['feature_config'],a.device)
                        for view in range(2):
                            sample = tensor_target(a.data,pairs[path],base['feature_config'],a.device) if view and path in pairs and training else target
                            masked, mask = mask_view(sample['x'],generator)
                            model(masked[None],sample['p0'][None])
                            z = captured.pop('z')
                            if len(z)!=len(masked):
                                raise ValueError('Encoder time grid changed')
                            pred = reconstruct(z)
                            reconstruction = (pred-sample['x']).square()[mask].mean()
                            r,vr = radial_cues(sample['position'],sample['velocity'])
                            labels = torch.stack((r/100,vr/10),-1)
                            physical = F.smooth_l1_loss(cue(z),labels)
                            losses.append(reconstruction+.1*physical)
                            embeddings[view].append(project(z.mean(0)))
                    loss = torch.stack(losses).mean()+.1*contrastive(torch.stack(embeddings[0]),torch.stack(embeddings[1]))
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite pretraining objective')
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params,1.)
                        optimizer.step()
                    metrics.append(float(loss.detach()))
            if not metrics:
                raise ValueError('Need at least two clips per train/validation partition')
            return float(np.mean(metrics))
        for index in range(a.epochs):
            paths = list(base['split']['train'])
            random.Random(a.seed+index).shuffle(paths)
            tr = run(paths,True,index)
            val = run(base['split']['val'],False,index)
            history.append(dict(epoch=index+1,train_loss=tr,val_loss=val))
            cp = dict(encoder=model.encoder.state_dict(),split_hash=split_hash(base['split']),
                      base_sha256=sha256(a.base_checkpoint),epoch=index+1,
                      paired_motion_training=bool(pairs),history=history)
            save_checkpoint(a.output/'last_encoder.pt',cp)
            if val<best:
                best=val
                save_checkpoint(a.output/'best_encoder.pt',cp)
            write_json(a.output/'history.json',history)
            append_event(a.name,'epoch_finished',**history[-1])
        hook.remove()
        append_event(a.name,'complete',best_validation_pretraining_loss=best)
    except BaseException as exc:
        append_event(a.name,'failed',error=repr(exc))
        raise


if __name__ == '__main__':
    main()
