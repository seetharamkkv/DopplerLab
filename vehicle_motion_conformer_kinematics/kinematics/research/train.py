"""New-stage training. --epochs always means NEW stage epochs; resume is explicit."""
import argparse
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from .geometry import trajectory_metrics, fit_controls
from .heads import TrajectoryHead
from .io import append_event, write_json, sha256, split_hash, validate_split, mean_metrics, provenance
from .losses import objective, DEFAULT
from .closure import CLOSURE_LOSS_DEFAULT, closure_objective, closure_clip_metrics
from .runtime import ResearchModel, external_features


def tensor_target(root, relative, cfg, device, cache=None, foundation_rate=0):
    from ..data import load
    target = {k: torch.as_tensor(v, device=device, dtype=torch.float32)
            for k, v in load(root/relative, cfg, cache).items()}
    if foundation_rate:
        from ..data import read_wav
        target['waveform'] = torch.tensor(read_wav(root/relative/'audio.wav',foundation_rate),device=device)
    return target


def fit_primitives(model, base, root, device):
    from scipy.cluster.vq import kmeans2
    vectors = []
    for path in base['split']['train']:
        target = tensor_target(root, path, base['feature_config'], device)
        p = target['position']-target['p0']
        vectors.append(fit_controls(p, target['times'], model.config['controls']).detach().cpu().numpy().reshape(-1))
    # Train-only labels and reproducible deterministic initialization.
    if len(vectors) < model.config['primitives']:
        raise ValueError('Not enough training trajectories for primitive bank')
    bank, _ = kmeans2(np.asarray(vectors, dtype=np.float64), model.config['primitives'],
                      iter=40, minit='++', seed=42)
    if not np.isfinite(bank).all():
        raise RuntimeError('Invalid primitive fit')
    model.head.set_primitives(torch.as_tensor(bank.reshape(-1, model.config['controls'], 2), device=device, dtype=torch.float32))


def epoch(model, paths, base, args, optimizer=None):
    from ..data import info
    training = optimizer is not None
    model.train(training)
    records, totals = [], {}
    if training:
        optimizer.zero_grad(set_to_none=True)
    for index, path in enumerate(paths):
        target = tensor_target(args.data, path, base['feature_config'], args.device, args.feature_cache, args.foundation_sample_rate if args.foundation_adapter else 0)
        ext = external_features(args.external_features, path, target['times'], args.external_dim)
        with torch.set_grad_enabled(training):
            out, _ = model(target, ext)
            label = None
            if args.kind == 'primitive':
                c = fit_controls(target['position']-target['p0'], target['times'], args.controls)
                label = (model.head.primitive_bank-c).square().mean((1,2)).argmin()
            if args.kind == 'smooth_residual_closure':
                loss, terms = closure_objective(out, target, model.head, args.loss_config, agree_detach_backward=True)
            else:
                loss, terms = objective(out, target, model.head, args.loss_config, label)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss: {path}')
            if training:
                start = (index//args.accumulation)*args.accumulation
                size = min(args.accumulation, len(paths)-start)
                (loss/size).backward()
                if (index+1)%args.accumulation == 0 or index+1 == len(paths):
                    if args.kind == 'smooth_residual_closure':
                        fwd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('head.backward.')]
                        bwd_params = [p for p in model.head.backward.parameters() if p.requires_grad]
                        norm_fwd = torch.nn.utils.clip_grad_norm_(fwd_params, 1.)
                        norm_bwd = torch.nn.utils.clip_grad_norm_(bwd_params, 1.)
                        if not (torch.isfinite(norm_fwd) and torch.isfinite(norm_bwd)):
                            raise RuntimeError('Nonfinite gradient')
                    else:
                        parameters = [p for p in model.parameters() if p.requires_grad]
                        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
                        if not torch.isfinite(norm):
                            raise RuntimeError('Nonfinite gradient')
                    if args.current_step == 0:
                        gradients = [p.grad for p in model.head.parameters() if p.grad is not None]
                        if not gradients or not any(bool(g.abs().max() > 0) for g in gradients):
                            raise RuntimeError('Head has no nonzero gradient')
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    args.current_step += 1
            clip_metrics = closure_clip_metrics({k: v.detach() for k, v in out.items()}, target) if args.kind == 'smooth_residual_closure' else trajectory_metrics(out['position'].detach(), target['position'], target['times'])
            record = dict(path=path, source_sha256=info(args.data/path)['source_sha256'],
                          metrics=clip_metrics)
            records.append(record)
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.)+float(value.detach())
    return dict(metrics=mean_metrics(records), losses={k: v/len(records) for k,v in totals.items()}, clips=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--base-checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--kind', choices=['residual','global','primitive','iterative','diffusion','oracle','prior','polar_oracle','smooth_residual','smooth_residual_closure'], default='residual')
    p.add_argument('--controls', type=int, default=16)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--primitives', type=int, default=8)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--encoder-lr', type=float, default=1e-5)
    p.add_argument('--accumulation', type=int, default=4)
    p.add_argument('--unfreeze-top', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--init-head', type=Path, help='New stage from research checkpoint; reset optimizer/selection')
    p.add_argument('--resume-run', type=Path, help='Resume interrupted identical stage, including optimizer and RNG')
    p.add_argument('--pretrained-encoder', type=Path)
    p.add_argument('--external-features', type=Path)
    p.add_argument('--external-dim', type=int, default=0)
    p.add_argument('--foundation-adapter',type=Path)
    p.add_argument('--foundation-dim',type=int,default=0)
    p.add_argument('--foundation-sample-rate',type=int,default=16000)
    p.add_argument('--train-foundation',action='store_true')
    p.add_argument('--foundation-lr',type=float,default=1e-6)
    p.add_argument('--feature-cache', type=Path, default=Path('runs/research_feature_cache'))
    p.add_argument('--overfit-clips', type=int, default=0, help='Training-only debug; NOT model selection')
    p.add_argument('--loss-weight', action='append', default=[])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if min(args.epochs, args.patience, args.accumulation) < 1 or args.controls < 4 or args.width<4 or args.width%4 or min(args.layers,args.steps,args.primitives,args.foundation_sample_rate)<1 or args.unfreeze_top<0 or min(args.lr,args.encoder_lr,args.foundation_lr)<=0:
        p.error('Invalid positive hyperparameter or width not divisible by four')
    if args.init_head and args.resume_run:
        p.error('Choose init-head or resume-run')
    if args.output.exists() and not args.resume_run:
        p.error('Use a NEW output directory; existing runs are immutable')
    if args.overfit_clips < 0:
        p.error('Invalid overfit clip count')
    args.data = args.data.expanduser().resolve()
    args.base_checkpoint = args.base_checkpoint.expanduser().resolve()
    base_losses = CLOSURE_LOSS_DEFAULT if args.kind == 'smooth_residual_closure' else DEFAULT
    args.loss_config = dict(base_losses)
    for item in args.loss_weight:
        key, value = item.split('=', 1)
        if key not in base_losses or not np.isfinite(float(value)) or float(value)<0:
            p.error('Invalid loss override')
        args.loss_config[key] = float(value)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if bool(args.foundation_adapter) != bool(args.foundation_dim) or (args.train_foundation and not args.foundation_adapter):
        p.error('Foundation adapter requires dimension; training requires adapter')
    if args.foundation_adapter and args.kind in ('oracle','prior','polar_oracle'):
        p.error('Oracle/prior cannot use foundation audio')
    if args.foundation_adapter:
        args.foundation_adapter = str(args.foundation_adapter.resolve())
    config = {key: getattr(args,key) for key in ('kind','controls','width','layers','steps','primitives','unfreeze_top','external_dim')}
    config.update({key: getattr(args,key) for key in ('foundation_adapter','foundation_dim','foundation_sample_rate','train_foundation')})
    config['foundation_sha256'] = sha256(args.foundation_adapter) if args.foundation_adapter else None
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    fields = dict(command=sys.argv, config=config, losses=args.loss_config, seed=args.seed,
                  output=str(args.output), base_sha256=sha256(args.base_checkpoint), provenance=provenance())
    append_event(args.name, 'started', **fields)
    try:
        from ..run import data_fingerprint, save_checkpoint
        base = torch.load(args.base_checkpoint, map_location='cpu', weights_only=True)
        if data_fingerprint(args.data) != base['data_fingerprint']:
            raise ValueError('Dataset fingerprint differs from base checkpoint')
        group_counts = validate_split(base, args.data)
        from ..data import info
        development_source_hashes = sorted({info(args.data/path)['source_sha256'] for paths in base['split'].values() for path in paths})
        write_json(args.output/'split.json', base['split'])
        model = ResearchModel(base, config, args.device)
        init = args.init_head or args.resume_run
        saved = None
        if init:
            saved = torch.load(init, map_location='cpu', weights_only=True)
            if saved['base_sha256'] != fields['base_sha256'] or saved['split_hash'] != split_hash(base['split']):
                raise ValueError('Research checkpoint base/split differs')
            allow_smooth_to_closure = (args.kind == 'smooth_residual_closure' and saved['config']['kind'] == 'smooth_residual' and not args.resume_run)
            for key in config:
                if key in ('unfreeze_top','train_foundation'):
                    continue
                if key == 'kind' and allow_smooth_to_closure:
                    continue
                if saved['config'][key] != config[key]:
                    raise ValueError(f'Head configuration differs: {key}')
            if allow_smooth_to_closure:
                missing, unexpected = model.head.load_state_dict(saved['head'], strict=False)
                if unexpected or not all(k.startswith('backward.') for k in missing):
                    raise ValueError(f'Unexpected smooth->closure init keys: missing={missing}, unexpected={unexpected}')
            else:
                model.head.load_state_dict(saved['head'])
            if saved.get('foundation_state') is not None:
                model.foundation.load_state_dict(saved['foundation_state'])
            if saved.get('base_state') is not None:
                model.base.load_state_dict(saved['base_state'])
        elif args.kind == 'primitive':
            fit_primitives(model, base, args.data, args.device)
        if args.pretrained_encoder:
            if init or model.base is None:
                raise ValueError('Pretraining initialization requires a new audio model stage')
            pre = torch.load(args.pretrained_encoder, map_location='cpu', weights_only=True)
            if pre['split_hash'] != split_hash(base['split']) or pre['base_sha256'] != fields['base_sha256']:
                raise ValueError('Pretraining base/split mismatch')
            model.base.encoder.load_state_dict(pre['encoder'])
        groups = [dict(params=list(model.head.parameters()), lr=args.lr)]
        if model.base is not None:
            trainable = [q for q in model.base.parameters() if q.requires_grad]
            if trainable:
                groups.append(dict(params=trainable, lr=args.encoder_lr))
        if model.foundation is not None and args.train_foundation:
            parameters=[q for q in model.foundation.parameters() if q.requires_grad]
            if not parameters: raise ValueError('Adapter has no trainable parameters')
            groups.append(dict(params=parameters,lr=args.foundation_lr))
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=.5)
        train_paths = list(base['split']['train'])
        val_paths = base['split']['val']
        if args.overfit_clips:
            train_paths = train_paths[:args.overfit_clips]
            val_paths = train_paths
        best, bad, start = float('inf'), 0, 0
        args.current_step = 0
        history = []
        if args.resume_run:
            if saved['config'] != config or saved['loss_config'] != args.loss_config or saved['seed'] != args.seed:
                raise ValueError('Resume requires identical stage configuration')
            current_training = dict(lr=args.lr,encoder_lr=args.encoder_lr,accumulation=args.accumulation,
                                    overfit_clips=args.overfit_clips, external_features=str(args.external_features),foundation_lr=args.foundation_lr)
            if saved['training_config'] != current_training:
                raise ValueError('Resume training configuration differs')
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            start, best, bad = saved['epoch'], saved['best_score'], saved['bad_epochs']
            args.current_step = saved['optimizer_steps']
            history = saved['history']
            torch.set_rng_state(saved['torch_rng'])
            random.setstate(saved['python_rng'])
            if torch.cuda.is_available() and saved.get('cuda_rng'):
                torch.cuda.set_rng_state_all(saved['cuda_rng'])
            if not (args.output/'best.pt').exists():
                raise ValueError('Resume in original directory containing best.pt')
        before = {k: v.detach().clone() for k,v in model.head.state_dict().items() if v.is_floating_point()}
        for index in range(start, args.epochs):
            train_paths = list(base['split']['train'])[:args.overfit_clips] if args.overfit_clips else list(base['split']['train'])
            random.Random(args.seed+index).shuffle(train_paths)
            tr = epoch(model, train_paths, base, args, optimizer)
            val = epoch(model, val_paths, base, args)
            ade, fde = val['metrics']['ade_m'], val['metrics']['fde_m']
            score = ade/2+fde/6
            scheduler.step(score)
            improved = score < best
            if improved:
                best, bad = score, 0
            else:
                bad += 1
            history.append(dict(epoch=index+1, train={k:v for k,v in tr.items() if k!='clips'},
                                val={k:v for k,v in val.items() if k!='clips'}, score=score,
                                optimizer_steps=args.current_step, lr=[g['lr'] for g in optimizer.param_groups]))
            training_config = dict(lr=args.lr,encoder_lr=args.encoder_lr,accumulation=args.accumulation,
                                   overfit_clips=args.overfit_clips,external_features=str(args.external_features),foundation_lr=args.foundation_lr)
            cp = dict(architecture='doppler_research_v1', config=config, head=model.head.state_dict(),
                      base_state=model.base.state_dict() if model.base is not None and (args.unfreeze_top or args.pretrained_encoder or (saved and saved.get('base_state') is not None)) else None,
                      foundation_state=model.foundation.state_dict() if model.foundation is not None else None,
                      base_path=str(args.base_checkpoint), base_sha256=fields['base_sha256'],
                      split_hash=split_hash(base['split']), data_fingerprint=base['data_fingerprint'],
                      development_source_hashes=development_source_hashes,
                      loss_config=args.loss_config, epoch=index+1, best_score=best, bad_epochs=bad,
                      history=history, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                      optimizer_steps=args.current_step, torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                      python_rng=random.getstate(), seed=args.seed, training_config=training_config,
                      diagnostic_only=args.kind in ('oracle','prior','polar_oracle') or bool(args.overfit_clips),
                      selection='val_ade/2 + val_fde/6', provenance=fields['provenance'])
            save_checkpoint(args.output/'last.pt', cp)
            if improved:
                save_checkpoint(args.output/'best.pt', cp)
                summary_keys = [k for k in ('ade_m','fde_m','initial_error_m','backward_p0_error_m','backward_endpoint_error_m','backward_ade_m','branch_disagreement_m') if k in val['clips'][0]['metrics']]
                write_json(args.output/'val_metrics.json', dict(partition='train-debug' if args.overfit_clips else 'val',
                    metrics=val['metrics'], clips=val['clips'], checkpoint_epoch=index+1,
                    source_groups={group:{key:float(np.mean([r['metrics'][key] for r in val['clips'] if r['source_sha256']==group])) for key in summary_keys} for group in sorted({r['source_sha256'] for r in val['clips']})}))
            write_json(args.output/'history.json', history)
            append_event(args.name, 'epoch_finished', epoch=index+1, optimizer_steps=args.current_step,
                         validation=val['metrics'], score=score)
            print(json.dumps(history[-1]), flush=True)
            if bad >= args.patience:
                break
        changed = any(not torch.equal(before[k], model.head.state_dict()[k]) for k in before)
        if not changed and start < args.epochs:
            raise RuntimeError('No head parameters changed')
        append_event(args.name, 'complete', seconds=time.monotonic()-started,
            optimizer_steps=args.current_step, trained_epochs=len(history)-start, group_counts=group_counts,
            checkpoint_sha256=sha256(args.output/'best.pt'), best_validation=json.loads((args.output/'val_metrics.json').read_text())['metrics'])
    except BaseException as exc:
        append_event(args.name, 'failed', error=repr(exc), seconds=time.monotonic()-started)
        raise


if __name__ == '__main__':
    main()
