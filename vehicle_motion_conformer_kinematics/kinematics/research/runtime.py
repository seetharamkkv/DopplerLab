"""Bridge existing checkpoints to new decoders without changing baseline classes."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .geometry import integrate, radial_cues
from .heads import TrajectoryHead, CueDecoder
from .structured import SmoothResidualHead,PolarOracleHead
from .closure import SmoothResidualClosureHead
from .io import sha256


class ResearchModel(nn.Module):
    def __init__(self, base_checkpoint, config, device):
        super().__init__()
        from ..run import model_from_checkpoint
        self.config = config
        self.mode = config['kind']
        self.foundation = None
        if config.get('foundation_adapter'):
            from .foundation import FoundationBranch
            self.foundation = FoundationBranch(config['foundation_adapter'],config['foundation_sha256'],
                config['foundation_dim'],config['foundation_sample_rate'],config['train_foundation'])
        self.base = None
        self.captured = None
        if self.mode == 'polar_oracle':
            self.head=PolarOracleHead(config['controls'],config['width'],config['layers'])
        elif self.mode in ('oracle', 'prior','polar_oracle'):
            self.head = CueDecoder(config['controls'], config['width'], self.mode == 'oracle')
        else:
            self.base = model_from_checkpoint(base_checkpoint, device)
            self.base.encoder.register_forward_hook(self._capture)
            if self.mode == 'smooth_residual_closure':
                self.head = SmoothResidualClosureHead(
                    self.base.settings['hidden'], config['controls'], config['width'], config['layers'],
                    steps=config['steps'],
                    external_dim=config.get('external_dim', 0) + config.get('foundation_dim', 0),
                    primitives=config['primitives'], feat_in=self.base.feat_in)
            else:
                head_class=SmoothResidualHead if self.mode=='smooth_residual' else TrajectoryHead
                positional=[self.base.settings['hidden'],config['controls'],config['width'],config['layers']]
                if self.mode!='smooth_residual': positional.append(self.mode)
                self.head=head_class(*positional,steps=config['steps'],
                    external_dim=config.get('external_dim',0)+config.get('foundation_dim',0),primitives=config['primitives'])
        self.to(device)
        self.set_trainable(config.get('unfreeze_top', 0))

    def _capture(self, module, inputs, output):
        self.captured = output[0].transpose(1, 2)

    def set_trainable(self, top):
        self.top_layers = []
        if self.base is None:
            if top:
                raise ValueError('No encoder in oracle/prior diagnostic')
            return
        self.base.requires_grad_(False)
        if top:
            layers = getattr(self.base.encoder, 'layers', None)
            if layers is None or top > len(layers):
                raise ValueError('Cannot locate requested NeMo encoder.layers; inspect encoder before unfreezing')
            self.top_layers = list(layers[-top:])
            for layer in self.top_layers:
                layer.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        if self.base is not None:
            self.base.eval()  # Frozen dropout and normalization remain fixed.
            for layer in self.top_layers:
                layer.train(mode)
        return self

    def forward(self, target, external=None, shuffled_audio=None):
        t, p0 = target['times'], target['p0']
        if self.mode in ('oracle', 'prior','polar_oracle'):
            r, vr = radial_cues(target['position'], target['velocity'])
            return self.head(t, p0, r, vr), {}
        x = target['x'] if shuffled_audio is None else shuffled_audio
        with torch.set_grad_enabled(self.training and bool(self.top_layers)):
            raw, _ = self.base(x[None], p0[None])
            z = self.captured[0]
            self.captured = None
            out = {k: v[0] for k, v in raw.items() if k != 'logits'}
        if len(z) != len(t):
            raise ValueError('Encoder/frame length mismatch; do not silently interpolate labels')
        integrated = integrate(out['velocity'], t, p0)
        if self.foundation is not None:
            foundation_features = self.foundation(target['waveform'],t)
            external = foundation_features if external is None else torch.cat((external,foundation_features),-1)
        if self.mode == 'smooth_residual_closure':
            refined = self.head(z, out['direct_position'], integrated, p0, t, external, x=x)
        else:
            refined = self.head(z, out['direct_position'], integrated, p0, t, external)
        baseline = dict(direct=out['direct_position'], integrated=integrated,
                        anchored=p0+out['direct_position']-out['direct_position'][0])
        return refined, baseline


def external_features(root, relative, times, dimension):
    if not dimension:
        return None
    if root is None:
        raise ValueError('External feature directory is required')
    path = Path(root)/relative/'features.npz'
    with np.load(path, allow_pickle=False) as f:
        values, ts = f['features'], f['times']
        if values.shape != (len(times), dimension) or not np.isfinite(values).all():
            raise ValueError(f'External feature shape/content error: {path}')
        if not np.allclose(ts, times.detach().cpu().numpy(), atol=1e-6, rtol=0):
            raise ValueError(f'External feature timing mismatch: {path}')
    return torch.as_tensor(values, device=times.device, dtype=times.dtype)


def restore(path, device, external_root=None):
    cp = torch.load(path, map_location='cpu', weights_only=True)
    base_path = Path(cp['base_path'])
    if sha256(base_path) != cp['base_sha256']:
        raise ValueError('Base checkpoint changed since this run')
    base = torch.load(base_path, map_location='cpu', weights_only=True)
    model = ResearchModel(base, cp['config'], device)
    model.head.load_state_dict(cp['head'])
    if cp.get('foundation_state') is not None:
        model.foundation.load_state_dict(cp['foundation_state'])
    if cp.get('base_state') is not None:
        model.base.load_state_dict(cp['base_state'])
    return model, cp, base
