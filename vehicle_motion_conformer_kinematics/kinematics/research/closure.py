"""Independent backward reconstruction branch and forward-backward closure losses."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import basis, weights
from .heads import time_features
from .structured import SmoothResidualHead
from .losses import objective, DEFAULT as BASE_LOSS_DEFAULT


CLOSURE_LOSS_DEFAULT = {
    **BASE_LOSS_DEFAULT,
    'backward_ade': 1.0,
    'backward_endpoint': 0.5,
    'backward_p0': 0.5,
    'backward_displacement': 0.1,
    'backward_velocity': 0.02,
    'closure_agreement': 0.0,
}


def time_features_at(query_times, clip_times):
    """Evaluate 7 normalized time features at arbitrary query timestamps on the clip scale."""
    duration = clip_times[-1] - clip_times[0]
    tau = (query_times - clip_times[0]) / duration
    elapsed = (query_times - clip_times[0]) / 10.0
    total = torch.full_like(tau, duration / 10.0)
    return torch.stack((
        tau,
        elapsed,
        total,
        torch.sin(2.0 * math.pi * tau),
        torch.cos(2.0 * math.pi * tau),
        torch.sin(4.0 * math.pi * tau),
        torch.cos(4.0 * math.pi * tau),
    ), -1)


class BackwardBranch(nn.Module):
    """Predicts an absolute endpoint and reverse-time trajectory from audio and timestamps only.

    Never receives p0, forward activations, direct outputs, or integrated outputs.
    Reverse-time displacement is parameterized to be identically zero at the final frame.
    """

    def __init__(self, feat_in=1025, controls=16, width=256, layers=2, bandwidth=0.2):
        super().__init__()
        self.feat_in = feat_in
        self.controls = controls
        self.width = width
        self.bandwidth = bandwidth

        self.spec_norm = nn.LayerNorm(feat_in)
        self.spectral = nn.Sequential(
            nn.Linear(feat_in + 1, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.conv1 = nn.Conv1d(width, width, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(width, width, kernel_size=5, padding=2)
        self.input_proj = nn.Linear(width + 7, width)
        layer = nn.TransformerEncoderLayer(
            width, 4, width * 3, dropout=0.1, batch_first=True, norm_first=True
        )
        self.context = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

        self.endpoint_query = nn.Parameter(torch.randn(1, width) * 0.02)
        self.endpoint_attention = nn.MultiheadAttention(width, 4, dropout=0.0, batch_first=True)
        self.endpoint_head = nn.Sequential(
            nn.Linear(width * 3, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )
        nn.init.zeros_(self.endpoint_head[-1].weight)
        nn.init.zeros_(self.endpoint_head[-1].bias)

        self.queries = nn.Parameter(torch.randn(controls, width) * 0.02)
        self.query_time = nn.Linear(7, width)
        self.motion_attention = nn.MultiheadAttention(width, 4, dropout=0.0, batch_first=True)
        self.motion_head = nn.Linear(width, 2)
        nn.init.zeros_(self.motion_head.weight)
        nn.init.zeros_(self.motion_head.bias)

    def forward(self, x, times):
        if x.ndim != 2 or x.shape[-1] != self.feat_in:
            raise ValueError(f'Expected [T, {self.feat_in}] spectrogram input, got {tuple(x.shape)}')
        if len(x) != len(times):
            raise ValueError('Spectrogram and timestamp lengths differ')

        energy = x.norm(dim=-1, keepdim=True) / 20.0
        spec = self.spectral(torch.cat((self.spec_norm(x), energy), -1))
        conv_in = spec.transpose(0, 1).unsqueeze(0)
        conv_delta = self.conv2(F.silu(self.conv1(F.silu(conv_in)))).squeeze(0).transpose(0, 1)
        spec = spec + conv_delta

        h_in = self.input_proj(torch.cat((spec, time_features(times)), -1))[None]
        h = self.context(h_in)[0]

        ep_tok, _ = self.endpoint_attention(
            self.endpoint_query[None], h[None], h[None], need_weights=False
        )
        ep_feat = torch.cat((ep_tok[0, 0], h.mean(0), h[-1]), -1)
        pred_endpoint = self.endpoint_head(ep_feat) * 50.0

        tau = (times - times[0]) / (times[-1] - times[0])
        center_times_rev = torch.linspace(
            times[-1], times[0], self.controls, device=times.device, dtype=times.dtype
        )
        centers_rev = torch.linspace(
            1.0, 0.0, self.controls, device=times.device, dtype=times.dtype
        )
        q = self.queries + self.query_time(time_features_at(center_times_rev, times))
        bias = -0.5 * ((centers_rev[:, None] - tau[None]) / self.bandwidth).square()
        tokens_rev, _ = self.motion_attention(
            q[None], h[None], h[None], attn_mask=bias, need_weights=False
        )
        raw_coeff = self.motion_head(tokens_rev[0]) * 50.0
        coeff = torch.cat((torch.zeros_like(raw_coeff[:1]), raw_coeff[1:]))

        rev_times = times[-1] - times.flip(0)
        b_rev, db_rev, _ = basis(rev_times, self.controls)
        disp_rev = b_rev @ coeff
        disp_back = disp_rev.flip(0)
        p_back = pred_endpoint[None] + disp_back
        v_back = -(db_rev @ coeff).flip(0)
        return dict(
            backward_position=p_back,
            backward_velocity=v_back,
            backward_endpoint=pred_endpoint,
            backward_displacement=disp_back,
            backward_coefficients=coeff,
        )


class SmoothResidualClosureHead(SmoothResidualHead):
    """Forward SmoothResidualHead paired with an isolated p0-blind BackwardBranch."""

    def __init__(self, encoded_dim, controls=16, width=256, layers=2,
                 steps=3, external_dim=0, primitives=8, feat_in=1025):
        super().__init__(encoded_dim, controls, width, layers, steps, external_dim, primitives)
        self.kind = 'smooth_residual_closure'
        self.feat_in = feat_in
        self.backward = BackwardBranch(feat_in=feat_in, controls=controls, width=width, layers=layers)

    def forward(self, z, direct, integrated, p0, times, external=None, x=None):
        if x is None:
            raise ValueError('SmoothResidualClosureHead requires raw spectrogram x for backward branch')
        out = super().forward(z, direct, integrated, p0, times, external)
        out.update(self.backward(x, times))
        return out


def closure_objective(output, target, head=None, config=None, agree_detach_backward=True):
    """Compute forward supervision, backward supervision, and directional closure agreement."""
    cfg = CLOSURE_LOSS_DEFAULT if config is None else config
    fwd_total, terms = objective(output, target, head, cfg)

    t = target['times']
    true_p = target['position']
    true_v = target['velocity']
    p0 = target['p0']
    w = weights(t)

    p_back = output['backward_position']
    v_back = output['backward_velocity']
    p_end = output['backward_endpoint']

    terms['backward_ade'] = ((p_back - true_p).norm(dim=-1) * w).sum()
    terms['backward_endpoint'] = (p_end - true_p[-1]).norm()
    terms['backward_p0'] = (p_back[0] - p0).norm()

    dt = t.diff().median()
    displacements = []
    for seconds in (0.5, 1.0, 2.0):
        k = max(1, round(seconds / float(dt)))
        if k < len(t):
            d = (p_back[k:] - p_back[:-k]) - (true_p[k:] - true_p[:-k])
            displacements.append(d.norm(dim=-1).mean() / 10.0)
    terms['backward_displacement'] = torch.stack(displacements).mean() if displacements else p_back.sum() * 0.0
    terms['backward_velocity'] = F.smooth_l1_loss(v_back / 10.0, true_v / 10.0)

    ref_back = p_back.detach() if agree_detach_backward else p_back
    terms['closure_agreement'] = ((output['position'] - ref_back).norm(dim=-1) * w).sum()

    extra_keys = (
        'backward_ade',
        'backward_endpoint',
        'backward_p0',
        'backward_displacement',
        'backward_velocity',
        'closure_agreement',
    )
    total = fwd_total + sum(cfg.get(k, 0.0) * terms[k] for k in extra_keys)
    return total, terms


def closure_clip_metrics(output, target):
    """Evaluate forward deciding metrics plus backward and agreement diagnostics."""
    from .geometry import trajectory_metrics
    t = target['times']
    w = weights(t)
    p_fwd = output['position']
    p_back = output['backward_position']
    true_p = target['position']
    m = trajectory_metrics(p_fwd, true_p, t)
    m.update(
        initial_error_m=float((p_fwd[0] - target['p0']).norm()),
        backward_p0_error_m=float((p_back[0] - target['p0']).norm()),
        backward_endpoint_error_m=float((output['backward_endpoint'] - true_p[-1]).norm()),
        backward_ade_m=float(((p_back - true_p).norm(dim=-1) * w).sum()),
        branch_disagreement_m=float(((p_fwd - p_back).norm(dim=-1) * w).sum()),
    )
    return m
