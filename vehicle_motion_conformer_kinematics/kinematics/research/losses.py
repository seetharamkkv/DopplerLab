"""Losses match time-weighted Euclidean ADE/FDE; all terms are logged separately."""
import torch
import torch.nn.functional as F
from .geometry import weights, radial_cues, trajectory_metrics

DEFAULT = dict(ade=1., fde=.25, displacement=.1, velocity=.02, radial=.05,
               primitive=.1, diffusion=.1)


def objective(output, target, head=None, config=None, primitive_label=None):
    cfg = DEFAULT if config is None else config
    p, t = output['position'], target['times']
    true, v = target['position'], target['velocity']
    w = weights(t)
    terms = dict(ade=((p-true).norm(dim=-1)*w).sum(), fde=(p[-1]-true[-1]).norm())
    dt = t.diff().median()
    displacements = []
    for seconds in (.5, 1., 2.):
        k = max(1, round(seconds/float(dt)))
        if k < len(t):
            d = (p[k:]-p[:-k])-(true[k:]-true[:-k])
            displacements.append(d.norm(dim=-1).mean()/10)
    terms['displacement'] = torch.stack(displacements).mean() if displacements else p.sum()*0
    terms['velocity'] = F.smooth_l1_loss(output['velocity']/10, v/10)
    if 'range' in output:
        r, vr = radial_cues(true, v)
        # Gaussian likelihood in normalized cue units, with learned uncertainty.
        errors = torch.stack(((output['range']-r)/25, (output['radial_speed']-vr)/10), -1)
        logs = output['log_sigma']
        terms['radial'] = ((.5*errors.square()*torch.exp(-2*logs)+logs).mean(-1)*w).sum()
    if primitive_label is not None:
        terms['primitive'] = F.cross_entropy(output['primitive_logits'][None], primitive_label[None])
    if head is not None and getattr(head, 'kind', None) == 'diffusion':
        terms['diffusion'] = head.diffusion_loss(output, true, t)
    total = sum(cfg.get(k, 0)*value for k, value in terms.items())
    return total, terms
