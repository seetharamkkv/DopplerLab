"""Differentiable spline geometry and metrics, independent of NeMo."""
import numpy as np
import torch
from scipy.interpolate import BSpline


def basis(times, controls=16):
    if controls < 4 or times.ndim != 1 or len(times) < 3:
        raise ValueError('Cubic splines need >=4 controls and >=3 timestamps')
    if not torch.isfinite(times).all() or not torch.all(times[1:] > times[:-1]):
        raise ValueError('Timestamps must be finite and increasing')
    t = times.detach().double().cpu().numpy()
    duration = t[-1] - t[0]
    tau = (t-t[0])/duration
    knots = np.r_[np.zeros(4), np.linspace(0, 1, controls-2)[1:-1], np.ones(4)]
    spline = BSpline(knots, np.eye(controls), 3)
    b = torch.as_tensor(spline(tau), device=times.device, dtype=times.dtype)
    db = torch.as_tensor(spline.derivative(1)(tau)/duration, device=times.device, dtype=times.dtype)
    ddb = torch.as_tensor(spline.derivative(2)(tau)/duration**2, device=times.device, dtype=times.dtype)
    return b, db, ddb


def weights(times):
    dt = times.diff()
    w = torch.cat((dt[:1]/2, (dt[:-1]+dt[1:])/2, dt[-1:]/2))
    return w/(times[-1]-times[0])


def integrate(v, times, p0):
    d = (v[1:]+v[:-1])*.5*times.diff()[:, None]
    return torch.cat((p0[None], p0[None]+d.cumsum(0)))


def derivative(p, times):
    # Nonuniform grids are supported. Differentiation is only for predictions/diagnostics.
    return torch.gradient(p, spacing=(times,), dim=(0,), edge_order=1)[0]


def fit_controls(position, times, controls=16):
    b, _, _ = basis(times, controls)
    # Fix first coefficient to p0 exactly; clamped cubic basis is one-hot at t0.
    p0 = position[0]
    coeff = torch.linalg.lstsq(b[:, 1:].double(),
        (position-b[:, :1]*p0).double()).solution.to(position)
    return torch.cat((p0[None], coeff))


def trajectory_metrics(p, truth, times):
    err = (p-truth).norm(dim=-1)
    w = weights(times)
    radius = truth.norm(dim=-1).clamp_min(1e-6)
    unit = truth/radius[:, None]
    delta = p-truth
    radial = (delta*unit).sum(-1)
    tangent = delta[:, 0]*unit[:, 1]-delta[:, 1]*unit[:, 0]
    result = dict(ade_m=float((err*w).sum()), fde_m=float(err[-1]),
                  radial_mae_m=float((radial.abs()*w).sum()),
                  tangential_mae_m=float((tangent.abs()*w).sum()),
                  endpoint_x_error_m=float(delta[-1, 0].abs()),
                  endpoint_y_error_m=float(delta[-1, 1].abs()))
    for i, section in enumerate(torch.tensor_split(torch.arange(len(times), device=times.device), 4)):
        result[f'quarter_{i+1}_ade_m'] = float((err[section]*w[section]).sum()/w[section].sum())
    return result


def radial_cues(position, velocity):
    r = position.norm(dim=-1).clamp_min(1e-5)
    return r, (position*velocity).sum(-1)/r


def physical_fit(initial, times, p0, ranges=None, radial_speeds=None,
                 range_sigma=None, radial_sigma=None, controls=16, steps=80,
                 fidelity=1., smoothness=.001, radial_weight=1.):
    """Differentiable objective, inference optimizer. Cues MUST be predicted at inference.

    Cues and trajectory must use the SAME clock; this function does not silently
    convert reception labels into emission labels. Missing cues yield spline smoothing.
    """
    b, db, ddb = basis(times, controls)
    coeff = fit_controls(initial.detach(), times, controls)
    tail = torch.nn.Parameter(coeff[1:].clone())
    optimizer = torch.optim.Adam([tail], lr=.08)
    reference = initial.detach()
    w = weights(times)
    for _ in range(steps):
        optimizer.zero_grad()
        c = torch.cat((p0[None], tail))
        p, v, a = b@c, db@c, ddb@c
        loss = fidelity*((p-reference).square().sum(-1)*w).sum()
        loss = loss + smoothness*(a.square().sum(-1)*w).sum()
        r, vr = radial_cues(p, v)
        if ranges is not None:
            sigma = torch.ones_like(r) if range_sigma is None else range_sigma
            loss = loss+radial_weight*(((r-ranges.detach())/sigma.detach().clamp_min(.1)).square()*w).sum()
        if radial_speeds is not None:
            sigma = torch.ones_like(vr) if radial_sigma is None else radial_sigma
            loss = loss+radial_weight*(((vr-radial_speeds.detach())/sigma.detach().clamp_min(.1)).square()*w).sum()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite physical fit')
        loss.backward()
        optimizer.step()
    return (b@torch.cat((p0[None], tail))).detach()
