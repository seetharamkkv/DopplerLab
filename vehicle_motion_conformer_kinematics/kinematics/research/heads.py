"""Full-clip continuous decoders, train-only primitives, and residual diffusion."""
import math
import torch
from torch import nn
from .geometry import basis, derivative, integrate


def time_features(times):
    tau = (times-times[0])/(times[-1]-times[0])
    return torch.stack((tau, (times-times[0])/10, torch.ones_like(tau)*(times[-1]-times[0])/10,
                        torch.sin(2*math.pi*tau), torch.cos(2*math.pi*tau),
                        torch.sin(4*math.pi*tau), torch.cos(4*math.pi*tau)), -1)


class TrajectoryHead(nn.Module):
    """One unpadded clip per forward: no hidden length assumptions or padding leakage."""
    def __init__(self, encoded_dim, controls=16, width=128, layers=2,
                 kind='residual', steps=3, external_dim=0, primitives=8):
        super().__init__()
        if kind not in ('residual', 'global', 'primitive', 'iterative', 'diffusion'):
            raise ValueError(kind)
        self.kind, self.controls, self.steps = kind, controls, steps
        self.input = nn.Linear(encoded_dim+external_dim+17, width)
        layer = nn.TransformerEncoderLayer(width, 4, width*3, dropout=.1,
                                            batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(controls, width)*.02)
        self.attention = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
        self.correction = nn.Linear(width, 2)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.endpoint = nn.Linear(width, 2)
        nn.init.zeros_(self.endpoint.weight)
        nn.init.zeros_(self.endpoint.bias)
        self.radial = nn.Linear(width, 4)  # range, radial velocity, two log sigmas
        self.classifier = nn.Linear(width, primitives)
        self.register_buffer('primitive_bank', torch.zeros(primitives, controls, 2))
        self.register_buffer('primitive_ready', torch.tensor(False))
        self.denoiser = nn.Sequential(nn.Linear(width+3, width), nn.SiLU(), nn.Linear(width, 2))
        self.register_buffer('alpha_bar', torch.cumprod(1-torch.linspace(.0001, .02, 100), 0))

    def encode(self, z, direct, integrated, p0, times, external=None):
        pieces = [z, (direct-p0)/25, (integrated-p0)/25, (direct-integrated)/25,
                  p0[None].expand(len(times), -1)/100, time_features(times)]
        # 2+2+2+2+7 = 15; append current speed magnitude and range.
        pieces += [derivative(direct, times).norm(dim=-1, keepdim=True)/10,
                   direct.norm(dim=-1, keepdim=True)/100]
        if external is not None:
            pieces.append(external)
        h = self.context(self.input(torch.cat(pieces, -1))[None])
        q = self.queries[None].expand(1, -1, -1)
        tokens, _ = self.attention(q, h, h, need_weights=False)
        return h[0], tokens[0]

    def set_primitives(self, bank):
        if bank.shape != self.primitive_bank.shape:
            raise ValueError('Primitive bank shape mismatch')
        self.primitive_bank.copy_(bank)
        self.primitive_ready.fill_(True)

    def forward(self, z, direct, integrated, p0, times, external=None):
        b, db, _ = basis(times, self.controls)
        h, tokens = self.encode(z, direct, integrated, p0, times, external)
        tau = (times-times[0])/(times[-1]-times[0])
        anchored = p0+direct-direct[0]
        coeff = self.correction(tokens)*10
        logits = self.classifier(h.mean(0))
        if self.kind == 'primitive':
            if not bool(self.primitive_ready):
                raise RuntimeError('Fit primitives on training labels before using primitive head')
            primitive = torch.einsum('k,kcd->cd', logits.softmax(-1), self.primitive_bank)
            # Primitive coefficients are p0-relative positions in metres.
            c = primitive+coeff
            p = p0+(b-b[:1])@c
            v = db@c
        elif self.kind == 'global':
            d = self.endpoint(h.mean(0))*25
            shape = (b-b[:1])@coeff
            p = p0+tau[:, None]*d+tau[:, None]*(1-tau[:, None])*shape
            v = derivative(p, times)
        else:
            correction = (b-b[:1])@coeff
            p = anchored+correction
            if self.kind == 'iterative':
                for _ in range(self.steps-1):
                    # Re-encode current estimate, retaining original acoustic context.
                    _, tok = self.encode(z, p, integrated, p0, times, external)
                    p = p+(b-b[:1])@self.correction(tok)*10/self.steps
            if self.kind == 'diffusion' and not self.training:
                # Deterministic DDIM-like conditional residual sampler, fixed zero start.
                # No oracle sample selection; this is one deterministic prediction.
                noise = torch.zeros_like(coeff)
                for i in reversed(range(len(self.alpha_bar))):
                    a = self.alpha_bar[i]
                    phase = torch.full_like(noise[:, :1], i/(len(self.alpha_bar)-1))
                    eps = self.denoiser(torch.cat((tokens, noise, phase), -1))
                    x0 = ((noise-(1-a).sqrt()*eps)/a.sqrt()).clamp(-10, 10)
                    if i:
                        prev = self.alpha_bar[i-1]
                        noise = prev.sqrt()*x0+(1-prev).sqrt()*eps
                    else:
                        noise = x0
                p = p+(b-b[:1])@noise*10
            v = derivative(p, times)
        cues = self.radial(h)
        # Absolute range is positive, radial velocity is signed; sigmas bounded for stability.
        return dict(position=p, velocity=v, tokens=tokens, coefficients=coeff,
                    primitive_logits=logits, range=torch.nn.functional.softplus(cues[:, 0])*25,
                    radial_speed=cues[:, 1]*10, log_sigma=cues[:, 2:].clamp(-3, 4))

    def diffusion_loss(self, output, target_position, times):
        from .geometry import fit_controls
        residual = fit_controls((target_position-output['position'].detach())/10, times, self.controls)
        i = torch.randint(len(self.alpha_bar), (), device=residual.device)
        a = self.alpha_bar[i]
        eps = torch.randn_like(residual)
        noisy = a.sqrt()*residual+(1-a).sqrt()*eps
        phase = torch.full_like(noisy[:, :1], float(i)/(len(self.alpha_bar)-1))
        pred = self.denoiser(torch.cat((output['tokens'], noisy, phase), -1))
        return (pred-eps).square().mean()


class CueDecoder(nn.Module):
    """Prior-only and oracle-radial controls with no acoustic inputs."""
    def __init__(self, controls=16, width=128, oracle=False):
        super().__init__()
        self.oracle, self.controls = oracle, controls
        self.input = nn.Linear(11 if oracle else 9, width)
        layer = nn.TransformerEncoderLayer(width, 4, width*3, dropout=.1,
                                            batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.query = nn.Parameter(torch.randn(controls, width)*.02)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.output = nn.Linear(width, 2)

    def forward(self, times, p0, ranges=None, radial=None):
        f = [time_features(times), p0[None].expand(len(times), -1)/100]
        if self.oracle:
            if ranges is None or radial is None:
                raise ValueError('Oracle decoder requires radial ground truth; diagnostic only')
            f += [ranges[:, None]/100, radial[:, None]/10]
        h = self.net(self.input(torch.cat(f, -1))[None])
        token, _ = self.attention(self.query[None], h, h, need_weights=False)
        c = self.output(token[0])*25
        b, db, _ = basis(times, self.controls)
        return dict(position=p0+(b-b[:1])@c, velocity=db@c)
