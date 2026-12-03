"""Batch 3: exact radial constraints and smooth, time-localized spline decoding."""
import torch
from torch import nn
from .geometry import basis, weights, radial_cues, derivative
from .heads import TrajectoryHead, time_features


def anchored_projection(position, times, p0, controls=16, ridge=1e-8):
    """Fit the whole direct path with known p0, without copying direct(0) bias.

    The solve is differentiable, uses time quadrature and float64 for stability.
    Ridge stabilizes the design matrix; it is NOT a tuned trajectory prior.
    """
    b, db, _ = basis(times, controls)
    work = b.double()
    w = weights(times).double()
    design = work[:, 1:]
    residual = position.double()-work[:, :1]*p0.double()
    gram = design.T@(w[:, None]*design)
    gram = gram+ridge*torch.eye(controls-1, device=position.device, dtype=torch.float64)
    tail = torch.linalg.solve(gram, design.T@(w[:, None]*residual)).to(position)
    c = torch.cat((p0[None], tail))
    return b@c, db@c, c


def local_tokens(attention, query_parameters, query_projection, h, times, bandwidth=.2):
    controls = len(query_parameters)
    center_times = torch.linspace(times[0],times[-1],controls,device=times.device,dtype=times.dtype)
    # Geometry-corresponding queries, unlike independent nearly identical random tokens.
    q = query_parameters+query_projection(time_features(center_times))
    tau = (times-times[0])/(times[-1]-times[0])
    centers = torch.linspace(0,1,controls,device=times.device,dtype=times.dtype)
    bias = -.5*((centers[:,None]-tau[None])/bandwidth).square()
    tokens, _ = attention(q[None],h[None],h[None],attn_mask=bias,need_weights=False)
    return tokens[0]


class SmoothResidualHead(TrajectoryHead):
    """Low-dimensional full trajectory output; cannot inherit direct-head jitter."""
    def __init__(self,encoded_dim,controls=16,width=256,layers=2,steps=3,external_dim=0,primitives=8):
        super().__init__(encoded_dim,controls,width,layers,'residual',steps,external_dim,primitives)
        self.kind='smooth_residual'
        self.query_time=nn.Linear(7,width)

    def encode(self,z,direct,integrated,p0,times,external=None):
        pieces=[z,(direct-p0)/25,(integrated-p0)/25,(direct-integrated)/25,
                p0[None].expand(len(times),-1)/100,time_features(times),
                derivative(direct,times).norm(dim=-1,keepdim=True)/10,
                direct.norm(dim=-1,keepdim=True)/100]
        if external is not None: pieces.append(external)
        h=self.context(self.input(torch.cat(pieces,-1))[None])[0]
        token=local_tokens(self.attention,self.queries,self.query_time,h,times)
        return h,token

    def forward(self,z,direct,integrated,p0,times,external=None):
        smooth,_,base_c=anchored_projection(direct,times,p0,self.controls)
        h,tokens=self.encode(z,smooth,integrated,p0,times,external)
        coeff=self.correction(tokens)*10
        # Remove the coefficient gauge freedom and keep exact p0.
        coeff=torch.cat((torch.zeros_like(coeff[:1]),coeff[1:]))
        b,db,_=basis(times,self.controls)
        c=base_c+coeff
        cues=self.radial(h)
        return dict(position=b@c,velocity=db@c,tokens=tokens,coefficients=coeff,
            primitive_logits=self.classifier(h.mean(0)),
            range=torch.nn.functional.softplus(cues[:,0])*25,
            radial_speed=cues[:,1]*10,log_sigma=cues[:,2:].clamp(-3,4))


class PolarOracleHead(nn.Module):
    """DIAGNOSTIC ONLY: exact range and radial speed, learned angular trajectory.

    Unlike the original oracle, range consistency is structural. This is still a
    finite learned decoder, not a proof of an information-theoretic lower bound.
    """
    def __init__(self,controls=16,width=256,layers=2):
        super().__init__()
        self.controls=controls
        self.input=nn.Linear(11,width)
        layer=nn.TransformerEncoderLayer(width,4,width*3,dropout=.1,batch_first=True,norm_first=True)
        self.context=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.queries=nn.Parameter(torch.randn(controls,width)*.02)
        self.query_time=nn.Linear(7,width)
        self.attention=nn.MultiheadAttention(width,4,batch_first=True)
        self.angle=nn.Linear(width,1)
        nn.init.zeros_(self.angle.weight);nn.init.zeros_(self.angle.bias)

    def forward(self,times,p0,ranges,radial):
        if p0.norm()<1e-4 or ranges.min()<1e-4:
            raise ValueError('Polar oracle requires nonzero range')
        if not torch.allclose(ranges[0],p0.norm(),atol=1e-3,rtol=1e-5):
            raise ValueError('Range at t0 disagrees with p0')
        inputs=torch.cat((time_features(times),p0[None].expand(len(times),-1)/100,
                          ranges[:,None]/100,radial[:,None]/10),-1)
        h=self.context(self.input(inputs)[None])[0]
        token=local_tokens(self.attention,self.queries,self.query_time,h,times)
        coeff=self.angle(token).squeeze(-1)
        coeff=torch.cat((torch.zeros_like(coeff[:1]),coeff[1:]))
        b,db,_=basis(times,self.controls)
        theta=torch.atan2(p0[1],p0[0])+b@coeff
        theta_dot=db@coeff
        unit=torch.stack((theta.cos(),theta.sin()),-1)
        tangent=torch.stack((-theta.sin(),theta.cos()),-1)
        position=ranges[:,None]*unit
        position=torch.cat((p0[None],position[1:]))
        velocity=radial[:,None]*unit+(ranges*theta_dot)[:,None]*tangent
        return dict(position=position,velocity=velocity,angle=theta,angular_velocity=theta_dot)
