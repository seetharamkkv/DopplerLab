import numpy as np
import torch
from torch import nn

from config import model_config
from model import MotionModel


ARCHITECTURE = "nemo_conformer_kinematics_v1"
DEFAULT_BINS = [np.arange(-160, 162, 2, dtype=np.float32),
                np.arange(-160, 162, 2, dtype=np.float32),
                np.arange(-400, 402, 2, dtype=np.float32),
                np.arange(-400, 402, 2, dtype=np.float32)]


class KinematicModel(MotionModel):
    """Original causal encoder and categorical heads plus continuous v/a heads.

    The position input is the known initial position, as in the original model.
    Velocity uses categorical expectation plus an unquantized residual.
    """

    def __init__(self, bins=None, settings=None):
        super().__init__(DEFAULT_BINS if bins is None else bins,
                         model_config() if settings is None else settings)
        self.velocity_residual = nn.Linear(self.settings["hidden"], 2)
        self.acceleration_head = nn.Linear(self.settings["hidden"], 2)
        nn.init.zeros_(self.velocity_residual.weight)
        nn.init.zeros_(self.velocity_residual.bias)
        nn.init.zeros_(self.acceleration_head.weight)
        nn.init.zeros_(self.acceleration_head.bias)

    def forward(self, x, p0, cache=None):
        if x.ndim != 3 or x.shape[-1] != self.feat_in or not x.shape[1]:
            raise ValueError(f"Expected nonempty [B,T,{self.feat_in}] input")
        if p0.shape != (x.shape[0], 2):
            raise ValueError("p0 must have shape [batch,2]")
        context = (p0.to(x)/self.position_scale).unsqueeze(1).expand(-1, x.shape[1], -1)
        features = torch.cat((x, context), -1).transpose(1, 2)
        lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long, device=x.device)
        kwargs = {} if cache is None else dict(cache_last_channel=cache[0],
                    cache_last_time=cache[1], cache_last_channel_len=cache[2])
        encoded = self.encoder(audio_signal=features, length=lengths, **kwargs)
        z = encoded[0].transpose(1, 2)
        logits = [head(z) for head in self.heads]
        means = torch.stack([(head.softmax(-1)*bins).sum(-1)
                             for head, bins in zip(logits, self.bins)], -1)
        output = dict(velocity=means[..., :2]/3.6+self.velocity_residual(z),
                      acceleration=self.acceleration_head(z),
                      direct_position=means[..., 2:], logits=logits)
        cache_out = None if cache is None else tuple(encoded[2:5])
        return output, cache_out


def warm_start(model, checkpoint):
    """Transfer encoder and interpolate existing bin-head parameters in SI bins."""
    source = checkpoint["model"]
    report = {"copied": [], "skipped": []}
    target = model.state_dict()
    for key, value in source.items():
        if key.startswith("encoder.") and key in target and target[key].shape == value.shape:
            target[key] = value
            report["copied"].append(key)
        elif key.startswith("encoder."):
            report["skipped"].append(key)
    if report["skipped"]:
        raise ValueError("Encoder shape mismatch. Use the original checkpoint model_config.")
    old_bins = checkpoint.get("bins")
    if old_bins is not None:
        for j, (old, new) in enumerate(zip(old_bins, model.bins)):
            old = np.asarray(old, dtype=float)
            new = new.cpu().numpy()
            for suffix in ("weight", "bias"):
                key = f"heads.{j}.{suffix}"
                if key not in source:
                    continue
                values = source[key].cpu().numpy()
                if suffix == "weight":
                    remapped = np.stack([np.interp(new, old, col) for col in values.T], axis=1)
                else:
                    remapped = np.interp(new, old, values)
                target[key] = torch.as_tensor(remapped, dtype=target[key].dtype)
                report["copied"].append(key)
    model.load_state_dict(target)
    return report
