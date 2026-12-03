"""Differentiable adapter bridge for an explicitly supplied local audio encoder.

The same TorchScript contract as export_external is used. No weights are fetched.
Training this branch is optional and uses its own low learning rate.
"""
import torch
from torch import nn
from .io import sha256


class FoundationBranch(nn.Module):
    def __init__(self,path,expected_hash,dimension,sample_rate,trainable=False):
        super().__init__()
        if sha256(path)!=expected_hash:
            raise ValueError('Foundation adapter changed')
        self.encoder=torch.jit.load(str(path),map_location='cpu')
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(trainable)
        self.dimension,self.sample_rate,self.trainable=dimension,sample_rate,trainable

    def train(self,mode=True):
        super().train(mode and self.trainable)
        return self

    def forward(self,waveform,times):
        with torch.set_grad_enabled(self.training and self.trainable):
            features,centers=self.encoder(waveform[None],torch.tensor(self.sample_rate,device=waveform.device))
        if features.ndim!=2 or features.shape[1]!=self.dimension or centers.shape!=(len(features),):
            raise ValueError('Foundation adapter contract/dimension mismatch')
        if len(centers)<2 or not torch.all(centers[1:]>centers[:-1]) or not torch.isfinite(features).all():
            raise ValueError('Invalid foundation embeddings')
        if centers[0]>times[0]+1e-6 or centers[-1]<times[-1]-1e-6:
            raise ValueError('Foundation timestamps do not cover target grid')
        indices=torch.searchsorted(centers.contiguous(),times).clamp(1,len(centers)-1)
        left,right=indices-1,indices
        fraction=((times-centers[left])/(centers[right]-centers[left])).clamp(0,1)
        return features[left]*(1-fraction[:,None])+features[right]*fraction[:,None]
