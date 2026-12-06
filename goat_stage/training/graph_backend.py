"""Replay the unchanged, parity-checked reference SSM with PyTorch CUDA Graphs.

Only deterministic Mamba operations are graphed. Head Dropout, masked loss,
optimizer updates and RNG/checkpoint management remain outside capture.
"""
import torch
from torch import nn
from .view_backend import view_mamba_class


def graph_mamba_class():
    reference=view_mamba_class()
    class GraphedOfficialReferenceMamba(nn.Module):
        def __init__(self,*args,**kwargs):
            super().__init__(); self.inner=reference(*args,**kwargs)
            self._original_forward=self.inner.forward
            self._graphs={}

        def forward(self,hidden_states,inference_params=None):
            if inference_params is not None: raise ValueError('Offline windows must reset state')
            if hidden_states.device.type!='cuda' or not self.training or not torch.is_grad_enabled():
                return self._original_forward(hidden_states)
            key=(tuple(hidden_states.shape),hidden_states.dtype,hidden_states.requires_grad)
            if key not in self._graphs:
                sample=hidden_states.detach().clone().requires_grad_(hidden_states.requires_grad)
                torch.cuda.synchronize()
                self.inner.forward=self._original_forward
                try:
                    captured=torch.cuda.make_graphed_callables(self.inner,(sample,),num_warmup_iters=3)
                    self._graphs[key]=captured.forward
                finally: self.inner.forward=self._original_forward
            return self._graphs[key](hidden_states)
    return GraphedOfficialReferenceMamba
