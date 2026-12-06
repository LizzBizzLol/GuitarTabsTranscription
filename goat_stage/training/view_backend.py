"""Autograd-friendly views around the unchanged official reference scan.

Repeated basic time indexing creates one full zero/scatter backward per frame.
Sharing a single unbind node gives the same views and gradients with one stack
backward. No SSM equation, parameter, dtype or installed package is changed.
"""
from torch.overrides import TorchFunctionMode
from .official_backend import reference_mamba_class as original_reference_class


class UnbindViews(TorchFunctionMode):
    def __init__(self):
        super().__init__(); self.cache={}; self.hits=0

    def __torch_function__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if getattr(func,'__name__','')=='__getitem__' and len(args)==2:
            tensor,index=args
            index=index if isinstance(index,tuple) else (index,)
            integers=[i for i,value in enumerate(index) if type(value) is int]
            if len(integers)==1 and len(index)<=tensor.ndim and all(
                type(value) is int or isinstance(value,slice) and value.start is None and value.stop is None and value.step is None
                for value in index):
                dim=integers[0]; key=(id(tensor),dim)
                if key not in self.cache: self.cache[key]=(tensor,tensor.unbind(dim))
                self.hits+=1
                return self.cache[key][1][index[dim]]
        return func(*args,**kwargs)


def view_mamba_class():
    reference=original_reference_class()
    class OfficialReferenceUnbindMamba(reference):
        def forward(self,hidden_states,inference_params=None):
            with UnbindViews(): return super().forward(hidden_states,inference_params=inference_params)
    return OfficialReferenceUnbindMamba
