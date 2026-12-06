"""Explicit deterministic candidate using the official Mamba-1 reference scan.

No replacement SSM equations: the installed official Mamba.forward and official
selective_scan_ref are used. Runtime function selection is serialized and restored;
the installed package is never edited. Inference-state caching is not allowed.
"""
import threading

_lock=threading.RLock()


def reference_mamba_class():
    import mamba_ssm.modules.mamba_simple as module
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    class OfficialReferenceMamba(module.Mamba):
        def __init__(self,*args,**kwargs):
            kwargs['use_fast_path']=False
            super().__init__(*args,**kwargs)

        def forward(self,hidden_states,inference_params=None):
            if inference_params is not None:
                raise ValueError('Registered offline windows must reset state')
            with _lock:
                scan,conv=module.selective_scan_fn,module.causal_conv1d_fn
                module.selective_scan_fn=selective_scan_ref
                module.causal_conv1d_fn=None
                try: return super().forward(hidden_states,inference_params=None)
                finally:
                    module.selective_scan_fn=scan
                    module.causal_conv1d_fn=conv

    return OfficialReferenceMamba
