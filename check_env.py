"""Fail early if the target build cannot load the specified GDN stack."""
import argparse
from importlib.metadata import version
import inspect
import sys
import torch


def check(n,require_h100):
    if sys.version_info < (3,12):
        raise RuntimeError("Megatron Core 0.21 needs Python >=3.12")
    for name,expected in (("torch","2.9.1"),("triton","3.5.1"),("megatron-core","0.21.0"),
                          ("fla-core","0.5.1"),("flash-linear-attention","0.5.1")):
        got=version(name)
        print(name,got)
        if got.split("+")[0]!=expected:
            raise RuntimeError(f"Expected {name}=={expected}")
    if not torch.distributed.is_nccl_available() or torch.cuda.device_count()<n:
        raise RuntimeError(f"Need NCCL and {n} visible NVIDIA GPUs")
    for i in range(n):
        name=torch.cuda.get_device_name(i)
        print(i,name,torch.cuda.get_device_capability(i))
        if torch.cuda.get_device_capability(i)[0]<8 or (require_h100 and "H100" not in name):
            raise RuntimeError(f"Unsuitable device {i}: {name}")
    from fla.modules.convolution import causal_conv1d
    from fla.modules.l2norm import l2norm
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from megatron_v4 import GatedDeltaNet, HAVE_FLA
    if not HAVE_FLA or not all(callable(f) for f in (causal_conv1d,l2norm,chunk_gated_delta_rule)):
        raise RuntimeError("Unable to import FLA operators")
    for method in ("_prepare_input_for_gated_delta_rule","_apply_gated_norm","pre_gated_delta_rule"):
        if not hasattr(GatedDeltaNet,method):
            raise RuntimeError(f"Unexpected Megatron API, missing {method}")
    print("Megatron GDN loaded from",inspect.getfile(GatedDeltaNet))
    from test_ops import check as norm_check
    norm_check(2,37,8)
    print("Environment and CUDA autograd probe passed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--gpus",type=int,default=4)
    p.add_argument("--require-h100",action="store_true")
    args=p.parse_args()
    check(args.gpus,args.require_h100)
