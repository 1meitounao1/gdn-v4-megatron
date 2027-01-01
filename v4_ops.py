"""Training operators for dense BF16 GDN. No inference-only V3 dependencies."""
from functools import lru_cache
from pathlib import Path
import struct

import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def _kernel(device, backward):
    compiler = getattr(torch.cuda, "_compile_kernel", None)
    if compiler is None:
        raise RuntimeError("V4 needs torch.cuda._compile_kernel. See requirements.txt.")
    src = Path(__file__).with_name("gated_norm.cu").read_text(encoding="utf8")
    with torch.cuda.device(device):
        return compiler(src, "norm_bwd" if backward else "norm_fwd",
                        header_code=f"#define BACKWARD {int(backward)}\n")


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z, w, eps):
        b, t, h, d = x.shape
        if (not x.is_cuda or x.dtype != torch.bfloat16 or d != 128 or
                min(b, t, h) < 1 or z.shape != x.shape or w.shape != (128,) or
                any(a.device != x.device or a.dtype != x.dtype or a.is_neg()
                    or a.layout != torch.strided for a in (x, z, w)) or
                not x.is_contiguous() or z.stride(-1) != 1 or not w.is_contiguous()
                or max(z.stride()) >= 2**31 or b*t*h >= 2**27 or not 0 < eps < 1):
            raise ValueError("Need dense BF16 CUDA tensors X,Z [B,T,H,128] and W [128]")
        rows = b*t*h
        ctx.meta = [rows, h, t, *z.stride()[:3], struct.unpack("i",struct.pack("f",eps))[0]]
        ctx.save_for_backward(x, z, w)
        y = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _kernel(x.device.index, False)(grid=((rows+7)//8,1,1), block=(256,1,1),
                                            args=[x,z,w,y,*ctx.meta])
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, z, w = ctx.saved_tensors
        with torch.cuda.device(x.device):
            dx = torch.empty_like(x)
            dz = torch.empty_like(x)
            sms = torch.cuda.get_device_properties(x.device).multi_processor_count
            blocks = min((ctx.meta[0]+7)//8, 8*sms)
            buf = torch.empty((blocks*8,128),device=x.device,dtype=torch.float32)
            _kernel(x.device.index, True)(grid=(blocks,1,1),block=(256,1,1),
                                           args=[x,z,w,grad.contiguous(),dx,dz,buf,*ctx.meta])
            dw = buf.sum(0).to(w.dtype)
        return dx, dz, dw, None


def gated_norm(x, gate, weight, eps):
    """Return BF16 RMSNorm(x)*SiLU(gate) with strided projection-backed gate."""
    return _GatedNorm.apply(x.contiguous(), gate, weight, eps)


def compact_qkv(qkv, hk, hv, normalize):
    """Match Megatron's combined Q/K normalization, retaining the original head count."""
    b, t, _ = qkv.shape
    if hv % hk or qkv.shape[-1] != (2*hk + hv)*128:
        raise ValueError("GVA expects a multiple of the key heads and 128-wide heads")
    qk, v = qkv.split((2*hk*128,hv*128),-1)
    qk = normalize(qk.reshape(b,t,2*hk,128).contiguous())
    q,k = qk.split(hk,dim=2)
    return q.contiguous(), k.contiguous(), v.reshape(b,t,hv,128).contiguous()
