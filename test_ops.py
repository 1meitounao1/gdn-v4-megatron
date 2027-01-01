"""Test the custom fused forward and all its first gradients on a single GPU."""
import torch
import torch.nn.functional as F
from v4_ops import gated_norm


def reference(x,z,w):
    r = x.float()
    u = r * torch.rsqrt(r.square().mean(-1,keepdim=True)+1e-6)
    a = (u*w.float()).to(x.dtype)
    return (a*F.silu(z.float())).to(x.dtype)


def check(b,t,h):
    def random(*s):
        return torch.randn(*s,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    x = random(b,t,h,128)
    raw = random(t,b,3*h*128+64)
    z = raw.transpose(0,1)[:,:,128:128+h*128].view(b,t,h,128)
    w = random(128)
    dy = random(t,b,h,128).transpose(0,1).detach()
    results = []
    for fn in (reference,lambda x,z,w:gated_norm(x,z,w,1e-6)):
        y = fn(x,z,w)
        results.append((y.detach(), *torch.autograd.grad(y,(x,z,w),dy)))
    for key,a,b0 in zip(("y","dx","dz","dw"),*results):
        rel = ((a.float()-b0.float()).norm()/a.float().norm().clamp_min(1e-20)).item()
        print(f"B={b} T={t} H={h} {key} rel_L2={rel:.7g}")
        assert rel < 0.008 and torch.isfinite(b0).all()


if __name__ == "__main__":
    torch.manual_seed(77)
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in ((1,1,3),(2,37,8),(1,8192,32),(1,32768,32)):
            check(*shape)
    torch.cuda.synchronize()
    print("PASS fused norm forward and backward")
