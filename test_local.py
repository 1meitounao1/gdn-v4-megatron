"""Small independent autograd check. Does not import Megatron or time H100s."""
import torch
from torch import nn
import torch.nn.functional as F

from v4_ops import compact_qkv, gated_norm
from experiment import Step, make_data, schedule, timed, validate


class Toy(nn.Module):
    # Short explicit recurrence, 2 key heads and 4 value heads.
    def __init__(self,compact):
        super().__init__()
        self.compact = compact
        self.in_proj_split_sections = [256,256,512,512,4,4]
        self.in_proj_split_names = ["q","k","v","z","beta","alpha"]
        self.in_proj = nn.Linear(128,sum(self.in_proj_split_sections),bias=False)
        self.conv = nn.Conv1d(1024,1024,4,groups=1024,padding=3,bias=False)
        self.A_log = nn.Parameter(torch.randn(4)-1.)
        self.dt_bias = nn.Parameter(torch.ones(4))
        self.w = nn.Parameter(torch.ones(128))
        self.out_proj = nn.Linear(512,128,bias=False)

    def forward(self, x, attention_mask=None):
        t,b,_ = x.shape
        r,z,beta,alpha = self.in_proj(x).transpose(0,1).split([1024,512,4,4],-1)
        r = F.silu(self.conv(r.transpose(1,2))[:,:,:t]).transpose(1,2)
        norm = lambda a:F.normalize(a.float(),dim=-1).to(x.dtype)
        if self.compact:
            q,k,v = compact_qkv(r,2,4,norm)
        else:
            q,k,v = r.reshape(b,t,8,128).split([2,2,4],2)
            q,k = [norm(a).repeat_interleave(2,dim=2) for a in (q,k)]
        decay = (-self.A_log.float().exp()*F.softplus(alpha.float()+self.dt_bias)).exp()
        state = x.new_zeros((b,2,2,128,128),dtype=torch.float32)
        pieces = []
        for i in range(t):
            def grouped(a):
                return a[:,i].float().reshape(b,2,-1,128)
            ki,qi = grouped(k),grouped(q)
            state = state*decay[:,i].reshape(b,2,2,1,1)
            err = grouped(v)-(ki.unsqueeze(-1)*state).sum(-2)
            err = err*beta[:,i].float().sigmoid().reshape(b,2,2,1)
            state = state + ki.unsqueeze(-1)*err.unsqueeze(-2)
            pieces.append((qi.unsqueeze(-1)*state).sum(-2).reshape(b,4,128)/128**.5)
        y = torch.stack(pieces,1).to(x.dtype)
        z = z.view(b,t,4,128)
        if self.compact:
            y = gated_norm(y,z,self.w,1.e-6)
        else:
            yf = y.float()
            u = yf*torch.rsqrt(yf.square().mean(-1,keepdim=True)+1.e-6)
            y = ((u*self.w).to(x.dtype)*F.silu(z.float())).to(x.dtype)
        return self.out_proj(y.flatten(2).transpose(0,1).contiguous()),None


if __name__=="__main__":
    assert schedule(8192,1,32,4)==(8,262144)
    assert schedule(32768,1,8,4)==(2,262144)
    torch.manual_seed(321)
    data = make_data(19,2,2,0,13,hidden=128)
    native = Toy(False).cuda().bfloat16()
    trial = Toy(True).cuda().bfloat16()
    trial.load_state_dict(native.state_dict())
    before = trial.out_proj.weight.detach().clone()
    a,b = Step(native,None,1e-4),Step(trial,None,1e-4)
    ref = validate(a,data)
    check = validate(b,data,ref)
    for key,row in check["worst"].items():
        print(key,"rel_L2",row["rel_l2"],"cosine",row["cosine"])
    assert check["passed"],check["failures"]
    assert not torch.equal(before,trial.out_proj.weight)
    assert timed(b,data,1,2,76)["step_ms"]>0
    print("PASS toy recurrence, BF16 gradients, FP32 accumulation and AdamW")
