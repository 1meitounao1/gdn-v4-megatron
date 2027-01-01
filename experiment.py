"""Shared optimizer, timing and accuracy routines for single-layer data parallelism."""
import math
from statistics import median

import torch
import torch.distributed as dist
from torch.nn import functional as F


def schedule(seq, mbs, gbs, world):
    if min(seq,mbs,gbs,world) <= 0 or gbs % (mbs*world):
        raise ValueError("Expected positive sizes and GBS divisible by MBS x DP")
    return gbs//(mbs*world), seq*gbs


def make_data(seq, mbs, count, rank, seed, hidden=2048):
    # Pre-generate exactly one global update. Training timing reuses it.
    gen = torch.Generator(device="cuda").manual_seed(seed + 7111*rank + 101)
    def sample():
        return torch.randn(seq,mbs,hidden,device="cuda",dtype=torch.bfloat16,generator=gen)
    return [(sample(),sample()) for _ in range(count)]


def scores(got, ref):
    # Accumulate the scalar inner products in float64, using limited scratch space.
    if got.shape != ref.shape:
        raise ValueError((got.shape,ref.shape))
    with torch.no_grad():
        s = torch.zeros(4,device=got.device,dtype=torch.float64)
        mx = s.new_zeros(())
        for a,b in zip(got.reshape(-1).split(1<<20),ref.reshape(-1).split(1<<20)):
            a,b = a.float(),b.to(a.device).float()
            e = a-b
            s += torch.stack([u.sum(dtype=torch.float64) for u in
                              (a*a,b*b,e*e,a*b)])
            mx = torch.maximum(mx,e.abs().max())
        aa,bb,ee,ab = s.tolist()
        if not all(math.isfinite(v) for v in (aa,bb,ee,ab)):
            raise FloatingPointError("Nonfinite validation tensor")
        return dict(rel_l2=math.sqrt(ee/max(bb,1.e-40)),
                    cosine=1. if aa==bb==0 else ab/math.sqrt(max(aa*bb,1.e-80)),
                    max_abs=mx.item(), ref_l2=math.sqrt(bb))


class Step:
    """One BF16 forward/backward replica with FP32 accumulation and master weights.

    Both measured layers use the same synchronous, flat DP reduction. This is
    an operator experiment, not the Megatron-LM pretraining optimizer stack.
    """
    def __init__(self, model, group, lr):
        self.model = model
        self.group = group
        self.dp = dist.get_world_size(group) if group is not None else 1
        self.params = dict(model.named_parameters())
        self.master = {n:torch.nn.Parameter(p.detach().float().clone())
                       for n,p in self.params.items()}
        self.opt = torch.optim.AdamW(list(self.master.values()),lr=lr,weight_decay=0.01,
                                     betas=(0.9,0.95),fused=True)
        self.flat = torch.empty(sum(p.numel() for p in self.params.values()),
                                device="cuda",dtype=torch.float32)
        self.grads = {}
        off = 0
        for name,p in self.params.items():
            self.grads[name] = self.flat[off:off+p.numel()].view_as(p)
            off += p.numel()

    def execute(self, data, capture=False, events=None):
        # Passing no process group is reserved for the local operator tests.
        self.flat.zero_()
        self.opt.zero_grad(set_to_none=True)
        loss_total = self.flat.new_zeros(())
        snapshot = {}
        for i,(x0,target) in enumerate(data):
            x = x0.detach().requires_grad_(True)
            if events is not None:
                start,mid,end = events[i]
                start.record()
            y,bias = self.model(x,attention_mask=None)
            if bias is not None:
                y = y+bias
            loss = F.mse_loss(y.float(),target.float())
            if events is not None:
                mid.record()
            loss.backward()
            if events is not None:
                end.record()
            loss_total.add_(loss.detach())
            if capture and i==0:
                snapshot["output"] = y.detach().cpu()
                snapshot["d_input"] = x.grad.detach().cpu()
            with torch.no_grad():
                for n,p in self.params.items():
                    if p.grad is None:
                        raise RuntimeError(f"Missing gradient for {n}")
                    self.grads[n].add_(p.grad)
                    p.grad = None
            del x,y,bias,loss
        if self.dp>1:
            dist.all_reduce(self.flat,group=self.group)
        self.flat.div_(self.dp*len(data))
        if capture:
            snapshot.update({"grad/"+n:g.cpu() for n,g in self.grads.items()})
            # Split projection gradients so a large V matrix cannot hide a bad gate.
            if "grad/in_proj.weight" in snapshot and hasattr(self.model,"in_proj_split_sections"):
                for name,part in zip(self.model.in_proj_split_names,
                                     snapshot["grad/in_proj.weight"].split(
                                         self.model.in_proj_split_sections,dim=0)):
                    snapshot["component/"+name] = part
        for n,param in self.master.items():
            param.grad = self.grads[n]
        self.opt.step()
        with torch.no_grad():
            for n,p in self.params.items():
                p.copy_(self.master[n])
        return loss_total.div_(len(data)),snapshot


def validate(trainer, data, reference=None, rtol=.03, min_cos=.999):
    loss, snapshot = trainer.execute(data,capture=True)
    if trainer.dp>1:
        dist.all_reduce(loss,group=trainer.group)
        loss.div_(trainer.dp)
    if not math.isfinite(loss.item()):
        raise FloatingPointError("Nonfinite validation loss")
    snapshot["loss"] = loss.cpu()
    if reference is None:
        return snapshot
    if snapshot.keys()!=reference.keys():
        raise RuntimeError("Reference and candidate parameter sets differ")
    local = {name:scores(tensor,reference[name]) for name,tensor in snapshot.items()}
    local["loss"]["value"] = loss.item()
    local["loss"]["reference"] = reference["loss"].item()
    if trainer.dp > 1:
        gathered = [None]*trainer.dp
        dist.all_gather_object(gathered,local,group=trainer.group)
    else:
        gathered = [local]
    worst = {}
    for k in local:
        worst[k] = dict(rel_l2=max(r[k]["rel_l2"] for r in gathered),
                        cosine=min(r[k]["cosine"] for r in gathered),
                        max_abs=max(r[k]["max_abs"] for r in gathered))
    failures = [k for k,v in worst.items()
                if v["rel_l2"] > rtol or v["cosine"] < min_cos]
    return dict(passed=not failures, failures=failures, worst=worst, per_rank=gathered,
                max_rel_l2_allowed=rtol, min_cosine_allowed=min_cos)


def timed(trainer, data, warmup, repetitions, tokens):
    if warmup < 1 or repetitions < 1:
        raise ValueError("Warmup and measured step counts must be positive")
    for _ in range(warmup):
        trainer.execute(data)
    torch.cuda.synchronize()
    # Include FP32 masters, gradients, optimizer state and the input pool in
    # absolute peak. Report peak increase over the warmed allocation as well.
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in data]
    for row in events:
        for e in row:
            e.record()
    torch.cuda.synchronize()
    start_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    import time
    for _ in range(repetitions):
        if trainer.dp>1:
            dist.barrier(group=trainer.group)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        loss,_ = trainer.execute(data,events=events)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-begin)*1e3
        fwd = sum(a.elapsed_time(b) for a,b,c in events)
        bwd = sum(b.elapsed_time(c) for a,b,c in events)
        vals = torch.tensor([elapsed,fwd,bwd],device="cuda",dtype=torch.float64)
        if trainer.dp>1:
            dist.all_reduce(vals,op=dist.ReduceOp.MAX,group=trainer.group)
            dist.all_reduce(loss,group=trainer.group)
            loss.div_(trainer.dp)
        rows.append([*vals.tolist(),loss.item()])
        if not math.isfinite(rows[-1][-1]):
            raise FloatingPointError("Nonfinite training loss")
    peak = torch.cuda.max_memory_allocated()
    mem = torch.tensor([peak,peak-start_mem,torch.cuda.max_memory_reserved(),start_mem],
                       device="cuda",dtype=torch.float64)
    if trainer.dp>1:
        dist.all_reduce(mem,op=dist.ReduceOp.MAX,group=trainer.group)
    if not torch.isfinite(trainer.flat).all().item():
        raise FloatingPointError("Nonfinite final gradients")
    p,delta,reserved,base = (x/2**20 for x in mem.tolist())
    ms,fw,bw,_ = map(median,zip(*rows))
    return dict(step_ms=ms,forward_with_loss_ms=fw,backward_ms=bw,
                tokens_per_second=tokens*1000/ms,peak_allocated_mib=p,
                extra_peak_mib=delta,peak_reserved_mib=reserved,warm_allocated_mib=base,
                sample_keys=["step_ms","forward_with_loss_ms","backward_ms","mse"],
                samples=rows)
