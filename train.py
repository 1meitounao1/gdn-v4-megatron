"""Run with torchrun. A single GDN layer, one process per GPU, pure DP."""
import argparse
from datetime import timedelta
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from experiment import Step, make_data, schedule, timed, validate


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seq-length",type=int,required=True)
    p.add_argument("--global-batch-size",type=int,required=True)
    p.add_argument("--micro-batch-size",type=int,default=1)
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--seed",type=int,default=2027)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--rtol",type=float,default=.03)
    p.add_argument("--min-cos",type=float,default=.999)
    p.add_argument("--baseline",choices=("native","native_post"),default="native")
    p.add_argument("--reverse",action="store_true",help="Time V4 before the reference")
    p.add_argument("--output",type=Path,required=True)
    return p.parse_args()


def dump(path, record):
    if dist.get_rank()==0:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")
        tmp.replace(path)


def clean():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()


def run(args):
    from megatron_v4 import build_layer, get_groups
    groups = get_groups()
    rank, dp = dist.get_rank(), dist.get_world_size()
    if dp != groups.dp.size() or groups.tp.size()!=1 or groups.cp.size()!=1:
        raise RuntimeError("Only DP replicas are supported")
    s,m,g = args.seq_length,args.micro_batch_size,args.global_batch_size
    accum,tokens = schedule(s,m,g,dp)
    if rank == 0:
        print(f"DP={dp} S={s} MBS={m} GBS={g} accumulation={accum} tokens={tokens}",flush=True)

    # Set initial parameters once, broadcast, then restart from host copies for
    # each validation and timing run. No second GPU-resident model in peak stats.
    initial = build_layer(args.baseline,groups)
    with torch.no_grad():
        for p in initial.parameters():
            dist.broadcast(p,src=0)
    weights = {k:v.detach().cpu().clone() for k,v in initial.named_parameters()}
    del initial
    data = make_data(s,m,accum,rank,args.seed)
    devices = [None]*dp
    dist.all_gather_object(devices,torch.cuda.get_device_name())
    record = dict(seq_length=s,mbs=m,gbs=g,dp=dp,tp=1,pp=1,cp=1,accumulation=accum,
                  tokens_per_step=tokens,devices=devices,torch=str(torch.__version__),
                  cuda=torch.version.cuda,
                  packages={k:version(k) for k in ("megatron-core","fla-core",
                                                   "flash-linear-attention","triton")},
                  seed=args.seed,lr=args.lr,baseline=args.baseline,
                  steps=args.steps,warmup=args.warmup,results={},complete=False,
                  shapes={k:list(p.shape) for k,p in weights.items()})
    dump(args.output,record)

    def fresh(mode):
        layer = build_layer(mode,groups)
        if dict(layer.named_parameters()).keys()!=weights.keys():
            raise RuntimeError("V4 parameter names differ from the native module")
        with torch.no_grad():
            for k,p in layer.named_parameters():
                if p.shape!=weights[k].shape or p.dtype!=weights[k].dtype:
                    raise RuntimeError(f"Unexpected parameter tensor for {k}")
                p.copy_(weights[k])
        return Step(layer,groups.dp,args.lr)

    def assert_hits(obj,expected):
        if (obj.model.compact_calls,obj.model.norm_calls)!=(expected,expected):
            raise RuntimeError("V4 was not exercised exactly once per microbatch")

    clean()
    reference = validate(fresh(args.baseline),data)
    clean()
    trial = fresh("v4")
    record["accuracy"] = validate(trial,data,reference,args.rtol,args.min_cos)
    assert_hits(trial,accum)
    del trial,reference
    dump(args.output,record)
    if rank==0:
        print("Gradient check failures:",record["accuracy"]["failures"],flush=True)
    order = [args.baseline,"v4"]
    if args.reverse:
        order.reverse()
    for mode in order:
        clean()
        trainer = fresh(mode)
        if rank==0:
            print("Timing",mode,flush=True)
        result = timed(trainer,data,args.warmup,args.steps,tokens)
        if mode=="v4":
            assert_hits(trainer,(args.steps+args.warmup)*accum)
        del trainer
        record["results"][mode]=result
        dump(args.output,record)
        if rank==0:
            print(mode,{k:v for k,v in result.items() if k not in ("samples","sample_keys")},flush=True)
    ref = record["results"][args.baseline]
    v4 = record["results"]["v4"]
    record["speedup"] = ref["step_ms"]/v4["step_ms"]
    record["saved_peak_mib"] = ref["peak_allocated_mib"]-v4["peak_allocated_mib"]
    record["complete"]=True
    dump(args.output,record)
    dist.barrier()


if __name__=="__main__":
    args=parse()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl",timeout=timedelta(minutes=40))
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    try:
        torch.manual_seed(args.seed)
        torch.set_float32_matmul_precision("highest")
        ps.initialize_model_parallel(tensor_model_parallel_size=1,
                                     pipeline_model_parallel_size=1,
                                     context_parallel_size=1)
        model_parallel_cuda_manual_seed(args.seed)
        run(args)
    finally:
        if ps.model_parallel_is_initialized():
            ps.destroy_model_parallel()
        dist.destroy_process_group()
