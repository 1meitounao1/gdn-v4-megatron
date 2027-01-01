"""Convert measured JSON into a summary and a per-gradient table."""
import argparse
import csv
import json
from pathlib import Path


def summarize(paths, root):
    root.mkdir(exist_ok=True,parents=True)
    status=True
    lines=["# 单层 GDN 训练实测","",
           "各阶段以毫秒计，吞吐为四卡或实际 DP 组总量。显存以 MiB 计，取各卡最大值。","",
           "| 长度 | DP | 方法 | 前向含 MSE | 反向 | 整步 | tokens/s | 已分配峰值 | 额外峰值 |",
           "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    notes=[]
    with (root/"gradients.csv").open("w",newline="",encoding="utf8") as file:
        writer=csv.writer(file)
        writer.writerow(["seq","baseline","tensor","max_rel_l2","min_cosine","max_abs","passed"])
        for path in paths:
            obj=json.loads(path.read_text(encoding="utf8"))
            if not obj.get("complete"):
                raise RuntimeError(f"Incomplete measurement in {path}")
            seq,dp,base=obj["seq_length"],obj["dp"],obj["baseline"]
            for name in (base,"v4"):
                t=obj["results"][name]
                fields=[t[k] for k in ("forward_with_loss_ms","backward_ms","step_ms",
                                      "tokens_per_second","peak_allocated_mib","extra_peak_mib")]
                lines.append(f"| {seq} | {dp} | {name} | "+" | ".join(f"{v:.2f}" for v in fields)+" |")
            acc=obj["accuracy"]
            status &= acc["passed"]
            for name,metric in acc["worst"].items():
                writer.writerow([seq,base,name,metric["rel_l2"],metric["cosine"],metric["max_abs"],
                                 name not in acc["failures"]])
            worst=max(v["rel_l2"] for k,v in acc["worst"].items() if k.startswith("grad/"))
            msg="通过" if acc["passed"] else "未通过，失败项为 "+", ".join(acc["failures"])
            notes.append(f"- {seq} token 相对 {base} 的整步加速为 {obj['speedup']:.3f}×，"
                         f"每卡峰值节省 {obj['saved_peak_mib']:.2f} MiB。"
                         f"输入梯度相对 L2 为 {acc['worst']['d_input']['rel_l2']:.3g}，"
                         f"参数梯度最大相对 L2 为 {worst:.3g}。验收{msg}。")
    lines+=["",*notes,"","未通过精度检查的性能结果仅供诊断。",""]
    content="\n".join(lines)
    (root/"SUMMARY.md").write_text(content,encoding="utf8")
    print(content)
    return status


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("files",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if not summarize(args.files,args.out):
        raise SystemExit(2)
