# GDN V4 单层训练对比

实验原型：Megatron Core 0.21.0 单层 GDN，BF16，前向与反向；四卡纯数据并行（TP、PP、CP 均为 1）。对比原生 GDN 与 V4 的训练时间、峰值显存和梯度误差。
状态：尚未在四张 H100 上实测。目标服务器上的兼容性、数值精度及速度需要以实际运行结果确认。
环境：Linux x86_64、Python 3.12、四张 H100、支持 CUDA 13.0 的驱动。requirements.txt 列出依赖。
安装：在仓库目录运行 bash scripts/install.sh。
运行：bash scripts/run_4h100.sh。先检查环境，再以 MBS=1、GBS=32 依次运行 8K 和 32K。
结果：results/run-时间戳 下有 8k.json、32k.json、SUMMARY.md 和 gradients.csv；可用 OUT_DIR 指定路径。
命令失败时脚本停止；梯度检查失败时报告返回非零。未通过精度检查的性能数字不能作为验收结果。
CUDA 说明：安装脚本默认使用 PyTorch 2.9.1 的 cu130 包。nvidia-smi 的 CUDA Version 是驱动支持上限，不等于本机 nvcc 工具包版本；构建 CUDA 扩展时请用 nvcc --version 和 torch.version.cuda 核对，确保 CUDA_HOME 与 PyTorch 的 CUDA 主版本匹配。CUDA 13.0 组合尚未在目标服务器验证。