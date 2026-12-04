# Apple M4 本地实验记录

后续实验先在 Mac 上微调 Qwen3-1.7B，再从同一个 BF16 checkpoint 比较 W8、W6、W4、混合精度和 QAT。新一轮还包含 SNIPS 和一个可直接重载的模型。本文保存从公开原始权重开始的第一轮实验。[阅读最新实验报告](PRECISION-STUDY.zh-CN.md)

本实验用公开的 Qwen3-1.7B 和 Amazon MASSIVE 1.1 英语语音助手指令，测试把模型压到 INT4 之后，还能否在同一设备上同时维持答案质量、减少模型占用、缩短请求延迟。用户输入只有一句话。模型需要从 60 个意图中选出一个，并用规定的 JSON 数组输出所有槽位及其值。每条请求都把意图和槽位清单放入提示，所以探索集的输入中位数为 498 个 token。

## 64 条开发样本上的实测

下表每格是严格答对的条数及端到端 P95 延迟。每个后端使用同一组 64 条指令，batch size 与并发都是 1。严格答对要求意图、全部槽位和 JSON 结构同时正确。

| 方案 | 权重及量化参数 | torchao / MPS | MLX / Metal |
|---|---:|---:|---:|
| 原始 BF16 | 3.441 GB | 11/64 · 2.07 秒 | 10/64 · 1.62 秒 |
| 全部解码器投影直接 INT4 PTQ | 1.371 GB | 4/64 · 12.95 秒 | 2/64 · 3.79 秒 |
| 仅 MLP 投影 INT4 | 1.889 GB | 4/64 · 9.14 秒 | 5/64 · 2.64 秒 |
| 末层投影常规训练后再量化 | 1.371 GB | 7/64 · 4.07 秒 | 10/64 · 1.80 秒 |
| 末层投影 QAT 后导出 INT4 | 1.371 GB | 7/64 · 4.24 秒 | 11/64 · 1.32 秒 |

全投影 INT4 的权重存储减少 60.2%。共享词嵌入及输出头保留 BF16，196 个解码器线性投影采用 group size 128 的 4 位权重，激活保留 BF16。MLX 实测峰值设备分配从 3.88 GB 降至 2.18 GB。PyTorch 2.7.1 的 MPS 后端缺少同口径的峰值计数器，因此上表用两个后端都能核验的实际权重存储。

## 量化损失来自哪里

这 64 条里有 43 条包含槽位。在这些请求上，BF16 的 torch 严格答对 0/43，MLX 严格答对 1/43。即使把槽位暂时放在一边，只看模型给出的意图，两个 BF16 后端也分别只答对 35/64 和 32/64。任务有很大的绝对质量提升空间。相对一个较低的 BF16 起点恢复一两个样本，无法说明模型已经能可靠完成原任务。

MLX 直接 PTQ 后仅 7/64 个回答的 JSON 结构合格，QAT 后恢复到 63/64。比如用户说 `define swerving`，直接 PTQ 选对了意图和词，却把槽位写成字典；QAT 输出了规定的数组，整条答对。平均输出长度也从直接 PTQ 的 42.9 个 token 降到 QAT 的 16.3 个。端到端延迟同时包含格式、生成长度和计算内核的影响。[逐条对比](../results/paired-dev64.json)

## QAT 的对照怎么做

两种训练从同一冻结的 INT4 主干开始，都只更新最后一个 MLP 的输出投影，共 12,582,912 个参数。两组用相同的 48 条训练样本、相同的顺序与 AdamW 配置，循环两遍，共 96 次更新，实际监督 1,938 个答案 token。常规训练组在该投影的前向计算中使用 BF16，结束时量化。QAT 组在前向计算中使用真实的 packed INT4，并用直通估计器回传梯度。两个后端分别训练、导出、重新加载后评测。

torchao 两组恰好在相同的 7 条上答对。MLX 中，QAT 相对常规训练多答对 2 条、少答对 1 条，净增 1 条。小样本中相当一部分恢复也能由普通监督训练实现。[torchao 训练记录](../results/torch-recovery-training.json) · [MLX 训练记录](../results/mlx-recovery-training.json)

## 换 96 条开发样本后，恢复效果能否重现

固定训练好的权重，用 MLX 在另外 96 条 Work 开发样本上复测。四种方案在四个 24 条样本的区块中轮换运行顺序，每个区块重新加载模型及预热。评测前已固定样本、训练配置和评分规则。[复测计划](../results/confirmation-plan.json)

| MLX 方案 | 严格答对 | JSON 结构合格 | 带槽位时严格答对 | 端到端 P95 |
|---|---:|---:|---:|---:|
| 原始 BF16 | 13/96 | 92/96 | 0/66 | 2.46 秒 |
| 直接 INT4 PTQ | 4/96 | 13/96 | 0/66 | 2.60 秒 |
| 末层投影常规训练后再量化 | 17/96 | 94/96 | 4/66 | 1.58 秒 |
| 末层投影 QAT 后导出 INT4 | 15/96 | 93/96 | 3/66 | 1.74 秒 |

QAT 比直接 PTQ 多答对 13 条、少答对 2 条，净增 11 条，配对 bootstrap 的正确率差 95% 区间为 +4.17 到 +18.75 个百分点。QAT 相比原始 BF16 净增 2 条，但区间是 −5.21 到 +9.38 个百分点。观察到的 P95 加速比是 1.41 倍，按请求配对重采样的区间为 0.56 到 1.80 倍。这些数字不足以证明精度下降始终在 1 个百分点内，也不足以证明稳定加速。常规训练的点估计在这批请求上同时有更高的正确数和更短的 P95。[配对结果](../results/paired-confirm96.json)

如果把这套实验用作研究任务，建议把目标写成在设备和预算约束下找出满足质量要求的最快配置，并把普通监督训练后再量化纳入基线。单独公布带槽位样本的严格正确率也很重要。这次 BF16 在这批 66 条带槽位指令上全部失分，其中有 57 条返回了空槽位数组。例如输入 `do i have any events today`，模型选对了 `calendar_query`，却漏掉了日期 `today`。候选方案即使追平整体正确率，仍可能几乎不会抽取槽位。[BF16 原始输出](../results/mlx-bf16-confirm96/requests.jsonl)

## 固定输出 32 个 token 的速度

在相同的 12 个输入上，MLX 每次强制解码 32 个 token，然后倒序再测。两遍的中位耗时分别从 BF16 的 2.14 和 2.18 秒降至直接 INT4 的 1.41 和 1.43 秒。这里记录的是从输入 token 到生成 token 的时间。真实请求按 EOS 停止，直接 PTQ 平均输出 40.5 个 token，BF16 平均为 16.4 个。固定长度的加速与真实请求更长的 P95 可以同时出现。[BF16 固定长度记录](../results/mlx-bf16-fixed32.json) · [INT4 固定长度记录](../results/mlx-int4-fixed32.json)

torchao 另取同一组输入的前 4 条做正序和倒序两遍，BF16 的中位耗时为 3.14 和 3.08 秒，直接 INT4 为 5.40 和 5.40 秒。这套 MPS 软件组合上的 INT4 即使生成相同数量的 token 也更慢。4 条输入仅用于诊断该设备的计算路径。[torchao BF16 记录](../results/torch-bf16-fixed32.json) · [torchao INT4 记录](../results/torch-int4-fixed32.json)

## 如何复核

实验设备是 32 GB 统一内存的 Apple M4。torchao 使用 PyTorch 2.7.1、torchao 0.11.0 及实际的 Metal INT4 计算内核，关闭 MPS 的 CPU 回退。MLX 使用 0.32.5。两套后端各自与自己的 BF16 配对。共记录 160 条不同开发指令在各方案下的 1,024 次原始输出，可复算评分和延迟。仓库也保留所用模型与数据版本、训练预算和量化权重哈希。训练和开发阶段使用公开的训练和 Work 开发分区，正式 Judge 保留。A100 的 CUDA 内核、显存和速度仍需在目标卡上单独验证。[复现步骤](PILOT.md) · [完整数据表](RESULTS.md) · [样本分区与数据来源](../results/data_manifest.json)

另用 12 条训练指令在 torchao 上实测了全部 56 个注意力或 MLP 组的局部量化误差，共覆盖 96 个答案预测位置。按该误差排名，前 8 组包含 7 个注意力组和第 2 号块的 MLP（块号从 0 开始）。这给出了可供评测的混合精度配置。电脑低电量时保留了校准结果，尚待测量该配置的端到端收益，以及 torchao 在第二批 96 条样本上的四组结果。可在本仓库根目录运行以下命令。[校准与排序](../results/torch-sensitivity.json)

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.pilot --backend torch --mode int4-sensitive --mask results/torch-sensitivity.json --count 64 --out results/torch-sensitive-dev64
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.studies.confirm_pilot --backend torch
.venv/bin/python -m quantstudy.analysis.pilot_report
.venv/bin/python -m quantstudy.validation.pilot_results
```
