# 先微调 BF16，再比较不同的权重精度

实验用同一台 32 GB Apple M4，以 batch 1、单请求、无跨请求缓存的方式测量部署性能。模型为 Qwen3-1.7B，统一使用非思考提示、贪心解码、相同 tokenizer 和严格 JSON 评分。一次请求只有在意图和所有槽位均正确时才计为答对。权重大小使用十进制 GB，计入量化参数；峰值设备分配另行记录。

## MASSIVE 结果

**原始 BF16 在 192 条新指令上严格答对 26 条，任务微调后答对 108 条。** 固定微调权重之后，W8 得到 112 条、W6 得到 108 条。若关心低于 1.6 GB 的模型，注意力 W8、MLP W4 的配置值得作为下一轮搜索的起点，得到 110 条。下表按不同请求集明确列出质量与端到端延迟。

| 强参考及其压缩方案 | 新请求严格正确，batch 8 | 单请求严格正确 | 权重 GB | 单请求 P95，秒 |
|---|---:|---:|---:|---:|
| 公开原始 BF16 | 26/192 | 10/48 | 3.441 | 2.80 |
| 微调 BF16 | 108/192 | 34/48 | 3.441 | 2.95 |
| W8 权重 | 112/192 | 34/48 | 2.076 | 2.14 |
| W6 权重 | 108/192 | 34/48 | 1.724 | 2.00 |
| 注意力 W8、MLP W4 | 110/192 | 33/48 | 1.547 | 2.22 |
| 训练数据选 8 组 W8，其余 W4 | 106/192 | 32/48 | 1.422 | 2.19 |
| 直接 W4 PTQ | 99/192 | 32/48 | 1.371 | 1.74 |
| W4 加普通恢复训练 | 74/192 | 25/48 | 1.371 | 2.01 |
| W4 加 QAT | 74/192 | 23/48 | 1.371 | 2.03 |
| W4，另将共享输入与输出权重压到 W4 | 96/192 | 30/48 | 0.914 | 1.85 |

在相同的 192 条指令上，W8 相对微调 BF16 的准确率差为 +2.08 个百分点，配对 bootstrap 的 95% 区间为 [0.00, +4.69]。W6 的点估计为 0.00，区间为 [−2.60, +2.60]；注意力 W8、MLP W4 为 +1.04，区间为 [−3.12, +5.21]。这些是各候选在这批开发样本上的单独区间，筛选了多组配置，最终的 1 个百分点精度门槛需要在冻结候选后另行判断。直接 W4 丢了 9 个净正确答案；进一步只训练最后一个投影的两种方法都比直接 W4 又少 25 个。在 137 条含槽位的新指令中，原始 BF16 只对 1 条，微调 BF16 对 75 条，W8 对 78 条。[准确率与区间图](../results/precision-study/figures/massive-strong-fresh-quality.png) · [模型大小与延迟图](../results/precision-study/figures/massive-strong-timed.png) · [逐模型成对比较](../results/precision-study/extra/summary.md) · [单请求延迟及内存表](../results/precision-study/summary.md)

W8 已导出为本机可直接加载的 MLX 模型。权重张量共 2,075,904,000 字节，整个目录含 tokenizer 与配置共 2,091,970,251 字节。从磁盘直接重载后，3 条预先按评测顺序选取的请求都重现了存档文本、生成长度和结束状态。本地模型目录 `assets/deployments/massive-strong-w8/` · [重载校验及权重 SHA-256](../results/precision-study/massive-strong-w8-export.json)

较小预算也实际跑过。只用 768 条训练指令时，BF16 在独立的 96 条面板上答对 25 条，原始 BF16 为 16 条，W8 为 24 条，注意力 W8、MLP W4 为 28 条。这一轮与 6,144 条训练的主表使用不同评测面板；每轮都带同面板原始 BF16 对照。[小预算完整结果](../results/precision-study/summary.md)

另外固定 24 条从未用于上述实验的 MASSIVE 请求，按三种顺序轮换 BF16、W8 和 W6，每轮重新加载并预热。三轮 P95 的中位数分别为 **1.779、1.456、1.381 秒**，即 W8 加速 **1.22×**、W6 加速 **1.29×**。三种配置各自重复三遍时 24 条输出逐字一致。上表的 48 条与本次的 24 条来自不同请求，因而两种协议会给出不同的绝对延迟。[三轮逐块延迟](../results/precision-study/repeat-edge-latency/summary.md)

## 原生 PyTorch / torchao 在同一台 Mac 上怎么样

从相同的强 BF16 权重出发，在强参考的首个 24 条单请求面板上重测。三种模式都固定最后一个位置的输出头、禁用 CPU fallback，在 MPS 上运行。W8 由 torchao 生成逐输出通道的有符号 8 位权重，再直接调用 PyTorch 的 MPS `_weight_int8pack_mm`。这一量化粒度与 MLX 的 group size 128 不同。

| PyTorch 2.7.1 / torchao 0.11.0 | 严格正确 | 正常生成 EOS | 全部请求生成 token | 权重 GB | 单请求 P95，秒 |
|---|---:|---:|---:|---:|---:|
| BF16 | 16/24 | 24/24 | 505 | 3.441 | 2.62 |
| 原生算子 W8 | 16/24 | 24/24 | 505 | 2.033 | 2.58 |
| torchao W4 | 2/24 | 8/24 | 3,423 | 1.371 | 15.09 |

在这个版本和面板上，W8 缩小了模型，延迟接近 BF16。W4 有 16 条生成到 192 token 上限，推高了实际请求延迟。MLX 同 24 条的 BF16、W8、W4 分别答对 16、16、13 条。选择端侧方案时，需要把实际运行库、量化格式与硬件一起写入任务规格。[PyTorch 单请求原始输出](../results/precision-study/torch-strong24) · [原生 W8 实现及运行前检查](../src/quantstudy/backends/torchao_precision.py)

## 要不要换成 SNIPS

SNIPS 的所有开发请求都有槽位。从同一份公开模型微调 1,536 条后，新面板上的严格正确数从 **0/192 升到 96/192**，W8 为 **94/192**。直接 W4 降到 **51/192**，相对微调 BF16 低 23.44 个百分点，95% 配对区间为 [−30.21, −16.15]。三种微调后的配置在意图标签上却都答对 186/192。压缩敏感的是完整槽位预测。在 48 条单请求上，BF16、W8、W4 的端到端 P95 分别为 2.42、1.60、1.27 秒；共享输出头也用 W4 后为 0.96 秒，但新面板只有 48/192 严格正确。[SNIPS 误差区间](../results/precision-study/extra/summary.md)

**建议保留 MASSIVE 作为主任务，把 SNIPS 作为第二个验证任务。** MASSIVE 已能区分强 BF16、可用的中等位宽及激进压缩。在 SNIPS 上，意图识别已接近饱和，4 位模型仍会丢失许多槽位。两者使用了不同的微调样本预算和任务标签，分数不适合拿来给数据集排绝对难度。

任务发布时可以提供固定的任务微调 BF16 作为起点并附上训练配方。给 agent 同一套公开训练与开发集，允许它选择逐组位宽、零训练 PTQ 或预算内恢复训练。提交物是能在目标设备离线加载的权重和可复现配方。在独立 Judge 上先比较整条指令正确率，然后在合格候选中比较实际占用字节及相同请求的单请求 P95。若仍采用旧提案的 1 个百分点门槛，应在搜索前冻结门槛和正式评测集。192 条开发样本中两道题已经相当于 1.04 个百分点。当前结果支持把 M4 定义成这一版任务的目标设备；如果仍沿用 A100，需用那块卡的原生算子重新测量。

## 实验设计

| 阶段 | 训练数据与参数 | 评测 |
|---|---|---|
| MASSIVE 小预算参考 | 768 条训练指令，最后 4 个块的 LoRA，rank 16。合并回 BF16 后作为所有压缩方案的共同起点 | 96 条开发指令，每块 24 条。与旧实验的 160 条指令分开 |
| MASSIVE 较大预算参考 | 从原版 BF16 重新开始，用 6,144 条训练指令、最后 8 个块、rank 16。决定扩大训练预算时，已见过小预算参考的首批 24 条结果 | 单独预留之后的 48 条开发指令测端到端延迟 |
| SNIPS 替代任务 | 从原版 BF16 开始，用 1,536 条训练指令训练最后 6 个块。同一套 JSON 评分。对照模型使用公开原始权重 | 用完全相同的 48 条 SNIPS 开发指令比较原始与微调参考 |

三次 BF16 LoRA 训练都在这台 Mac 本机完成。6,144 条 MASSIVE 训练耗时 20 分 54 秒，更新 498 万个参数，记录的 MLX 峰值为 7.50 GB，累计 3,194,472 个任务 token。768 条训练耗时 1 分 36 秒。SNIPS 的 1,536 条训练耗时 5 分 50 秒。三份 BF16 checkpoint 在融合并重载后，校验输入上的最大 logit 差均为 0。[MASSIVE 训练记录](../results/massive-bf16-lora6144-training.json) · [SNIPS 训练记录](../results/snips-bf16-lora1536-training.json)

LoRA 训练只在答案 token 上计算损失。共同的系统指令前缀在冻结层复用，训练层的前缀重新计算。各次训练均记录逐步损失、样本 ID、完整 token 预算、模型哈希及融合前向与重载的数值检查。6,144 条参考训练是针对这个本地研究新增的任务适配；其 token 数超出旧提案对候选恢复训练设定的上限。

所有压缩方案使用各自阶段同一份已融合的 BF16 权重。W8、W6、W4 表示解码器线性层使用原生打包的 8、6、4 位权重，激活保持 BF16，group size 为 128。固定混合配置将注意力投影保留在 W8、MLP 投影压为 W4。较大预算参考另有一组数据驱动的配置，在 16 条独立训练指令的答案位置上测量 56 个注意力或 MLP 组的相对输出误差，把误差最大的 8 组提高到 W8，其他组保留 W4。默认共享词嵌入与输出头保持 BF16。标记为 `emb8` 或 `emb4` 的扩展方案也量化这份共享权重，超出旧提案固定输出头的约束。

原 #429 的候选只能在每个分组中选 W4 或 BF16，输出头固定，且至少有一组 W4。本文把 W8、W6 及含 W8 的混合精度纳入探索，是按你提出的「让 agent 自选精度」重新设计任务。现有提案还使用原版 BF16、A100 和三个分块 P95 的中位数。本地开发测量与提案的正式评分分开解读。[原提案](https://github.com/OpenRSI-Foundation/OpenRSI-Index/discussions/429)

W4 的额外恢复实验用 128 条与参考微调不重叠的训练指令。普通训练对照和 QAT 均更新最后一个 MLP 的同一投影，使用相同的 128 步、样本顺序与优化器。QAT 在前向使用实际打包的 4 位投影，并在反向使用直通估计。其余 195 个投影在训练期间冻结并保持 W4。全部方案只访问公开训练与 Work 开发数据。

## 数据的难度差别

| 开发集 | 意图数 | 槽位名数 | 含槽位指令 | 平均槽位数 |
|---|---:|---:|---:|---:|
| MASSIVE en-US | 60 | 55 | 691 / 1,010 | 0.97 |
| SNIPS 英语 | 7 | 39 | 700 / 700 | 2.59 |

SNIPS 与语音助手设备的场景对应，意图类别较少，但每条开发指令都要抽取槽位；它可以检验模型在有实体的指令上能达到什么水平。我们保留了源文本、原始槽位名和实际出现在文本里的槽位值，并从上游训练集按意图分层划出开发集。另一个可选数据集 Banking77 提供 77 类银行业务意图，适合只测短标签输出。该数据集没有参加本轮实测。[SNIPS 原始数据及许可](https://github.com/snipsco/nlu-benchmark/tree/b86ac7f1577868c42158d0dec77db50956046696/2017-06-custom-intent-engines) · [SNIPS 数据校验记录](../results/snips-manifest.json) · [Banking77 来源](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b#banking)

## 怎样解释这组测量

单请求端到端 P95 涵盖文本编码、完整 prefill、逐 token 的贪心生成及解码。每块先用另外 3 条指令预热，无跨请求 KV cache。计时使用最后一个位置的隐状态计算词表分数，两种质量测量都记录路径版本 `last-position-head-v1`。早先的试跑为每个提示位置计算完整词表分数，会夸大 prefill 开销，已移出本报告。模型输出长度会影响端到端延迟。

较大预算的 MASSIVE 与 SNIPS 各抽取 48 条开发请求测单请求延迟。另各用 192 条新请求以 batch 8 测准确率，并额外运行 16 条重复请求核对 batch 1 与 batch 8 的生成差异。15 个模型与数据集组合中，这 16 条重叠请求的严格评分都逐条一致；个别生成文本有变化。192 条的准确率与区间只统计新请求；延迟只取 batch 1 的记录。配对区间按相同输入计算，同一设备上的一次实验无法估计其他机器间的差异。

一个评分例子能说明 56% 的含义。对开发指令 “do i have any calendar events today”，金标只含意图 `calendar_query` 和日期 `today`。微调 BF16 多给了 `event_name=calendar events`，因此整条计错；W8 删除了这个多余槽位。反过来，对 “upcoming events”，BF16 给出金标 `calendar_query`，W8 改成了 `recommendation_events`。两题都使用同一份人工标注。[BF16 逐条输出](../results/precision-study/extra/massive-strong/adapted-bf16/requests.jsonl) · [W8 逐条输出](../results/precision-study/extra/massive-strong/adapted-w8/requests.jsonl)

还单独试过在批量质量筛选中复用 482 个固定系统提示 token。32 条 MASSIVE 请求里，BF16 的 32 条生成与完整 prefill 逐 token 相同，W8 为 29/32，其中有 1 条严格评分改变。主表继续按每次请求完整 prefill 计算。[共享前缀核对记录](../results/precision-study/static-prefix-check/comparison-w8.json)

## 复核

两套 BF16 参考下的普通恢复和 QAT 都分别重新训练了一次。4 个产物的打包权重、尺度和偏置逐张量重现。另从原提案加载评分器，对 110 个实验或计时块中的 **5,248 条模型输出**复算；每条的严格正确与 JSON 结构判断都和实验记录一致。此数量包含同一请求在不同配置或在不同轮次的多次生成。[768 条参考的恢复重训](../results/precision-study/adapted-w4-reproduction.json) · [6,144 条参考的恢复重训](../results/precision-study/strong-w4-reproduction.json) · [原提案评分器核验](../results/precision-study/proposal-scorer-crosscheck.json)

## 复现

以下是从头运行完整研究的顺序。请在独立的本地仓库副本中操作，使用该副本自己的虚拟环境。先完成 [README 环境和数据准备](../README.md#environment-and-data)，再将副本中的历史 `results/` 改名保留，创建一个空的 `results/`，并确保各个训练输出目录尚未创建。从副本的仓库根目录执行以下命令。训练入口要求新的权重目录和记录路径，评测入口会复用已经完成且样本一致的计时块。

```sh
.venv/bin/python -m quantstudy.data.snips
.venv/bin/python -m quantstudy.training.bf16_lora --out assets/massive-bf16-lora768 --record results/massive-bf16-lora768-training.json
.venv/bin/python -m quantstudy.training.bf16_lora --examples 6144 --layers 8 --batch 8 --out assets/massive-bf16-lora6144 --record results/massive-bf16-lora6144-training.json
.venv/bin/python -m quantstudy.training.bf16_lora --train-dir assets/snips/work --examples 1536 --layers 6 --batch 8 --out assets/snips-bf16-lora1536 --record results/snips-bf16-lora1536-training.json
.venv/bin/python -m quantstudy.training.recover_w4
.venv/bin/python -m quantstudy.training.recover_w4 --strong
.venv/bin/python -m quantstudy.quantization.mlx_calibration
.venv/bin/python -m quantstudy.studies.run_precision massive
.venv/bin/python -m quantstudy.studies.run_precision massive-strong
.venv/bin/python -m quantstudy.studies.run_precision snips
.venv/bin/python -m quantstudy.studies.run_precision snips-adapted
.venv/bin/python -m quantstudy.analysis.precision_report
.venv/bin/python -m quantstudy.studies.extended_quality --run massive-strong
.venv/bin/python -m quantstudy.studies.extended_quality --run snips-adapted
.venv/bin/python -m quantstudy.studies.extended_quality --report
```

另可用以下命令导出并重载 W8、重做原生 PyTorch MPS 小面板、核对恢复训练和三轮重复延迟。导出目标及 replay 路径需为空，已有结果保存在 `results/precision-study/`。已完成的重复延迟结果可用 `.venv/bin/python -m quantstudy.studies.repeat_latency --report` 直接复核。

```sh
.venv/bin/python -m quantstudy.quantization.export_mlx massive-strong adapted-w8 rerun/massive-strong-w8
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.torch_panel --mode bf16 --out rerun/torch-strong-bf16
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.torch_panel --mode w4 --out rerun/torch-strong-w4
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.torch_panel --mode w8-native --out rerun/torch-strong-w8
.venv/bin/python -m quantstudy.training.recover_w4 --replay-to rerun/recovery-768
.venv/bin/python -m quantstudy.training.recover_w4 --strong --replay-to rerun/recovery-6144
.venv/bin/python -m quantstudy.studies.repeat_latency
```
