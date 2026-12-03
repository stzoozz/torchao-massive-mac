# 先微调 BF16，再比较不同的权重精度

实验用同一台 32 GB Apple M4，以 batch 1、单请求、无跨请求缓存的方式测量部署性能。模型为 Qwen3-1.7B，统一使用非思考提示、贪心解码、相同 tokenizer 和严格 JSON 评分。一次请求只有在意图和所有槽位均正确时才计为答对。权重大小使用十进制 GB，计入量化参数；峰值设备分配另行记录。

## 实验设计

| 阶段 | 训练数据与参数 | 评测 |
|---|---|---|
| MASSIVE 小预算参考 | 768 条训练指令，最后 4 个块的 LoRA，rank 16。合并回 BF16 后作为所有压缩方案的共同起点 | 96 条开发指令，每块 24 条。与旧实验的 160 条指令分开 |
| MASSIVE 较大预算参考 | 从原版 BF16 重新开始，用 6,144 条训练指令、最后 8 个块、rank 16。决定扩大训练预算时，已见过小预算参考的首批 24 条结果 | 单独预留之后的 48 条开发指令测端到端延迟 |
| SNIPS 替代任务 | 从原版 BF16 开始，用 1,536 条训练指令训练最后 6 个块。同一套 JSON 评分。对照模型使用公开原始权重 | 用完全相同的 48 条 SNIPS 开发指令比较原始与微调参考 |

LoRA 训练只在答案 token 上计算损失。共同的系统指令前缀在冻结层复用，训练层的前缀重新计算。各次训练均记录逐步损失、样本 ID、完整 token 预算、模型哈希及融合前向与重载的数值检查。6,144 条参考训练是针对这个本地研究新增的任务适配；其 token 数超出旧提案对候选恢复训练设定的上限。

所有压缩方案使用各自阶段同一份已融合的 BF16 权重。W8、W6、W4 表示解码器线性层使用原生打包的 8、6、4 位权重，激活保持 BF16，group size 为 128。混合配置将注意力投影保留在 W8、MLP 投影压为 W4。默认共享词嵌入与输出头保持 BF16；标记为 `emb8` 或 `emb4` 的扩展方案也量化这份共享权重，超出旧提案固定输出头的约束。

W4 的额外恢复实验用 128 条与参考微调不重叠的训练指令。普通训练对照和 QAT 均更新最后一个 MLP 的同一投影，使用相同的 128 步、样本顺序与优化器。QAT 在前向使用实际打包的 4 位投影，并在反向使用直通估计。其余 195 个投影在训练期间冻结并保持 W4。全部方案只访问公开训练与 Work 开发数据。

## 数据的难度差别

| 开发集 | 意图数 | 槽位名数 | 含槽位指令 | 平均槽位数 |
|---|---:|---:|---:|---:|
| MASSIVE en-US | 60 | 55 | 691 / 1,010 | 0.97 |
| SNIPS 英语 | 7 | 39 | 700 / 700 | 2.59 |

SNIPS 与语音助手设备的场景对应，意图类别较少，但每条开发指令都要抽取槽位；它可以检验模型在有实体的指令上能达到什么水平。我们保留了源文本、原始槽位名和实际出现在文本里的槽位值，并从上游训练集按意图分层划出开发集。另一个可选数据集 Banking77 提供 77 类银行业务意图，适合只测短标签输出。该数据集没有参加本轮实测。[SNIPS 原始数据及许可](https://github.com/snipsco/nlu-benchmark/tree/b86ac7f1577868c42158d0dec77db50956046696/2017-06-custom-intent-engines) · [SNIPS 数据校验记录](results/snips-manifest.json) · [Banking77 来源](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b#banking)

## 复现

在已完成 [README 环境和数据准备](README.md) 的仓库中使用 MLX 环境。新建实验目录可从头复现；保存过的训练权重和评测块分别带有训练记录、评测记录及 SHA-256。运行器会复用已完成且样本一致的计时块。

```sh
.venv/bin/python prepare_snips.py
.venv/bin/python adapt_bf16.py --out assets/massive-bf16-lora768 --record results/massive-bf16-lora768-training.json
.venv/bin/python adapt_bf16.py --examples 6144 --layers 8 --batch 8 --out assets/massive-bf16-lora6144 --record results/massive-bf16-lora6144-training.json
.venv/bin/python adapt_bf16.py --train-dir assets/snips/work --examples 1536 --layers 6 --batch 8 --out assets/snips-bf16-lora1536 --record results/snips-bf16-lora1536-training.json
.venv/bin/python recover_adapted_w4.py
.venv/bin/python recover_adapted_w4.py --strong
.venv/bin/python run_precision_study.py massive
.venv/bin/python run_precision_study.py massive-strong
.venv/bin/python run_precision_study.py snips
.venv/bin/python run_precision_study.py snips-adapted
.venv/bin/python summarize_precision.py
.venv/bin/python extended_precision.py --run massive-strong
.venv/bin/python extended_precision.py --run snips-adapted
.venv/bin/python extended_precision.py --report
```
