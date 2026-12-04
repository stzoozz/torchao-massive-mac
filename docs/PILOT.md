# Reproduce the BF16, INT4 and QAT pilot

Start with the [environment and data setup](../README.md#environment-and-data) at the repository root. The [measurement tables](RESULTS.md) and the [experiment report](REPORT.zh-CN.md) cover these runs.

## BF16 and post-training quantization

Run the commands below from the repository root. Choose a fresh output directory for each experiment. The example uses `rerun/` to keep a reproduction separate from the recorded measurements. Set `--mode bf16`, `int4`, or `int4-mlp` for the original checkpoint, all decoder projections quantized, or only MLP projections quantized. Quantized weights are physically packed. Group size is 128 and activations stay in BF16. The shared input embedding and output head stay BF16.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.pilot --backend torch --mode bf16 --count 64 --out rerun/torch-bf16
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.pilot --backend torch --mode int4 --count 64 --out rerun/torch-int4
.venv/bin/python -m quantstudy.evaluation.pilot --backend mlx --mode bf16 --count 64 --out rerun/mlx-bf16
.venv/bin/python -m quantstudy.evaluation.pilot --backend mlx --mode int4 --count 64 --out rerun/mlx-int4
.venv/bin/python -m quantstudy.analysis.compare rerun/torch-bf16 rerun/torch-int4
```

Each call uses a fresh KV cache, the official non-thinking chat template, greedy decoding, batch one, and a 192-token limit. The ontology lists 60 intents and 55 slot names. Strict accuracy requires the exact intent and every slot in a correctly structured JSON object. A separate diagnostic reads the intent label even when the slots structure is invalid. Inference runs are sequential. Each model warms up on four other requests, then processes identical evaluation IDs in the same order. Each latency starts with raw text and includes prompt tokenization, model execution and output decoding. Model loading, packing and scoring are excluded. The reported size counts unique model tensor storage including quantization metadata. MLX also reports peak active Metal allocations after warm-up. PyTorch 2.7.1 exposes no equivalent resettable MPS peak counter. Process RSS is a separate OS metric and is recorded for diagnostics.

The [torchao 0.11 layout](https://github.com/pytorch/ao/blob/f34b473e56b2e406d5a0ce5a0cea8453aaf87cb3/torchao/dtypes/uintx/tensor_core_tiled_layout.py) dispatches to PyTorch's [packed MPS operators](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/mps/operations/Quantized.mm). The loader checks for MPS registrations, BF16 model loading, count of packed projections and Metal placement of packed weights and quantization parameters. MLX uses its own groupwise affine quantized linear implementation. Comparing each backend to its own BF16 and direct PTQ controls preserves the numerical baseline. The A100 proposal uses a [different torchao 0.17 conversion](https://github.com/pytorch/ao/blob/02105d46c61dc80a8c9d39d5836e827ba3af8439/torchao/quantization/quantize_/workflows/int4/int4_tile_packed_to_4d_tensor.py#L112-L130) with a CUDA capability check. Its speed and numerical behavior require a separate CUDA run.

## Supervised recovery and matched control

Both arms start from the same original projection and frozen INT4 backbone. The trainable component is the last decoder block's MLP output projection. For the control, training uses the BF16 projection, followed by packing. For QAT, the forward pass computes the actual packed projection, and the backward pass uses a straight-through gradient. The PyTorch run uses torchao's weight fake quantizer for that gradient. Both use the same training rows, targets, answer-only cross-entropy, FP32 optimizer state and AdamW parameters. Identical frozen input activations are cached at answer-prediction positions. Packed-only overlays are reloaded into a fresh inference model. The optimizer and recovery-training buffers never contribute to deployment bytes. In the live experiment we used 48 distinct training examples twice, 96 updates per arm, and a learning rate of 0.0001.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.training.torchao_qat --checkpoint assets/Qwen3-1.7B --train assets/massive/work/train.jsonl --ontology assets/massive/work/ontology.json --examples 48 --steps 96 --lr 0.0001 --output-dir rerun/torch-recovery
.venv/bin/python -m quantstudy.training.mlx_qat --checkpoint assets/Qwen3-1.7B --train assets/massive/work/train.jsonl --ontology assets/massive/work/ontology.json --examples 48 --steps 96 --lr 0.0001 --output-dir rerun/mlx-recovery
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.pilot --backend torch --mode int4 --overlay rerun/torch-recovery/qat.safetensors --count 64 --out rerun/torch-qat
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.evaluation.pilot --backend torch --mode int4 --overlay rerun/torch-recovery/control.safetensors --count 64 --out rerun/torch-control
```

Use `.venv/bin/python`, `--backend mlx` and the MLX overlays to score the corresponding MLX arms. Training JSON records list training IDs, token budgets, losses, gradient norms and overlay hashes. The local overlays live under `assets/{torch,mlx}-recovery48/`; the repository stores code and measurement records.

## Layer sensitivity and latency diagnostics

The torchao calibration ranks 56 attention/MLP groups using relative squared projection error. Dense and packed projections receive the same activations from the packed backbone. The selection uses only answer positions on 12 deterministic training utterances. The eight groups with the largest average relative squared error retain BF16. This heuristic targets average local distortion and its value must be tested on whole model outputs.

```sh
.venv-torch/bin/python -m quantstudy.quantization.torchao_sensitivity --checkpoint assets/Qwen3-1.7B --train assets/massive/work/train.jsonl --ontology assets/massive/work/ontology.json --examples 12 --positions 8 --keep 8 --out rerun/sensitivity.json
.venv-torch/bin/python -m quantstudy.evaluation.pilot --backend torch --mode int4-sensitive --mask rerun/sensitivity.json --count 64 --out rerun/torch-sensitive
.venv/bin/python -m quantstudy.evaluation.fixed_length --backend mlx --mode bf16 --count 12 --out rerun/mlx-bf16-fixed32.json
.venv/bin/python -m quantstudy.evaluation.fixed_length --backend mlx --mode int4 --count 12 --out rerun/mlx-int4-fixed32.json
```

The fixed-length diagnostic uses identical inputs, an unreachable stop token and exactly 32 decoding steps. It times from token IDs to generated IDs. This helps distinguish inference speed at equal work from longer responses that a quantized model can generate on the actual task. Run `.venv/bin/python -m quantstudy.analysis.outputs` on a complete benchmark directory to inspect formatting failures and output lengths.

## Confirmation and audit

The [confirmation plan](../results/confirmation-plan.json) fixes the next 96 visible development requests after the 64 used for exploration. The four arms rotate execution order across four blocks of 24 requests. Each model is loaded in a fresh process and warmed up before each block. The driver resumes completed blocks and retains interrupted raw observations locally. Create the training overlays under `assets/torch-recovery48` and `assets/mlx-recovery48` for this driver. To run a new timing block alongside the recorded results, call the benchmark CLI with `--offset 64 --count 96` and a fresh output path.

```sh
.venv/bin/python -m quantstudy.validation.tokenization
.venv-torch/bin/python -m quantstudy.validation.tokenization
.venv/bin/python -m quantstudy.studies.confirm_pilot --backend mlx
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-torch/bin/python -m quantstudy.studies.confirm_pilot --backend torch
.venv/bin/python -m quantstudy.analysis.pilot_report
.venv/bin/python -m quantstudy.validation.pilot_results
```

The tokenizer check compares the inference template and training tokenizer, including EOS, on 48 training examples and the first 192 development examples. The result verifier checks exact scores from raw generations, paired IDs and order, gold labels, tensor artifact hashes, and timing aggregates. Development-set uncertainty intervals are descriptive. The timing workload and software stack measure this Apple device. No cloud GPU is used.
