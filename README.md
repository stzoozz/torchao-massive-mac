# Mixed-precision Qwen3 on an Apple M4

How much memory and request latency can quantization save while preserving a small language model’s ability to follow an instruction? These experiments measure Qwen3-1.7B on English intent classification and slot extraction. A request counts as correct when the generated JSON matches both the intent and every slot.

The [pilot](docs/REPORT.zh-CN.md) compares BF16, INT4 post-training quantization (PTQ), and INT4 quantization-aware training (QAT) on MASSIVE using MLX and PyTorch/torchao. The [follow-up study](docs/PRECISION-STUDY.zh-CN.md) fine-tunes a BF16 baseline first, then compares 8-, 6-, 4-bit and mixed-precision deployments. It also evaluates the seven-intent SNIPS dataset. See the [pilot tables](docs/RESULTS.md) and [follow-up findings](results/precision-study/findings.md) for measured accuracy, model bytes and latency.

## What changed on the M4

After BF16 LoRA tuning on 6,144 MASSIVE en-US training requests, Qwen3-1.7B answered 108 of 192 development requests correctly, up from 26 on the same panel. We then compressed the tuned model. Quality was measured on those 192 requests, and warm, end-to-end P95 latency on a separate panel of 48 requests at batch size one. Model size counts stored weight tensors and packing metadata. The measurements below use MLX.

| Deployment | Correct / 192 | Model size (GB) | P95 (s) |
|---|---:|---:|---:|
| Tuned BF16 | 108 | 3.441 | 2.95 |
| W6 PTQ | 108 | 1.724 | 2.00 |
| W8 attention, W4 MLP | 110 | 1.547 | 2.22 |
| W4 PTQ | 99 | 1.371 | 1.74 |
| W4 with QAT on the last MLP output projection | 74 | 1.371 | 2.03 |

W6 roughly halved model size. Its quality difference from tuned BF16 had a paired 95% interval of −2.6 to +2.6 percentage points. On 24 new requests, the median of three P95 measurements showed a 1.29× speedup. The narrower QAT experiment updated one projection and lost accuracy against direct W4. [Per-configuration findings and uncertainty](results/precision-study/findings.md) · [Repeated latency measurements](results/precision-study/repeat-edge-latency/summary.md)

Shuting Zhao scoped this independent study and chose the compression methods and comparisons to investigate. Codex assisted with implementation, experiment execution, and reporting. The code and records use public model and dataset releases. [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [MASSIVE en-US](https://huggingface.co/datasets/AmazonScience/massive) · [Snips benchmark and source license](https://github.com/snipsco/nlu-benchmark/tree/b86ac7f1577868c42158d0dec77db50956046696)

## Repository layout

| Location | Contents |
|---|---|
| [src/quantstudy/data](src/quantstudy/data) | Pinned checkpoint download, MASSIVE and SNIPS preparation. |
| [backends](src/quantstudy/backends), [quantization](src/quantstudy/quantization), [training](src/quantstudy/training) | MLX and torchao inference, precision calibration and export, BF16 adaptation and QAT recovery. |
| [evaluation](src/quantstudy/evaluation), [studies](src/quantstudy/studies) | Single-run measurements, paired experiment definitions and multi-run orchestration. |
| [analysis](src/quantstudy/analysis), [validation](src/quantstudy/validation) | Paired comparisons, reports, plots, and checks against saved outputs and local artifacts. |
| [tests](tests), [requirements](requirements) | Regression tests and backend-specific dependencies. |
| [docs](docs), [results](results) | Experiment guides and reports, per-request generations, timing records, training manifests, and figures. |
| `assets/`, `rerun/` | Local checkpoints, prepared data, and fresh run outputs. Both directories are ignored by Git. |

To add a precision recipe, implement the packing and inference behavior in the relevant backend, then register the candidate alongside its BF16 reference in [the study definitions](src/quantstudy/studies/design.py). The study runner invokes the same [single-request evaluation protocol](src/quantstudy/evaluation/protocol.py) for each candidate.

## Environment and data

Run the commands from the repository root. The recorded measurements used an Apple M4 with 32 GB unified memory, macOS 15.7.4 and Python 3.12.2. MLX and PyTorch use different Transformers versions. Install the environment for each backend you plan to run.

**MLX** (also used for data preparation and the regression suite)

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements/mlx.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

**PyTorch with torchao on MPS**

```sh
uv venv --python 3.12 .venv-torch
uv pip install --python .venv-torch/bin/python -r requirements/torch.txt
uv pip install --python .venv-torch/bin/python --no-deps -e .
```

**Prepare the model and MASSIVE**. The fetcher verifies the tokenizer, model shards and metadata against the pinned revision. Data preparation writes disjoint Work and Judge partitions. The experiments use Work training and development examples. MASSIVE en-US is licensed under CC BY 4.0. [Qwen3-1.7B checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [MASSIVE source](https://huggingface.co/datasets/AmazonScience/massive/tree/ed58ac423a2f4121720918bf5301577edce4ffd3/en-US) · [Data license](https://creativecommons.org/licenses/by/4.0/)

```sh
.venv/bin/python -m quantstudy.data.fetch_checkpoint
.venv/bin/python -m quantstudy.data.massive --output-dir assets/massive --report-json assets/data-manifest.json
cmp assets/data-manifest.json results/data_manifest.json
```

## Run a paired benchmark

Use fresh output directories. These commands compare BF16 and INT4 on the same 64 MASSIVE development requests, using the same backend and batch size of one. The comparison reports the paired accuracy change, P95 speedup and reduction in model bytes.

```sh
.venv/bin/python -m quantstudy.evaluation.pilot --backend mlx --mode bf16 --count 64 --out rerun/mlx-bf16
.venv/bin/python -m quantstudy.evaluation.pilot --backend mlx --mode int4 --count 64 --out rerun/mlx-int4
.venv/bin/python -m quantstudy.analysis.compare rerun/mlx-bf16 rerun/mlx-int4
```

The [pilot reproduction guide](docs/PILOT.md) covers torchao/MPS, QAT with a matched recovery control, and the confirmation panel. The [precision study reproduction steps](docs/PRECISION-STUDY.zh-CN.md#复现) cover BF16 LoRA adaptation, W4 recovery, mixed-precision calibration, and evaluation on MASSIVE and SNIPS.

## Verify the results

Run the regression suite in the MLX environment. To inspect recorded measurements directly, the paired comparison reads only the two archived result directories.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m quantstudy.analysis.compare results/mlx-bf16-dev64 results/mlx-int4-dev64
```

With the prepared MASSIVE data and both pilot recovery overlays in `assets/`, run the full pilot audit. It recomputes scores and timing aggregates, checks request order, and verifies recovery artifact hashes.

```sh
.venv/bin/python -m quantstudy.validation.pilot_results
```

To regenerate the figures from the saved summaries, install Matplotlib in the plotting environment.

```sh
uv pip install --python .venv/bin/python matplotlib
.venv/bin/python -m quantstudy.analysis.plot_pilot
.venv/bin/python -m quantstudy.analysis.plot_precision --quality-summary results/precision-study/extra/summary.json
```
