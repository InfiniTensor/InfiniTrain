# InfiniTrain

[![CI](https://github.com/InfiniTensor/InfiniTrain/actions/workflows/format-check.yaml/badge.svg)](
https://github.com/InfiniTensor/InfiniTrain/actions
)
[![Issues](https://img.shields.io/github/issues/InfiniTensor/InfiniTrain)](
https://github.com/InfiniTensor/InfiniTrain/issues
)
[![PR](https://img.shields.io/github/issues-pr/InfiniTensor/InfiniTrain)](
https://github.com/InfiniTensor/InfiniTrain/pulls
)
[![License](https://img.shields.io/github/license/InfiniTensor/InfiniTrain)](
https://github.com/InfiniTensor/InfiniTrain/blob/master/LICENSE
)

A from-scratch C++ training framework for large-scale models with multi-dimensional distributed parallelism.

## 🚀 Quick Start

### System Requirements

#### Hardware Requirements

- **Recommended**: NVIDIA Ampere-class GPUs (A100/A800) or newer

#### Software Requirements

- **CUDA / NCCL**: Latest stable versions
- **gcc / g++**: Version **13+**
- **CMake**: Version **3.13+**

### Installation

```bash
mkdir build
cd build
cmake .. -DUSE_CUDA=ON -DUSE_NCCL=ON
make -j
```

Build Options:

- `USE_CUDA=ON`

  Enable CUDA backend support.

- `USE_NCCL=ON`

  Enable NCCL-based distributed communication.

- `CMAKE_CUDA_ARCHITECTURES`

  Override the default CUDA architectures (`75;80;90`). For an RTX 5090
  (`sm_120`), use CUDA Toolkit 12.8 or newer and configure a separate build:

  ```bash
  cmake -S . -B build-5090 -DUSE_CUDA=ON -DUSE_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=120
  cmake --build build-5090 --parallel
  ```

> For CPU-only builds, set `USE_CUDA=OFF` and `USE_NCCL=OFF`.

For CPU vision workloads, CPU Conv2d backward matrix products can optionally
use oneDNN 3 instead of Eigen. The forward pass still uses Eigen. The default
build needs no oneDNN dependency.

```bash
cmake -S . -B build-onednn -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_NCCL=OFF -DUSE_ONEDNN_CONV_GEMM=ON
cmake --build build-onednn --parallel --target cifar10_benchmark_cpu
OMP_NUM_THREADS=4 ./build-onednn/cifar10_benchmark_cpu \
  --arch=resnet18 --batch_size=128 --warmup=1 --steps=3
```

Install the oneDNN development package first. If CMake does not find it,
set `-Ddnnl_DIR=<directory containing dnnl-config.cmake>`.
When using an OpenMP build of oneDNN, control the CPU thread count with
`OMP_NUM_THREADS`. This option keeps FP32 and the existing tensor layouts,
but the two libraries may accumulate products in different orders. Do not
expect bit-for-bit equality when switching backends mid-training.

For CIFAR-sized dense 3×3 convolutions and stride-2 1×1 projections, add
`-DUSE_ONEDNN_DIRECT_CONV=ON` to bypass the framework's im2col/col2im tiles.
The option is off by default. NCHW tensors are unchanged at the public
boundary; only the convolution uses temporary private layouts. Eligible layers use direct
convolution first; the GEMM option still applies to its other shapes.

For an experimental FP32 backward path on AVX-512F CPUs, additionally
enable `-DUSE_ONEDNN_WINOGRAD_CPU=ON`. This only changes the input and
weight gradients for selected dense 3×3, stride-one CIFAR ResNet shapes at
batch 128. All other shapes and CPUs without AVX-512F use the existing
paths; the forward pass is unchanged. Reuse the same build options when
resuming a bitwise-reproducible run.

## ✨ InfiniTrain Overview

### ✔ Support Matrix

| Category                  | Feature                         | Description                                          | Status      |
| ------------------------- | ------------------------------- | ---------------------------------------------------- | ----------- |
| Model Support             | GPT-2                           | Decoder-only Transformer language model              | ✔ Supported |
|                           | LLaMA 3                         | Modern LLaMA-family Transformer architecture         | ✔ Supported |
|                           | Qwen3-8B                        | Qwen3 8B language model with QK norm and GQA         | ✔ Supported |
|                           | TinyMixtral (MoE)               | Single-GPU and distributed EP training validation    | ✔ Supported |
|                           | DeepSeek-V3                     | Large-scale MoE-based language model                 | 🗓 Planned   |
| Precision                 | Multiple Data Type              | FP32, BF16                                           | ✔ Supported |
|                           | Mixed Precision                 | Autocast-based BF16 compute with FP32 accumulation   | ✔ Supported |
| Distributed Training      | Data Parallel (DP)              | Parameter-server-style data parallelism              | ✔ Supported |
|                           | Distributed Data Parallel (DDP) | Collective-based data parallelism                    | ✔ Supported |
|                           | Tensor Parallelism (TP)         | Intra-layer tensor sharding                          | ✔ Supported |
|                           | Sequence Parallelism (SP)       | Sequence dimension sharding                          | ✔ Supported |
|                           | Context Parallelism (CP)        | Long-sequence sharding with ring/all-to-all attention | ✔ Supported |
|                           | Pipeline Parallelism (PP)       | GPipe, 1F1B scheduling, Virtual Pipeline (vPP)       | ✔ Supported |
|                           | Expert Parallelism (EP)         | Expert sharding and AllGather-based token dispatch   | ✔ Supported |
|                           | Hybrid Parallelism              | TP + SP + CP + EP + DDP + PP combinations            | ✔ Supported |
|                           | Multi-process Launch            | `infini_run` and thread-based launch modes           | ✔ Supported |
| Core Components           | Multi-backend                   | CPU and CUDA execution backends                      | ✔ Supported |
|                           | Multi-node Distributed Training | Distributed execution across multiple nodes          | ✔ Supported |
|                           | Transformer Abstraction         | Generic Transformer structure abstraction            | ✔ Supported |
|                           | Backend Registries              | Device / CCL / dtype abstraction and registration    | ✔ Supported |
|                           | PrivateUse1 Backend Extension   | External runtime / CCL / kernel registration         | ✔ Supported |
|                           | Kernel Dispatcher               | Kernel registration and dynamic dispatch mechanism   | ✔ Supported |
|                           | Autograd                        | Automatic differentiation engine                     | ✔ Supported |
|                           | Autocast                        | Automatic mixed precision runtime                    | ✔ Supported |
|                           | Checkpointing                   | Custom format; model/optimizer/trainer state resume  | ✔ Supported |
|                           | Learning Rate Schedulers        | PyTorch-style API; Megatron-style warmup / decay     | ✔ Supported |
| Fine-tuning               | LoRA                            | Memory-efficient fine-tuning with merge / unmerge    | ✔ Supported |
| Memory Optimizations      | ZeRO Stage-1                    | Sharded optimizer states for DDP                     | ✔ Supported |
|                           | ZeRO Stage-2                    | Sharded gradients across DDP ranks                   | ✔ Supported |
|                           | Activation Recomputation        | Reentrant/non-reentrant; none/uniform/block          | ✔ Supported |
| Performance Optimizations | Compute–Comm Overlap            | Explicit scheduling to hide communication latency    | ✔ Supported |
|                           | DDP Gradient Bucketing          | Deferred and bucketed gradient synchronization       | ✔ Supported |
| Execution Mode            | Training Mode                   | Full forward–backward training with autograd         | ✔ Supported |
|                           | `no_grad` Inference             | Forward-only execution without gradient tracking     | ✔ Supported |
| Debugging & Tooling       | Built-in Profiler               | Kernel-level performance profiling                   | ✔ Supported |
|                           | Precision Alignment Checker     | Function / Module precision checks and E2E loss diff | ✔ Supported |
|                           | CTest + GTest Infrastructure    | Automated unit tests with CTest integration          | ✔ Supported |
|                           | Automated Benchmarking          | One-click execution, log analysis and Feishu export  | ✔ Supported |

## 🏋️ Training

Each model in the `example/` directory is compiled into an independent executable.
For example, the `llama3` example produces a binary named `llama3`.

To view available runtime options:

```bash
./build/llama3 --help
```

`--help` shows only the model's options. Use `--helpfull` to include all options
from third-party libraries.

### Getting Started

#### Prepare Datasets and Weights

Run the asset preparation script from the repository root. Prepared files are
written to `data/` by default.

```bash
# MNIST dataset
./scripts/assets/prepare-infinitrain-assets.sh mnist

# GPT-2 124M weights, tokenizer, and tokenized TinyShakespeare data
./scripts/assets/prepare-infinitrain-assets.sh gpt2

# LLaMA 3.2 1B weights and tokenized TinyShakespeare data
HF_TOKEN=hf_xxx ./scripts/assets/prepare-infinitrain-assets.sh llama3
```

Preparing LLaMA requires access to the gated
`meta-llama/Llama-3.2-1B` repository. Accept its license on Hugging Face and
provide `HF_TOKEN`, or authenticate with `hf auth login`, before running the
command. The complete LLaMA preparation requires approximately 8.5 GB of free
disk space, including the downloaded checkpoint and converted FP32 weights.

Use `DATA_DIR` to write the assets elsewhere, or prepare all supported assets
in one invocation:

```bash
DATA_DIR=/path/to/data \
HF_TOKEN=hf_xxx \
./scripts/assets/prepare-infinitrain-assets.sh all
```

#### Model Examples

The generated files can be passed directly to the corresponding executables:

##### MNIST

```bash
./build/mnist \
  --device cpu \
  --dataset data/mnist
```

##### GPT-2 124M

```bash
./build/gpt2 \
  --device cuda \
  --input_bin data/gpt2/tiny_shakespeare_train.bin \
  --input_val_bin data/gpt2/tiny_shakespeare_val.bin \
  --tokenizer_bin data/gpt2/gpt2_tokenizer.bin \
  --llmc_filepath data/gpt2/gpt2_124M.bin \
  --num_iteration 10
```

##### LLaMA 3.2 1B

```bash
./build/llama3 \
  --device cuda \
  --input_bin data/llama3/tiny_shakespeare_train.bin \
  --input_val_bin data/llama3/tiny_shakespeare_val.bin \
  --llmc_filepath data/llama3/llama3.2_1B_fp32.bin \
  --num_iteration 10
```

##### Qwen3 8B

```bash
./build/qwen3 \
  --device cuda \
  --input_bin data/qwen3/tiny_shakespeare_train.bin \
  --llmc_filepath data/qwen3/qwen3-8b-fp32.llmc \
  --num_iteration 10
```

Qwen3-8B uses approximately 31 GB for FP32 model weights. Full-parameter training
therefore requires tensor or pipeline parallelism (for example,
`--tensor_parallel 8`) rather than a single 80 GB device when optimizer states
are allocated. The input tokens and LLMC checkpoint must use the Qwen3 tokenizer.

### Launch Modes

GPT-2, LLaMA, and Qwen3 training support both thread-based and process-based launches.
The examples below use LLaMA, but the same launch modes also apply to the other models.

#### Direct Launch

Running a model executable directly uses one process and one device by default.
Set `--nthread_per_process` to use multiple execution threads and devices in the
same process:

```bash
./build/llama3 \
  --device cuda \
  --input_bin data/llama3/tiny_shakespeare_train.bin \
  --llmc_filepath data/llama3/llama3.2_1B_fp32.bin \
  --nthread_per_process 8 \
  --num_iteration 10
```

#### Single-node Multi-process Launch

Use `infini_run` to start multiple training processes on one node. Each process
uses one execution thread by default:

```bash
./build/infini_run \
  --nnodes=1 \
  --nproc_per_node=8 \
  ./build/llama3 \
    --device cuda \
    --input_bin data/llama3/tiny_shakespeare_train.bin \
    --llmc_filepath data/llama3/llama3.2_1B_fp32.bin \
    --num_iteration 10
```

#### Multi-node Multi-process Launch

Run the following command on every node with the same rendezvous settings and
a distinct `node_rank`:

```bash
./build/infini_run \
  --nnodes=2 \
  --nproc_per_node=4 \
  --node_rank=[rank_id] \
  --rdzv_endpoint=[master_addr]:29500 \
  --rdzv_id=[job_id] \
  ./build/llama3 \
    --device cuda \
    --input_bin data/llama3/tiny_shakespeare_train.bin \
    --llmc_filepath data/llama3/llama3.2_1B_fp32.bin \
    --num_iteration 10 \
    --tensor_parallel 2 \
    --pipeline_parallel 2 \
    --sequence_parallel
```

`--nproc_per_node` and `--nthread_per_process` can be combined. The total
training world size is:

```text
world_size = nnodes × nproc_per_node × nthread_per_process
```

### Parallelism Strategies

Parallel ranks use the axis order `TP -> CP -> EP -> DP -> PP`; dense models
omit `EP`, and `SP` is coupled with `TP`.

#### Tensor Parallelism (TP)

```bash
--tensor_parallel 4        # 4-way tensor parallelism
--sequence_parallel        # Enable sequence parallelism (requires TP > 1)
```

#### Context Parallelism (CP)

GPT-2, LLaMA 3, and Qwen3-8B can shard long sequences across CP ranks:

```bash
--context_parallel 4  # 4-way context parallelism
--cp_comm_type p2p    # all_gather, p2p (default), a2a, or a2a+p2p
--attention_cp_layout zigzag  # contiguous or zigzag (default)
```

Use `--hierarchical_context_parallel_sizes A,P` with `a2a+p2p`, where
`A × P` must equal the CP size. See
[Context Parallel usage guide](docs/context_parallel_usage_guide.md) for
communication-mode tradeoffs, layout behavior, and divisibility requirements.

#### Expert Parallelism (EP)

MoE training supports Expert Parallelism (EP), allowing experts to be distributed across ranks. The current implementation uses an `AllGather`-based token dispatcher to exchange token data across ranks and route tokens to their corresponding experts.

The distributed TinyMixtral example validates cross-rank token dispatch, local expert computation, and gradient aggregation and synchronization. Dense and MoE communication topology views describe the corresponding process groups for distributed execution.

#### Distributed Data Parallelism (DDP)

For a direct launch with TP and PP disabled, the following starts eight
data-parallel workers in one process:

```bash
--nthread_per_process 8  # 8-way DDP when TP=1 and PP=1
```

For all launch modes, the data-parallel size is derived from the total world
size after accounting for tensor, context, and pipeline parallelism:

```text
data_parallel_size = world_size / (tensor_parallel × context_parallel × pipeline_parallel)
```

#### Pipeline Parallelism (PP)

```bash
--pipeline_parallel 8     		# 8 pipeline stages
--virtual_pipeline_parallel 4  	# Virtual pipeline for better load balancing
```

#### Combining Parallelism Strategies

Multiple parallelism strategies (TP, SP, CP, EP, DDP, PP) can be freely combined to
scale training across devices and nodes.
MoE models additionally support EP; supported combinations depend on the model and configuration.

## 🗺 Roadmap

- **2025/03/10** — InfiniTrain **v0.1.0**

  Initial framework prototype with MNIST CPU training.

- **2025/04/30** — InfiniTrain **v0.3.0**

  Added Autograd support and GPT-2 training on CPU/CUDA.

- **2025/07/09** — InfiniTrain **v0.4.0**

  Introduced kernel registration, LLaMA training on CPU/CUDA, BF16 precision, and Data Parallelism.

- **2025/12/31** — InfiniTrain **v0.5.0**

  Added Autocast, multi-dimensional distributed parallelism
   (DDP, TP, SP, PP with GPipe / 1F1B / vPP),
   multi-node training, `no_grad` mode,
   and communication–computation overlap with bucketed gradient synchronization.

- **2026/06/08** — InfiniTrain **v0.6.0**

  Added loss alignment tooling for Function / Module level precision checks
   and end-to-end loss comparison, with a unified hook mechanism.

  Added memory optimizations for DDP training and Autograd execution.
   ZeRO Stage-1 shards optimizer states across DDP ranks, while ZeRO Stage-2
   further shards gradients. Autograd Tensor release timing was also optimized
   to reduce peak memory usage.

  Introduced LoRA fine-tuning with `merge` / `unmerge` support for efficient
   training and inference-time weight merging.

  Refactored core backend abstractions around device, communication, and
   low-precision dtype registration. The framework layer now uses
   `DeviceGuard`, `CclGroupGuard`, and backend-registered FP16 / BF16 native
   types to avoid hardware-specialized framework code.

  Introduced a generic Transformer structure abstraction backed by
   `TransformerConfig`, providing a common foundation for GPT-2 and LLaMA 3
   style model construction.

  Improved BF16 training performance through autocast and elementwise kernel
   optimizations.

  Integrated a CTest + GTest based testing infrastructure to strengthen the
   framework's automated test workflow.

- **2026/10/21** — InfiniTrain **v0.7.0**

  Added training checkpointing with a custom checkpoint format, supporting
  model weights, optimizer state, and trainer state save/load, with validated
  resume-from-checkpoint workflows. Additional formats and recovery scenarios
  are planned. ([#146](https://github.com/InfiniTensor/InfiniTrain/pull/146))

  Introduced PyTorch-style learning rate schedulers and Megatron-inspired
  training helpers for common warmup and decay schedules.
  ([#151](https://github.com/InfiniTensor/InfiniTrain/pull/151))

  Added MoE training support with `TopKRouter`, `Experts`,
  `MoETokenDispatcher`, and `MoELayer`, and extended it with Expert
  Parallelism (EP), including Dense / MoE topology views, expert sharding,
  AllGather-based token dispatch, and gradient synchronization. Validated
  end-to-end TinyMixtral training on both single-GPU and distributed
  configurations.
  ([#153](https://github.com/InfiniTensor/InfiniTrain/pull/153),
  [#246](https://github.com/InfiniTensor/InfiniTrain/pull/246),
  [#248](https://github.com/InfiniTensor/InfiniTrain/pull/248),
  [#191](https://github.com/InfiniTensor/InfiniTrain/pull/191))

  Added torchrun-style multi-process distributed launching via `infini_run`,
  while retaining the existing multi-thread launch mode.
  ([#184](https://github.com/InfiniTensor/InfiniTrain/pull/184))

  Introduced a `PrivateUse1` backend extension point for external runtime,
  CCL, and kernel registration without vendor-specific framework changes.
  ([#206](https://github.com/InfiniTensor/InfiniTrain/pull/206))

  Added activation checkpointing aligned with `torch.utils.checkpoint`,
  supporting reentrant and non-reentrant (default) modes and `none`, `uniform`,
  and `block` Transformer recomputation strategies.
  ([#154](https://github.com/InfiniTensor/InfiniTrain/pull/154))