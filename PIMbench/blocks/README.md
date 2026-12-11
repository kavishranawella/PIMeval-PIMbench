# Individual CNN block baselines

`blocks.py` runs synthetic, bias-free blocks: `[3x3 stride-1 pad-1 Conv → ReLU] × N → 2x2 stride-2 max pool`. Shapes are CHW, weights are independent OIHW arrays. Batch size is **1**. Existing VGG13/16/19 entry points are unchanged. No image classifier, pretrained weights, bias, or softmax is included.

## Setup and smoke tests

From the repository root:

```sh
conda env create -f PIMbench/blocks/environment.yml
conda activate pim-blocks
# Install PyTorch separately: see SERVER.md for the CUDA 12.4 server.
# For CPU/macOS-only use: python -m pip install torch==2.6.0
make -C libpimeval
make -C PIMbench/blocks
python -m unittest discover -s PIMbench/blocks -p 'test_*.py'

# Each command performs numerical validation before any performance samples.
python PIMbench/blocks/blocks.py --manifest PIMbench/blocks/smoke.json --case smoke_n2 --backend cpu --output PIMbench/blocks/results/cpu-smoke
python PIMbench/blocks/blocks.py --manifest PIMbench/blocks/smoke.json --case smoke_n2 --backend gpu --output PIMbench/blocks/results/gpu-smoke
python PIMbench/blocks/blocks.py --manifest PIMbench/blocks/smoke.json --case smoke_n2 --backend pim --output PIMbench/blocks/results/pim-smoke

# All three functional cases: 64→64→64 at 8x28, and channel-changing N=3/4.
python PIMbench/blocks/blocks.py --manifest PIMbench/blocks/smoke.json --backend cpu gpu pim --mode validate --output PIMbench/blocks/results/functional
```

`gpu` means CUDA, with no CPU or Apple MPS fallback. Missing CUDA/PyTorch is `unavailable`. API failures are `unsupported`, process crashes/validation errors are `failed`, allocation failures are `OOM`. Read the reason/log for the distinction. A missing or stale PIM binary is `unavailable`. PIM API errors are not necessarily evidence that every implementation on that architecture is impossible.

## Exact sweep commands

These commands run sequentially, checkpointing after every case/backend. They do **not** run backends concurrently. Change `--backend cpu gpu pim` to any subset or a single backend to run on separate hosts. The primary suite is the default.

```sh
# Nine primary cases, including five explicitly fake variants.
python PIMbench/blocks/blocks.py --suite models --backend cpu gpu pim --warmups 2 --repetitions 5 --threads 1 --output PIMbench/blocks/results/models --skip-completed

# Only the nine additional synthetic cases; no repeats of fake variants.
python PIMbench/blocks/blocks.py --suite synthetic-extra --backend cpu gpu pim --output PIMbench/blocks/results/synthetic-extra --skip-completed

# All eighteen distinct cases.
python PIMbench/blocks/blocks.py --suite all --backend cpu gpu pim --output PIMbench/blocks/results/all --skip-completed

# List or select cases without changing their stable IDs.
python PIMbench/blocks/blocks.py --suite models --list
python PIMbench/blocks/blocks.py --suite models --case model_b2_n2 --backend cpu

# Optional successful functional-summary gate (use the same config/arrays).
python PIMbench/blocks/blocks.py --suite models --backend cpu --mode validate --output PIMbench/blocks/results/models-functional
python PIMbench/blocks/blocks.py --suite models --backend cpu --require-validation PIMbench/blocks/results/models-functional/summary.json --output PIMbench/blocks/results/models
```

`models` has nine cases. `synthetic` includes the five fake cases and nine additional cases (14 total); `synthetic-extra` has only the additional nine; `all` is the deduplicated union (18). The catalog is shared by all backends in `catalog()`; `--list` exports it as JSON usable as a manifest. There are no 28x28 or 14x14 canonical placements. Canonical model associations are stored only on the four `model_*` cases. Fake block 1 replaces canonical Cin=3 with 64. Fake block 2 adds a third/fourth convolution to the canonical two-layer block.

A custom `--manifest file.json` is a JSON list, as demonstrated by `smoke.json`. Each entry needs `id`, `height`, `width`, `channel_sequence`; arbitrary additional labels are preserved. Even rectangular dimensions are supported. Repeat `--case ID` to select several IDs within the chosen suite/manifest.

## Datasets and validation

`--data-root DIR` expects `DIR/ID/{input.npy,weight_0.npy,...,conv_0_output.npy,...,output.npy,block.txt,metadata.json}`. To share simulator arrays, copy/link each dataset directory under its exact ID. An existing input is never regenerated; missing companion files or shape/type mismatch fails the case. `block.txt` must match the manifest. Metadata is preserved, and the summary hashes the actual arrays, weights and references. Generated datasets record NumPy version, seed 1113, `default_rng`, input standard deviation .125, He-scaled weights, FP16 tensors, FP32 NumPy reference accumulation, and ReLU/FP16 rounding after every convolution. Different BLAS reduction orders can give small rounding differences. Sharing arrays is preferable to relying on seeds.

Each stage and final pooling is checked against the independent NumPy reference (or supplied simulator reference). Summary entries contain max absolute error, RMSE, `atol=.003`, `rtol=.02` and pass/fail for each output. Pooling is also checked exactly against the backend's actual final convolution output. All validation/readbacks occur outside performance samples. To tighten tolerances use `--atol` and `--rtol`. Performance does not proceed after numerical failure. `--require-validation` additionally demands a successful `--mode validate` record with the same code/library/config/runtime signature and actual dataset hash.

Data loading, random/reference generation and validation are excluded. Dataset preparation can itself be substantial for the large cases. No full suite was run during implementation.

## Precision and operator reuse

Existing Python VGG scripts use pretrained torchvision models and full-network boundaries. The new CPU/GPU block uses the same PyTorch convolution/ReLU/max-pool infrastructure without full-model duplication or downloads.

Existing `utilML.h` operators use INT32. In particular, `conv2` accepts a 3D output-filter/kernel tensor and uses that kernel across input channels rather than independent OIHW weights. Reusing it verbatim would silently change these experiments. The new C++ runner follows the existing explicit sliding-window lowering and PIM elementwise multiply/add approach, correcting channel reduction and independent weights. Host ReLU and pooling are explicit and labeled. Existing utilities and entry points are untouched.

**These are different-arithmetic baselines, not FP16-PIM precision-matched measurements.** CPU/GPU convolution explicitly expands FP16 weights/activations to FP32, convolves/accumulates in FP32, then rounds to FP16 after ReLU. TF32 is disabled; cuDNN search is disabled and deterministic mode enabled. No FP16 tensor-core convolution is requested. Kernel dispatch is library dependent; the exact selected cuDNN kernel is not exposed by this runner and is not claimed. PyTorch build configuration, versions, hardware and thread settings are recorded. The runner does not set CPU affinity; inherited allowed CPU IDs are recorded on Linux. The new Slurm launchers bind benchmark steps to allocated cores.

PIM uses **PIM_FP32** multiply then add, followed by host ReLU and FP16 rounding. `pimUtils.cpp` documents that PIM_FP16 functional storage/arithmetic uses FP32, so simply choosing that enum would not validate native FP16 arithmetic. Host stage rounding uses portable IEEE binary16 round-to-nearest/ties-to-even conversion in `fp16_round.h`; native compiler `_Float16` support is not required. Its measured cost remains in the host component. No FP16 performance model is invented here. PIM FP32 arithmetic is timed with the configured model and labeled separately. This provides credible block results, but cannot establish an FP16 architectural speedup by itself.

## Timing ledger

All reported times are milliseconds; no cycle conversion or speedup is performed.

* CPU: monotonic `perf_counter` wall clock. Input staging is an actual CPU tensor clone. Block includes all convolution, ReLU, FP16/FP32 casts, intermediate allocation and terminal pooling. Output staging is a CPU clone. H2D/D2H is null/inapplicable. Resident compute is the `block_execution` statistic.
* GPU: synchronized wall times measure those same three sequential phases; CUDA event times are additional device-phase diagnostics. Intermediates stay on the GPU in performance samples. Input memory is pageable; no pinned-memory transfer claim is made. `total` includes synchronization, event setup and small orchestration gaps, so it can exceed the sum of component samples. Event times must not be added to wall times. Validation host readbacks are outside the samples. Peak allocated/reserved CUDA allocator bytes include tensors and weights, not an isolated library scratch-space measurement.
* CPU/GPU weights are prepared once outside samples; `weight_preparation_ms` includes FP16 copying/upload and FP32 expansion with synchronization. `weight_in_total=false`; `total_with_weight_preparation` adds this separately measured one-time cost to every sample as a cold-weight comparison construction. This is not measured re-upload on each repetition. Algorithm initialization and warmups are excluded; `--warmups`/`--repetitions` control CPU/GPU only. Median, minimum, sample standard deviation, and all samples are retained. A one-sample standard deviation is 0 by convention, not measured variability.
* PIM is **host-assisted**: FP32 lowered tile upload → per-output-channel PIM mul/add → convolution output readback → host ReLU/rounding. Repeat for each layer, then pool on host. Consequently initial activation upload and final pooled download are null: the activation starts and the pooled result finishes on host. All required convolution-result readbacks and subsequent lowered uploads are in `modeled_pim_transfers_ms`. There is no resident block metric.
* PIM `modeled_pim_operations_ms` and `modeled_pim_transfers_ms` come from fresh-process `pimShowStats()`. `simulator_execution_wall_ms` measures actual simulation execution wall time, excluding validation-output file writes. It is not architectural latency.
* PIM `hybrid_total_ms` = native `pimStartTimer/pimEndTimer` CPU time (including terminal host pooling) + modeled operations + modeled transfers. PIMeval's kernel CPU timer subtracts instrumented PIM API wall time from kernel wall time, retaining host allocation/control/lowering/ReLU costs. This is a mixed host wall / modeled device estimate, with PIMeval timer instrumentation as a limitation. `host_time_excluding_pim_api_ms` is the host term. File I/O, initialization and weight file loading are excluded. `host_im2col_padding_ms` and `host_relu_rounding_pool_ms` are nested diagnostics and are **not** added again. `hybrid_component_subtotal_ms` exposes just these diagnostics plus modeled device time; it omits other host work.
* Weights are not free in PIM execution: each OIHW scalar is supplied to `pimMulScalar` for every spatial tile. These are command operands; scalar handling uses the native PIM operation model. PIMeval does not expose a distinct scalar register-upload bus statistic, so weight transfer bytes/time are unavailable, not zero. This is not an Aquabolt weight-stream/register model. Host file loading and FP16→FP32 file preparation happen outside the PIM execution measurement.

Allocation of intermediate CPU/GPU tensors and PIM vectors is inside execution. PIM data/reference files are loaded before timing, and functional validation precedes a separate fresh-process performance run with validation file writes disabled. Exactly one native kernel timer surrounds the entire block; this revision also retains kernel accumulators across multiple timer intervals, so per-layer native timers must not be summed. No deterministic modeled device variability is fabricated; hybrid host timing and simulator wall time are single observations, not repeated statistical estimates. `pimResetStats()` is intentionally avoided: in this revision it clears byte counters but not all accumulated copy-time fields.

## Traffic, capacity and hardware differences

PIM summaries retain actual H2D/D2H logical bytes and copy-call counts, intermediate activation bytes, im2col bytes transferred, scalar-weight command counts, maximum materialized lowered tile size, and an analytical live host tensor estimate. The lowered matrix is K×tile and uploaded once per tile, reused across all Cout. Padding zeros are materialized in it. `--tile` defaults to 65536 spatial positions; allocation failures halve the tile until it fits, or return OOM. This is capacity-aware chunking, not algorithm autotuning; tile choice strongly affects modeled parallelism and weight-command count. Simulator memory overhead is not included in the host tensor estimate.

All PIM movement belongs to the host-assisted block execution phase; there is no additional initial upload or pooled download to add. GPU logical traffic is one input upload, one pooled output download, and a separate once-only weight upload; no intermediate activation transfers. CPU staging reports memory-copy bytes. Logical bytes are not hardware DRAM traffic. Rearrangement traffic, physical DRAM transactions, proposed-simulator `host_request_*`/`host_data_*` burst counts, and unobserved CPU/GPU memory traffic remain null/unavailable. A copy API call is not a 32-byte burst. No burst conversion is inferred.

`--pim-config` selects a PIMeval device config. The default is the checkout's `configs/taco/PIMeval_HBMBank_Rank1.cfg`: bank-level model, one rank, 128 banks/rank, 16 subarrays/bank, 2048 rows/subarray, 8192 columns/subarray (4 GiB analytical bit capacity). PIMeval aggregates subarrays into 128 bank cores. This does **not** match the proposed simulator's configured/active channel groups or Aquabolt arithmetic. The raw config, referenced memory timing INI, actual properties and native timing statistics are retained. The referenced HBM2 INI specifies tCK=1 ns; this is read from that configuration, not assumed from the proposed simulator. Its channel count is not equated to proposed-PIM channel groups. No replica normalization is applied to CPU/GPU/PIMeval single-sample latency. Measured batch throughput is not implemented by this batch-1 runner.

## Results and resuming

Every case/backend produces stdout/stderr logs and a JSON record with workload/configuration, revision/source/binary/library hashes, precision, validation, status and measurements. `summary.json` and `summary.csv` are atomically replaced after every case. CSV preserves nested timing/traffic/validation as JSON cells; JSON is the full metadata source. A new execution replaces that ID/backend/mode's summary entry; use separate output directories to retain experiments. Never share one output directory between concurrent processes.

`--skip-completed` skips passed entries only when dataset, implementation, configuration, runtime, timing controls and backend match. It preserves their logs; failed/unavailable/unsupported/OOM entries may be retried. GPU availability is checked before expensive data generation. Failure of one case/backend does not stop others. The process returns nonzero for failed/OOM records; inspect summaries for unsupported/unavailable statuses too.

Server setup, preflight and launch commands: [SERVER.md](SERVER.md).

CPU/PIM-only and combined Rivanna jobs: [Slurm launcher instructions](slurm/README.md).
