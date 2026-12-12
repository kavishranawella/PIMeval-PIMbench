# VGG Block Baselines on CPU, GPU, and DRAM-Based PIM

This fork and its **`vgg_block` branch** provide reproducible baselines for individual VGG-style convolutional blocks. The project studies block latency, explicit im2col overhead, host/device data movement, and workspace requirements for architecture and dataflow co-optimization on DRAM-based processing-in-memory (PIM).

The implementation is in [`PIMbench/blocks/`](PIMbench/blocks/). It evaluates synthetic blocks with independent weights; these are **not pretrained-model accuracy experiments or full-network inference**. The proposed direct-convolution design is implemented separately in PIMSimulator-NoM and is not part of this repository's block runner.

## Upstream credit and original documentation

This work builds on **[PIMeval and PIMbench by UVA LavaLab](https://github.com/UVA-LavaLab/PIMeval-PIMbench)**. The original authors developed the simulator, architecture models, programming APIs, statistics infrastructure, and benchmark suite on which these experiments depend. This fork adds configurable block workloads, baseline runners, validation, traffic accounting, and sequential sweep/cluster scripts; it does not claim authorship of the underlying PIMeval/PIMbench framework.

The original repository README is preserved as **[`README_original.md`](README_original.md)**. Read it for the full PIMeval/PIMbench description, original applications, contributors, general build instructions, citation, and contact information. See also the [upstream wiki](https://github.com/UVA-LavaLab/PIMeval-PIMbench/wiki) and [MIT license](LICENSE).

Please credit the original work when using the simulator or benchmark suite:

> Farzana Ahmed Siddique et al., **Architectural Modeling and Benchmarking for Digital DRAM PIM**, IEEE International Symposium on Workload Characterization (IISWC), 2024, pp. 247–261. [Paper](https://ieeexplore.ieee.org/abstract/document/10763591)

The upstream BibTeX entry and contributor acknowledgments are retained in the [original README](README_original.md#citation).

## Block definition

Every workload executes:

```text
[3×3 convolution → ReLU] repeated N times → 2×2 max pooling
```

- Convolution: stride 1, zero padding 1, no bias, independent weights for every layer; H/W remain unchanged.
- Pooling: kernel 2×2, stride 2, no padding.
- Logical activation layout: CHW; weights: OIHW. PyTorch uses batch-1 NCHW tensors.
- A `channel_sequence` includes the input depth followed by each convolution's output depth. `[64,128,128]` means two convolutions, 64→128 and 128→128.
- Final output shape: `final_channels × H/2 × W/2`.
- The current runner measures **batch size 1**. Measured batch throughput is not implemented.

## The three baselines

| Backend | Convolution | ReLU and pooling | Activation movement |
|---|---|---|---|
| CPU | PyTorch FP32 `conv2d` | PyTorch on CPU | CPU memory staging; no H2D/D2H transfers |
| GPU | PyTorch FP32 `conv2d` on CUDA | PyTorch on GPU | One input upload and one final output download; intermediates remain on GPU |
| PIM | Explicit host im2col followed by PIMeval FP32 vector multiply/add | Host CPU | Lowered input uploads and convolution-output readbacks at every layer |

Existing VGG13/16/19 and other upstream benchmark entry points are preserved. The block runners share the catalog, configuration, dataset handling, and validation instead of duplicating full VGG programs.

### CPU and GPU

The CPU/GPU runner uses bias-free PyTorch convolution, ReLU, and terminal max pooling. CUDA execution never silently falls back to CPU. Weight preparation/upload is performed once and recorded separately from resident-weight execution samples. CPU thread count is configurable; the primary CPU results used one PyTorch intra-op thread, not a whole-node multicore throughput measurement.

The GPU baseline uses the library's normal convolution dispatcher, not forced explicit im2col. The exact selected convolution kernel is not traced. TF32 is disabled, cuDNN algorithm search is disabled, and deterministic mode is enabled.

### Explicit-im2col PIM

The PIM baseline executes the following sequence for **each** convolution:

1. Materialize a zero-padded im2col tile on the host, with `K = 9 × Cin` rows.
2. Upload the lowered rows into PIMeval objects once per spatial tile and reuse them across output channels.
3. Execute PIM FP32 scalar multiplication and addition, accumulating all input channels with independent OIHW weights.
4. Read convolution results back, assemble host CHW activations, apply ReLU, and round to FP16.
5. Lower and upload the next layer's activations. After the final convolution, perform max pooling on the host.

This is a **host-assisted baseline**, not a fully resident PIM block. Required intermediate transfers are counted. Spatial tiling is configurable with `--tile`; failed allocations halve the tile until it fits or report OOM. The lowered matrix is not duplicated for each output channel.

The original INT32 `utilML.h` convolution helper cannot represent arbitrary independent OIHW weights unchanged: it accepts one 2D filter per output channel and reuses it across input channels. The new runner follows the upstream lowering/vector-operation approach while supporting correct channel transitions and channel reduction. It does not directly call the old VGG convolution helper or its INT32 ReLU/pooling utilities.

Weights are supplied as scalar operands to `pimMulScalar` for every spatial tile. Those commands are included in the operation model. A separate weight-register streaming/bus model is not exposed; this must not be treated as an exact match to another design's weight-streaming mechanism.

### Precision policy

All three baselines consume FP16 input/weight arrays, use **FP32 convolution arithmetic**, and round the Conv→ReLU output to FP16 after every stage. PIM uses separate multiply/add commands; PyTorch kernels may have different reduction orders. The results are explicitly labeled `precision_matched=false` relative to the proposed FP16 PIM arithmetic.

PIMeval exposes reduced-precision datatype enums, but this checkout uses FP32 functional storage/arithmetic for those floating types. Selecting `PIM_FP16` alone would not establish faithful FP16 arithmetic. This runner uses `PIM_FP32` and does not invent an unsupported FP16 PIM timing model. Portable host stage rounding in [`fp16_round.h`](PIMbench/blocks/fp16_round.h) removes the compiler's native `_Float16` requirement; its cost remains in the host timing component.

## Workload suites

The default **`--suite models`** contains exactly nine primary cases:

| Stable workload ID | H=W | Channel sequence | Category |
|---|---:|---|---|
| `fake_block1_h224_d64_n2` | 224 | `[64,64,64]` | Fake block 1 |
| `fake_block1_h224_d64_n3` | 224 | `[64,64,64,64]` | Fake block 1 |
| `fake_block1_h224_d64_n4` | 224 | `[64,64,64,64,64]` | Fake block 1 |
| `fake_block2_h112_n3` | 112 | `[64,128,128,128]` | Fake block 2 |
| `fake_block2_h112_n4` | 112 | `[64,128,128,128,128]` | Fake block 2 |
| `model_b2_n2` | 112 | `[64,128,128]` | VGG13/16/19 block-2 shape |
| `model_b3_n2` | 56 | `[128,256,256]` | VGG13 block-3 shape |
| `model_b3_n3` | 56 | `[128,256,256,256]` | VGG16 block-3 shape |
| `model_b3_n4` | 56 | `[128,256,256,256,256]` | VGG19 block-3 shape |

**Fake cases are intentional adaptations.** Canonical VGG block 1 starts with three input channels; fake block 1 substitutes 64. Canonical block 2 has two convolutions; fake block 2 extends it to three/four. Canonical-shaped cases also use synthetic weights, not pretrained model parameters.

Additional suites are implemented:

| Suite | Cases |
|---|---|
| `models` | The nine primary cases above |
| `synthetic-extra` | Nine additional cases: N=2/3/4 at H=448, depth 64; H=112, depth 128; H=56, depth 256 |
| `synthetic` | Five fake primary variants plus the nine additional cases: 14 total |
| `all` | Deduplicated union: 18 total |

Additional IDs follow `synthetic_h448_d64_n2`, `synthetic_h112_d128_n3`, etc.; each has constant channel depth across N convolutions. The matched catalog excludes canonical 28×28 and 14×14 placements. Custom JSON manifests and repeated `--case ID` selection are supported.

## Setup and small functional checks

Run commands from the repository root. Requirements are conda, NumPy, a C++17 compiler and GNU make for PIM, and PyTorch for CPU/GPU. GPU execution additionally requires a compatible NVIDIA driver and CUDA-enabled PyTorch build. PIM simulation itself runs on the CPU.

```sh
git clone --branch vgg_block https://github.com/kavishranawella/PIMeval-PIMbench.git
cd PIMeval-PIMbench

conda env create -f PIMbench/blocks/environment.yml
conda activate pim-blocks
export PYTHONNOUSERSITE=1

# PyTorch for CPU execution; for CUDA installations, follow SERVER.md or the Slurm guide.
python -m pip install torch==2.6.0

# Required only when running the PIM backend.
make -B -C libpimeval perf
make -B -C PIMbench/blocks perf
```

The environment file deliberately leaves PyTorch installation to an explicit platform/driver-compatible step. The project measurements used `torch==2.6.0+cu124`; installation and cluster-environment troubleshooting are documented in the [server guide](PIMbench/blocks/SERVER.md) and [Rivanna guide](PIMbench/blocks/slurm/README.md). The block Makefile links thread support and the separate filesystem library when provided by older GCC toolchains.

Validate the three small smoke workloads on any available backend:

```sh
# CPU and PIM; does not require or request a GPU.
python PIMbench/blocks/blocks.py \
  --manifest PIMbench/blocks/smoke.json --backend cpu pim \
  --mode validate --output PIMbench/blocks/results/functional

# CUDA GPU only.
python PIMbench/blocks/blocks.py \
  --manifest PIMbench/blocks/smoke.json --backend gpu \
  --mode validate --output PIMbench/blocks/results/functional-gpu
```

The smoke manifest covers 64→64→64 at 8×28 and small three/four-layer channel-changing cases. All performance cases also validate before timing.

## Running the primary sweep

Backends run sequentially and can be selected independently. These examples use ten warmups and thirty CPU/GPU repetitions, matching the primary experiments:

```sh
# Inspect the catalog without running a benchmark.
python PIMbench/blocks/blocks.py --suite models --list

# CPU and bank-level HBM2 PIM only.
python PIMbench/blocks/blocks.py \
  --suite models --backend cpu pim --threads 1 \
  --warmups 10 --repetitions 30 \
  --output PIMbench/blocks/results/models-cpu-pim --skip-completed

# GPU only, with intermediates and weights resident during block execution.
python PIMbench/blocks/blocks.py \
  --suite models --backend gpu --threads 1 \
  --warmups 10 --repetitions 30 \
  --output PIMbench/blocks/results/models-gpu --skip-completed
```

Use `--backend cpu gpu pim` for all three. Use `--suite synthetic-extra` for only the additional nine cases, or `--suite all` for all eighteen. Select one case with, for example, `--case model_b2_n2`. `--require-validation PATH/summary.json` can require a matching successful functional summary. PIM modeled device timing is a single observation; the CPU/GPU repetition controls do not create repeated PIM-device statistics.

### Rivanna/Afton Slurm jobs

The repository includes separate resource requests for CPU/PIM and GPU jobs. Create log directories **before** submission:

```sh
mkdir -p logs/pim-blocks

# CPU/PIM smoke: standard partition, no GPU requested.
sbatch --export=ALL,SMOKE_ONLY=1,BLOCK_CONDA_ENV="$CONDA_PREFIX" \
  PIMbench/blocks/slurm/rivanna_cpu_pim.sbatch

# CPU/PIM primary suite after the smoke succeeds.
sbatch --export=ALL,SMOKE_ONLY=0,BLOCK_CONDA_ENV="$CONDA_PREFIX" \
  PIMbench/blocks/slurm/rivanna_cpu_pim.sbatch

# GPU-only primary suite.
sbatch --export=ALL,SMOKE_ONLY=0,PYTHONNOUSERSITE=1 \
  PIMbench/blocks/slurm/rivanna_gpu.sbatch
```

Activate the intended environment before using `$CONDA_PREFIX`. The CPU/PIM launcher uses that absolute environment path, builds PIMeval on the compute node, binds benchmark steps to allocated CPU cores, and checks every selected case/backend result. It defaults to four CPU cores and 32 GiB host memory; the CPU intra-op setting defaults to one thread, while the PIM simulator has a separate max-thread setting. A combined [`rivanna_all.sbatch`](PIMbench/blocks/slurm/rivanna_all.sbatch) job requests a GPU and runs all three backends sequentially on the same host. The supplied account is `hplp`; adjust resources/account for your allocation.

For backend overrides, consistent GPU-type selection, environment isolation, compiler setup, and output locations, see the [complete Slurm instructions](PIMbench/blocks/slurm/README.md). A normal allocation does not imply an exclusive node. Do not rebuild PIM in a checkout used by another active PIM job or generate shared datasets concurrently.

## Data and numerical validation

Datasets are stored under `--data-root/ID/` with:

```text
input.npy
weight_0.npy, weight_1.npy, ...
conv_0_output.npy, conv_1_output.npy, ...
output.npy
block.txt
metadata.json
```

Existing datasets are consumed directly; missing datasets are generated with NumPy `default_rng`, seed 1113, FP16 inputs sampled as standard normal × 0.125, and FP16 OIHW weights scaled by `sqrt(2/(9*Cin))`. The independent NumPy reference accumulates in FP32, applies ReLU, rounds after each convolution to FP16, and performs terminal pooling. Array shapes/types and finite values are checked; actual arrays/references are hashed and the NumPy version is recorded.

Validation compares every intermediate and final output using maximum absolute error, RMSE, `atol=0.003` and `rtol=0.02`. Pooling is additionally checked exactly against the actual final convolution output. Reference generation, file I/O, and validation readbacks are excluded from performance samples. For comparisons across simulators, share actual arrays and verify hashes rather than relying only on matching seeds.

## Timing boundaries and interpretation

Times are reported in **milliseconds**, with distinct measured and modeled quantities:

| Metric | Includes | Excludes/qualification |
|---|---|---|
| CPU/GPU `block_execution` | All convolutions, ReLU, precision casts, intermediate tensor allocations and terminal pooling | Initial/final staging; weights already prepared |
| CPU/GPU `total` | Input staging + block + output staging + synchronization/orchestration | Separate weight preparation/upload and initial setup |
| PIM modeled operations + transfers | Native PIMeval estimated command and copy latencies | Actual host preprocessing and simulator wall time |
| PIM `hybrid_total_ms` | Modeled operations + modeled transfers + measured host time outside instrumented PIM APIs | Mixed measured/modeled estimate, not real-device latency |
| PIM `simulator_execution_wall_ms` | Actual time to run the simulation | Not architectural execution latency |

CPU uses a monotonic wall clock and actual CPU memory copies for staging. GPU phases use synchronized wall time and separate CUDA-event diagnostics. CUDA-event values are not added to wall time. GPU output staging also includes a host clone. Median, minimum, sample standard deviation, and individual CPU/GPU samples are retained.

PIM host time is obtained from one whole-block native kernel timer that subtracts instrumented PIM API wall time. Host im2col/padding and host ReLU/rounding/pooling are nested diagnostic components; **do not add them again** to the hybrid total. Host allocations/control outside instrumented APIs are retained; instrumented allocation/free API wall time is subtracted, without a separately established architectural allocator cost. PIM input/output staging fields are null because input starts on the host, lowered uploads occur during execution, and terminal pooling finishes on the host. Required intermediate movement is included.

CPU/GPU `weight_preparation_ms` is recorded separately. `total_with_weight_preparation` is constructed by adding that one observed preparation time to each total sample; it is not a repeatedly measured cold-start experiment. GPU resident weights and the proposed design's streamed weights are different boundaries. Warmups currently exercise block execution and GPU input upload, not the complete timed staging path; startup artifacts can remain, particularly in the first case. Preserve raw samples and label setup effects rather than silently discarding them.

## Read/write counts and workspace

Each PIM result exposes available native traffic:

| Field | Meaning |
|---|---|
| `h2d_copy_calls` | Host→PIM write/upload API calls |
| `d2h_copy_calls` | PIM→host read/download API calls |
| `h2d_bytes`, `d2h_bytes` | Logical bytes transferred across all layers |
| `intermediate_activation_transfer_bytes` | A subset of transfers needed for host-assisted inter-layer processing |
| `im2col_transferred_bytes` | Lowered uploads; the same traffic as H2D in this implementation |
| `scalar_weight_command_count` | Scalar-weight multiplication commands, not copy calls or bulk weight bytes |

**Copy API counts are not memory transaction counts or 32-byte bursts.** Equivalent `host_request_*`/`host_data_*` request counts, physical DRAM transactions, and separately modeled weight-upload bytes are unavailable. Missing metrics remain null; no access counts are invented from tensor sizes. Do not add intermediate/im2col subsets to the totals again.

GPU reports logical input/output and separate weight-upload bytes; it has no timed intermediate activation transfers. CPU reports logical staging bytes. These are not measurements of physical CPU/GPU DRAM traffic.

Workspace fields include CUDA allocator peak allocated/reserved bytes, maximum materialized host im2col tile size, and labeled analytical live-tensor estimates. CUDA peaks include resident weights/tensors rather than isolated library scratch space; host estimates exclude simulator storage and allocator overhead.

## Configuration, experimental scope, and outputs

The default PIM config is [`configs/taco/PIMeval_HBMBank_Rank1.cfg`](configs/taco/PIMeval_HBMBank_Rank1.cfg): generic bank-level PIM, one rank, 128 banks/rank, 16 subarrays/bank, 2048 rows/subarray, 8192 columns/subarray, and 4 GiB analytical capacity. It references HBM2 timing with `tCK=1 ns`. Raw configuration and timing files are retained in measured PIM records. This configuration is not an exact hardware/resource match to an Aquabolt-style FP16 design, and its banks/channels must not be equated directly with another simulator's configured channel groups.

The primary project runs used an **RTX A6000** for GPU measurements and an **Intel Xeon Gold 6248** node for CPU/PIM measurements on Rivanna. GPU results are not RTX 4090 results. CPU/PIM used a four-core allocation and one PyTorch intra-op thread; the reported inter-op setting remained at its default. The allowed CPU mask spanned NUMA domains and did not establish exclusive-node or single-core placement. GPU and CPU/PIM were separate jobs, so their host hardware must not be assumed identical. Actual per-run configuration and hardware logs take precedence over this overview.

After every case/backend, the runner updates `summary.json` and `summary.csv` and writes stdout/stderr logs. JSON retains full workload, revision/source/binary/library fingerprints, runtime/precision metadata, validation, timing, traffic, workspace, and status. Statuses distinguish `passed`, `failed`, `unsupported`, `unavailable`, and `OOM`. `--skip-completed` reuses only matching passed records; configuration/dataset changes trigger new work. Keep separate output directories for experiments you want to retain.

Slurm jobs store results under `PIMbench/blocks/results/rivanna/job-JOBID/`, including `smoke/` and `models/` summaries and available environment, CPU topology, GPU, allocation, package, and build logs. A successful functional smoke is required before the primary suite. Numerical success and modeled performance do not by themselves establish a fair architectural speedup: identify precision, units, batch interpretation, resources, host costs, and weight/data boundaries first. Synthetic-extra and measured batch-throughput experiments are separate from the completed primary batch-1 scope.

## Tests and further documentation

```sh
# Catalog/operator contracts and independent NumPy checks of portable FP16 rounding.
python -m unittest discover -s PIMbench/blocks -p 'test_*.py'

# Slurm orchestration and linker checks using mocked commands/dry runs.
python -m unittest discover -s PIMbench/blocks/slurm -p 'test_*.py'
```

- [Detailed block-runner documentation](PIMbench/blocks/README.md)
- [Server preparation and compiler compatibility](PIMbench/blocks/SERVER.md)
- [Rivanna/Afton launchers and configuration](PIMbench/blocks/slurm/README.md)
- [Preserved upstream README: PIMeval/PIMbench documentation, contributors, citation](README_original.md)
