# Rivanna/Afton block baseline jobs

Run from the pimeval repository root on Rivanna. All launchers use batch size 1 and run the nine primary `models` cases after small functional checks. Choose a CPU/PIM allocation, a combined allocation, or the existing GPU-only job below.


## CPU/PIM and combined jobs

The existing `rivanna_gpu.sbatch` remains available for GPU-only jobs. Two new launchers share `rivanna_run.sh`:

| Launcher | Default backends | Allocation |
|---|---|---|
| `rivanna_cpu_pim.sbatch` | CPU and PIM | standard partition, four CPU cores, no GPU |
| `rivanna_all.sbatch` | CPU, GPU, PIM | GPU partition, four CPU cores, one GPU |

Both default to 32 GiB host memory and a 24-hour limit. This limit is a requested budget, not a measured runtime estimate. Override `--time`, `--mem`, `--cpus-per-task` and account as needed. PIM simulation may be much slower than GPU execution.

Submit from the repository root after preparing the `pim-blocks` environment:

```sh
mkdir -p logs/pim-blocks

# First validate CPU and PIM on the cluster (no GPU requested).
sbatch --export=ALL,SMOKE_ONLY=1 PIMbench/blocks/slurm/rivanna_cpu_pim.sbatch

# Then run all nine primary cases for CPU and PIM.
sbatch --export=ALL,SMOKE_ONLY=0 PIMbench/blocks/slurm/rivanna_cpu_pim.sbatch

# Or select just one backend with the same CPU allocation.
sbatch --export=ALL,SMOKE_ONLY=0,BLOCK_BACKENDS=pim PIMbench/blocks/slurm/rivanna_cpu_pim.sbatch
sbatch --export=ALL,SMOKE_ONLY=0,BLOCK_BACKENDS=cpu PIMbench/blocks/slurm/rivanna_cpu_pim.sbatch

# Optional: run all three backends sequentially on the same host/GPU allocation.
sbatch --export=ALL,SMOKE_ONLY=0 PIMbench/blocks/slurm/rivanna_all.sbatch
```

Do not submit all examples simultaneously against one checkout/data directory. Each is an alternative experiment. The CPU/PIM launcher needs no CUDA device or `nvidia-smi`. CPU requires PyTorch; PIM-only needs NumPy and the C++ build toolchain. PIM builds use `g++`/`make` visible after module initialization. If the cluster default compiler cannot compile C++17, load a suitable compiler module in `rivanna_run.sh` before the build. Native `_Float16` is not required: stage-boundary rounding uses portable IEEE binary16 conversion, with its host cost included.

The shared launcher:

- Disables user-site Python packages (`PYTHONNOUSERSITE=1`), preventing the ITK/user-package contamination encountered earlier.
- Deactivates the inherited conda environment first (matching the working GPU launcher), then activates `${BLOCK_CONDA_ENV:-pim-blocks}` and uses its absolute `bin/python` for preflight, Slurm steps and summary checks (`-E -s` ignores inherited Python search-path overrides and user packages). Interpreter, prefix, search path and NumPy discovery diagnostics are saved before importing NumPy, so a failure remains diagnosable. Set `BLOCK_CONDA_ENV=/home/bue6zr/.conda/envs/pim-blocks` if name-based activation selects a different environment.
- Rebuilds the library and block binary on the compute node when PIM is selected. It preserves compiler output in `build.log`; no build is required for CPU-only or GPU-only runs.
- Uses bank-level HBM2 by default, configurable through `BLOCK_PIM_CONFIG`.
- Runs a complete functional smoke matrix before the primary suite and checks every requested workload/backend status and validation result. Unavailable, unsupported and OOM results fail the job.
- Uses `srun --cpu-bind=cores` for benchmark steps. `BLOCK_THREADS` defaults to one CPU/PyTorch/BLAS thread; `BLOCK_PIM_THREADS` defaults to the allocated CPU-core count. Both must fit the allocation. These settings measure different host activities and are recorded separately. PIM native logs retain actual simulator thread configuration.
- Keeps all selected backends sequential, with unique results under `results/rivanna/job-JOBID/{smoke,models}/`. Saves CPU model/topology, Slurm allocation, package versions, environment/threads, revision, source diff and optional GPU identity.

`BLOCK_BACKENDS` accepts a colon-separated selection, such as `cpu:pim` or `cpu:gpu:pim`. Do not include `gpu` in the standard-partition launcher: choose the GPU allocation wrapper instead. Optional settings for these new jobs also include `BLOCK_TILE` (default 65536), `BLOCK_PIM_CONFIG`, `BLOCK_DATA_ROOT`, `BLOCK_OUTPUT_ROOT`, `BLOCK_WARMUPS` and `BLOCK_REPETITIONS`. CPU/GPU default to ten warmups and thirty repetitions; PIM retains its single modeled device observation and separately labeled measured host time.

Use one active PIM job per checkout: rebuilds update the shared library and executable. Use separate checkouts and separate dataset-generation directories for concurrent jobs. Reuse already-generated identical datasets for comparisons; do not regenerate shared files concurrently. Results alone are not portable datasets.

Slurm reserves requested resources, not necessarily an entire node. If your account/policy permits it, add `--exclusive` for final measurements to reduce interference from other jobs on the same node. CPU/PIM jobs on the standard partition and earlier GPU jobs may have different host CPUs; retain that difference in reports. A combined job controls the host choice but can leave an allocated GPU idle during lengthy PIM simulation. No node allocation guarantees identical thermal/power behavior across separate runs.

Local validation of the new launchers uses shell syntax checks and mocked Slurm/compiler/benchmark commands only—no local benchmark execution. Run the orchestration tests with:

```sh
python -m unittest discover -s PIMbench/blocks/slurm -p 'test_*.py'
```

## One-time environment preparation

Use the cluster's miniforge module and create a separate environment there; do not copy the conda environment from hplp4090.

```sh
module purge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -f PIMbench/blocks/environment.yml
conda activate pim-blocks
export PYTHONNOUSERSITE=1

# CUDA 12.4 build, if compatible with the allocated node's driver/GPU.
python -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
python -m pip check
```

The PyTorch build above matches the software baseline selected for hplp4090. Check the allocated compute node's driver; the login node need not have CUDA available. Newer GPU architectures may require a newer PyTorch/CUDA build and compatible driver. Record any such change; do not silently mix results across software versions.

Ensure the cluster checkout contains the benchmark changes. For comparisons with the proposed simulator, transfer its exact NumPy datasets to `PIMbench/blocks/datasets/ID/`, or set `BLOCK_DATA_ROOT` to a shared path containing those directories. Missing datasets will be generated by the runner; do not run simultaneous jobs that generate the same files into one data root. The small smoke datasets are generated automatically if absent.

## Submission

Slurm opens its log files before the script starts, so create their directory before `sbatch`:

```sh
mkdir -p logs/pim-blocks

# Optional first job: functional smoke only.
sbatch --export=ALL,SMOKE_ONLY=1 PIMbench/blocks/slurm/rivanna_gpu.sbatch

# Nine-case primary suite, after the smoke succeeds.
sbatch PIMbench/blocks/slurm/rivanna_gpu.sbatch
```

The account defaults to `hplp`, matching the supplied earlier job. Override account, time, partition, or GPU type through sbatch options if your allocation requires it. The existing GPU-only launcher requests six hours; this is not a measured runtime guarantee.

The default `--gres=gpu:1` accepts any eligible GPU. For repeatable hardware, inspect available resource names with `sinfo -p gpu -o '%P %G'` and request one particular type via `sbatch --gres=gpu:TYPE:1 ...`. Keep that type fixed across final runs. Leave `CUDA_VISIBLE_DEVICES` as assigned by Slurm. Do not use a MIG slice and describe it as a full GPU.

Default settings are one host operator thread, ten warmups and thirty measured repetitions per block. GPU-only launcher environment variables: `BLOCK_DATA_ROOT`, `BLOCK_OUTPUT_ROOT`, `BLOCK_WARMUPS`, `BLOCK_REPETITIONS`, `SMOKE_ONLY`. For example:

```sh
sbatch --export=ALL,BLOCK_DATA_ROOT=/path/to/shared/datasets PIMbench/blocks/slurm/rivanna_gpu.sbatch
```

Results are under `PIMbench/blocks/results/rivanna/job-JOBID/`, with unique output directories per allocation. They include per-case validation/timing/traffic/configuration, Slurm allocation details, `nvidia-smi`, package versions, and revision. Inspect `models/summary.json` and `summary.csv`. Failed, unsupported, unavailable, or OOM cases fail the job's final summary check.

Rivanna measurements are results for the GPU actually allocated, not RTX 4090 results. The runner records GPU identity, PyTorch/CUDA/cuDNN versions and precision. Preserve those labels in the report. CPU/PIM host-assisted timing measured on hplp4090 uses a different host; only the modeled PIM components avoid that host-hardware difference. The current GPU arithmetic remains FP32 convolution with FP16 stage rounding and TF32 disabled.

No cluster job has been submitted or executed as part of preparing this script. Its shell syntax has been checked locally; Slurm/module/account access and GPU execution must be confirmed on the cluster.

References: [UVA partitions and GPU requests](https://rc.virginia.edu/services/compute-and-storage/aftonrivanna), [UVA GPU-type requests](https://learning.rc.virginia.edu/notes/slurm-from-cli/section4/), [PyTorch CUDA 12.4 builds](https://docs.pytorch.org/get-started/previous-versions/).
