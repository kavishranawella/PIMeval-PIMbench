# Preparing the GPU server

Copy the checkout including the uncommitted `PIMbench/blocks/` source directory. A fresh clone alone will not contain these changes. Local `.out` files, conda environments and generated results are not portable build inputs; rebuild on the server. Transfer the actual dataset directories too if comparing against the proposed simulator's arrays.

Requirements: conda, a C++17 compiler supporting `_Float16` (for example a recent GCC), GNU make, NumPy, and CUDA-enabled PyTorch compatible with the server's NVIDIA driver. A separate CUDA toolkit is not needed by this runner when using a compatible prebuilt PyTorch package. The PIM simulator itself runs on the CPU.

From the repository root, on the server:

```sh
conda env create -f PIMbench/blocks/environment.yml
conda activate pim-blocks
nvidia-smi
python -c "import numpy, torch; print('NumPy:', numpy.__version__, 'PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda); assert torch.cuda.is_available(), 'Install a CUDA-enabled PyTorch build compatible with this server'; print(torch.cuda.get_device_name(0))"

# Force server-native builds, even if copied files have newer timestamps.
make -B -C libpimeval perf
make -B -C PIMbench/blocks perf

# First confirm numerical correctness and basic timing on the actual server.
python PIMbench/blocks/blocks.py --manifest PIMbench/blocks/smoke.json --backend cpu gpu pim --output PIMbench/blocks/results/server-smoke

# Primary nine cases only. Run after inspecting the smoke summary.
python PIMbench/blocks/blocks.py --suite models --backend cpu gpu pim --warmups 2 --repetitions 5 --threads 1 --pim-config configs/taco/PIMeval_HBMBank_Rank1.cfg --output PIMbench/blocks/results/models-hbm2 --skip-completed
```

If the PyTorch installation is CPU-only or incompatible, install the appropriate CUDA-enabled build into this same conda environment before proceeding. The preflight deliberately checks this; the runner will otherwise record GPU as unavailable.

Select a physical GPU with `CUDA_VISIBLE_DEVICES` if required by the server scheduler. Run inside the allocated job or a persistent session, and do not run multiple sweep processes into the same output directory. Backend selection is independent: substitute `--backend cpu`, `--backend gpu`, or `--backend pim` to run separate jobs. Use separate output directories for those jobs.

## PIM default and execution flow

The default is now `configs/taco/PIMeval_HBMBank_Rank1.cfg`: `PIM_DEVICE_BANK_LEVEL`, one rank, 128 banks/rank, 16 subarrays/bank, 2048 rows/subarray, 8192 columns/subarray; analytical capacity 4 GiB. It references `HBM2_8Gb_x128.ini`, whose tCK is 1 ns. Native config/properties and memory timings are saved in every measured PIM record. This is PIMeval's generic bank-level model with HBM2 memory timing, not an Aquabolt-specific FP16 model.

Every convolution follows:

1. Host activation in CHW → explicit zero-padded im2col tile.
2. Copy the lowered tile to PIM once, reusing it across output filters.
3. PIM FP32 multiply/add, accumulating all input channels with independent OIHW weights.
4. Read convolution results back and assemble CHW activation on the host.
5. Host ReLU and FP16 stage rounding; repeat lowering/upload for the next convolution.
6. Host terminal max pooling.

This follows the existing host-assisted im2col/readback pattern, but the runner does **not** directly call the old VGG `conv2`: that INT32 helper's weight representation cannot express these independent OIHW tensors. PIM ReLU/pooling utilities are also not used in this runner; those stages are timed on the host. Weights are scalar operands to native PIM commands, with no separately modeled bulk weight-upload bus. These choices are recorded in results and must remain visible in comparisons.

The framework is prepared for the server; CUDA execution and the newly selected HBM2 configuration still require the server smoke test. Earlier local validation used the DDR4 bank-level config. Do not reuse those latency numbers as HBM2 results. Rebuilds/configuration changes invalidate previous functional/resume signatures.
