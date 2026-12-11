#!/bin/bash
# Shared body for CPU/PIM and combined Slurm jobs. Submit a .sbatch wrapper.
set -eo pipefail
requested_env="${BLOCK_CONDA_ENV:-pim-blocks}"
module purge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
# Match the working GPU launcher: clear inherited activation before selecting
# the benchmark environment. Batch jobs may inherit conda state from submission.
conda deactivate
export PYTHONNOUSERSITE=1
conda activate "$requested_env"
set -u
# Use this environment's interpreter even if PATH or a shell function shadows
# `python`. -E ignores inherited PYTHONHOME/PYTHONPATH; -s excludes ~/.local.
case "$requested_env" in
    /*) python_bin="$requested_env/bin/python" ;;
    *) python_bin="$CONDA_PREFIX/bin/python" ;;
esac
[[ -x "$python_bin" ]] || { echo "Environment Python is missing: $python_bin" >&2; exit 2; }
python_cmd=("$python_bin" -E -s)

cd "${SLURM_SUBMIT_DIR:?Submit from the pimeval repository root}"
test -f PIMbench/blocks/blocks.py
read -r -a backends <<< "${BLOCK_BACKENDS//:/ }"
[[ ${#backends[@]} -gt 0 ]] || { echo 'Select at least one backend' >&2; exit 2; }
has_gpu=0
has_pim=0
has_cpu=0
seen=' '
for backend in "${backends[@]}"; do
    [[ "$seen" != *" $backend "* ]] || { echo "Duplicate backend: $backend" >&2; exit 2; }
    seen+="$backend "
    case "$backend" in
        cpu) has_cpu=1 ;;
        gpu) has_gpu=1 ;;
        pim) has_pim=1 ;;
        *) echo "Unknown backend: $backend" >&2; exit 2 ;;
    esac
done
cores="${SLURM_CPUS_PER_TASK:-1}"
threads="${BLOCK_THREADS:-1}"
pim_threads="${BLOCK_PIM_THREADS:-$cores}"
for value in "$cores" "$threads" "$pim_threads"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo 'Thread counts must be positive integers' >&2; exit 2; }
done
(( threads <= cores && pim_threads <= cores )) || { echo 'Thread count exceeds allocated CPU cores' >&2; exit 2; }
export OMP_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads"
export MKL_NUM_THREADS="$threads"
export PIMEVAL_MAX_NUM_THREADS="$pim_threads"
export PYTHONUNBUFFERED=1

result_dir="${BLOCK_OUTPUT_ROOT:-PIMbench/blocks/results/rivanna}/job-${SLURM_JOB_ID}"
data_root="${BLOCK_DATA_ROOT:-PIMbench/blocks/datasets}"
pim_config="${BLOCK_PIM_CONFIG:-configs/taco/PIMeval_HBMBank_Rank1.cfg}"
mkdir -p "$result_dir"
echo "Node: $HOSTNAME; job: $SLURM_JOB_ID; backends: ${backends[*]}; results: $result_dir"
# Avoid accidentally merging independent allocations or reusing stale records.
[[ ! -e "$result_dir/smoke/summary.json" && ! -e "$result_dir/models/summary.json" ]] || {
    echo 'Output already contains summaries; choose a new BLOCK_OUTPUT_ROOT' >&2; exit 2;
}
scontrol show job "$SLURM_JOB_ID" > "$result_dir/slurm-job.txt" || true
lscpu > "$result_dir/lscpu.txt"
{
    printf 'requested_environment=%s\nconda_prefix=%s\npython=%s\n' "$requested_env" "$CONDA_PREFIX" "$python_bin"
    printf 'PATH_python=%s\n' "$(command -v python || true)"
    "${python_cmd[@]}" -c 'import sys, importlib.util; print("Executable:", sys.executable); print("Prefix:", sys.prefix); print("Search path:", sys.path); print("NumPy spec:", importlib.util.find_spec("numpy"))'
} | tee "$result_dir/environment.txt"
if ! "${python_cmd[@]}" -c 'import numpy; print("NumPy:", numpy.__version__, numpy.__file__)' >> "$result_dir/environment.txt" 2>&1; then
    cat "$result_dir/environment.txt" >&2
    echo "NumPy import failed in $python_bin; see environment.txt above" >&2
    exit 1
fi
"${python_cmd[@]}" -m pip freeze > "$result_dir/pip-freeze.txt"
git rev-parse HEAD > "$result_dir/revision.txt"
git diff -- PIMbench/blocks libpimeval > "$result_dir/source-diff.patch"
printf 'backends=%s\nthreads=%s\npim_threads=%s\nconda_prefix=%s\n' \
    "${backends[*]}" "$threads" "$pim_threads" "$CONDA_PREFIX" >> "$result_dir/environment.txt"

if (( has_cpu || has_gpu )); then
    "${python_cmd[@]}" -c 'import torch; print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda)' | tee -a "$result_dir/environment.txt"
fi
if (( has_gpu )); then
    nvidia-smi | tee "$result_dir/nvidia-smi.txt"
    "${python_cmd[@]}" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
fi
if (( has_pim )); then
    # Build on the compute node so no workstation binaries are reused.
    # Use one checkout per active PIM job: these builds update its binary/archive.
    {
        command -v g++
        g++ --version
        make -B -j "$cores" -C libpimeval perf
        make -B -C PIMbench/blocks perf
    } > "$result_dir/build.log" 2>&1
fi

# All selected backends run sequentially in a single bound Slurm job step.
run_bound() {
    srun --ntasks=1 --cpus-per-task="$cores" --cpu-bind=cores "$@"
}
common=(--backend "${backends[@]}" --threads "$threads" --data-root "$data_root"
        --pim-config "$pim_config" --tile "${BLOCK_TILE:-65536}")
run_bound "${python_cmd[@]}" PIMbench/blocks/blocks.py \
    --manifest PIMbench/blocks/smoke.json "${common[@]}" \
    --mode validate --output "$result_dir/smoke"
"${python_cmd[@]}" PIMbench/blocks/slurm/check_summary.py \
    "$result_dir/smoke/summary.json" PIMbench/blocks/smoke.json \
    --backend "${backends[@]}" --mode validate

if [[ "${SMOKE_ONLY:-0}" == 1 ]]; then
    echo 'Selected backends passed functional smoke; primary sweep not requested.'
    exit 0
fi
"${python_cmd[@]}" PIMbench/blocks/blocks.py --suite models --list > "$result_dir/models-cases.json"
run_bound "${python_cmd[@]}" PIMbench/blocks/blocks.py --suite models "${common[@]}" \
    --warmups "${BLOCK_WARMUPS:-10}" --repetitions "${BLOCK_REPETITIONS:-30}" \
    --output "$result_dir/models"
"${python_cmd[@]}" PIMbench/blocks/slurm/check_summary.py \
    "$result_dir/models/summary.json" "$result_dir/models-cases.json" \
    --backend "${backends[@]}" --mode measure

echo "Completed primary suite: $result_dir/models/summary.json"
