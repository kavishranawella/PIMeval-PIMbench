#!/bin/bash
#SBATCH --job-name=pim-blocks-gpu
#SBATCH --error=logs/pim-blocks/gpu-%j.err
#SBATCH --output=logs/pim-blocks/gpu-%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --account=hplp

set -eo pipefail
module purge
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${BLOCK_CONDA_ENV:-pim-blocks}"
set -u

# Submit from the repository root. Preserve Slurm's CUDA_VISIBLE_DEVICES.
cd "${SLURM_SUBMIT_DIR:?Submit this job from the pimeval repository root}"
test -f PIMbench/blocks/blocks.py
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

result_dir="${BLOCK_OUTPUT_ROOT:-PIMbench/blocks/results/rivanna}/job-${SLURM_JOB_ID}"
data_root="${BLOCK_DATA_ROOT:-PIMbench/blocks/datasets}"
mkdir -p "$result_dir"
echo "Node: $HOSTNAME; job: $SLURM_JOB_ID; results: $result_dir"
nvidia-smi | tee "$result_dir/nvidia-smi.txt"
scontrol show job "$SLURM_JOB_ID" > "$result_dir/slurm-job.txt" || true
python -m pip freeze > "$result_dir/pip-freeze.txt"
git rev-parse HEAD > "$result_dir/revision.txt"
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable: check PyTorch build and node driver'; print('GPU:', torch.cuda.get_device_name(0))"

# The runner records unavailable/unsupported statuses without necessarily exiting
# nonzero. Explicitly require every requested GPU case to pass.
check_summary() {
    python - "$1" "$2" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert len(rows) == int(sys.argv[2]), f'Unexpected case count: {len(rows)}'
failed = [(r['id'], r['status'], r.get('reason')) for r in rows
          if r['backend'] != 'gpu' or r['status'] != 'passed']
assert not failed, f'GPU cases did not pass: {failed}; inspect per-case logs'
PY
}

# Validate CUDA correctness before starting the primary sweep.
python PIMbench/blocks/blocks.py \
    --manifest PIMbench/blocks/smoke.json --backend gpu \
    --data-root "$data_root" --mode validate --output "$result_dir/smoke"
check_summary "$result_dir/smoke/summary.json" 3

if [[ "${SMOKE_ONLY:-0}" == 1 ]]; then
    echo "GPU functional smoke passed; primary sweep not requested."
    exit 0
fi

python PIMbench/blocks/blocks.py \
    --suite models --backend gpu --threads 1 \
    --warmups "${BLOCK_WARMUPS:-10}" --repetitions "${BLOCK_REPETITIONS:-30}" \
    --data-root "$data_root" --output "$result_dir/models"
check_summary "$result_dir/models/summary.json" 9

echo "Completed nine primary GPU block cases: $result_dir/models/summary.json"
