#!/bin/bash
#SBATCH --job-name=pim-blocks-cpu-pim
#SBATCH --error=logs/pim-blocks/cpu-pim-%j.err
#SBATCH --output=logs/pim-blocks/cpu-pim-%j.out
#SBATCH --partition=standard
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --account=hplp

export BLOCK_BACKENDS="${BLOCK_BACKENDS:-cpu:pim}"
source "${SLURM_SUBMIT_DIR:?}/PIMbench/blocks/slurm/rivanna_run.sh"
