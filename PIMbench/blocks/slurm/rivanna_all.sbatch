#!/bin/bash
#SBATCH --job-name=pim-blocks-all
#SBATCH --error=logs/pim-blocks/all-%j.err
#SBATCH --output=logs/pim-blocks/all-%j.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --account=hplp

export BLOCK_BACKENDS="${BLOCK_BACKENDS:-cpu:gpu:pim}"
source "${SLURM_SUBMIT_DIR:?}/PIMbench/blocks/slurm/rivanna_run.sh"
