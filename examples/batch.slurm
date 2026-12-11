#!/bin/bash
#SBATCH --job-name=teads
#SBATCH --cpus-per-task=40
#SBATCH --mem=100G
#SBATCH --output=teads-%j.log
set -euo pipefail
# Adjust environment initialization and all paths before submission.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate teads
teads run --genome /path/to/genomes --outdir /path/to/results --jobs 2 --threads 20
