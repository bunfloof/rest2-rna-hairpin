#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=gr.out
#SBATCH -A anakano_429

# Based on pdf.sl for CARC Discovery

module purge
module load usc
module load cuda

gcc -O2 -o gr0 gr0.c -lm
nvcc -O2 -fmad=false -o gr gr.cu # match CPU rounding at bin edges
mkdir -p results

for set in state_OP_NA window_OP_NA ladder_OP_NA bench_RNA_IONS; do
  if [ -f data/$set.bin ]; then
    echo "##### $set, CPU: gcc -O2 -o gr0 gr0.c -lm #####"
    ./gr0 data/$set.bin results/${set}_cpu
    echo "##### $set, GPU: nvcc -O2 -fmad=false -o gr gr.cu #####"
    ./gr data/$set.bin results/${set}_gpu
    if cmp -s results/${set}_cpu_hist.txt results/${set}_gpu_hist.txt; then
      echo "CPU and GPU pair counts are identical"
    else
      echo "CPU and GPU pair counts are not identical: run check_gr.py to see by how much"
    fi
  fi
done
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
