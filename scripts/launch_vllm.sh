#!/usr/bin/env bash
# Launch a vLLM OpenAI-compatible server for SMAT experiments.
#
# Usage:
#   ./scripts/launch_vllm.sh [MODEL] [PORT] [TP]
#
# Examples:
#   # Llama-3.3-70B on 4 H100s, default port 8000
#   ./scripts/launch_vllm.sh meta-llama/Llama-3.3-70B-Instruct 8000 4
#
#   # Qwen2.5-72B on 4 H100s, port 8001
#   ./scripts/launch_vllm.sh Qwen/Qwen2.5-72B-Instruct 8001 4
#
#   # Llama-3-8B on a single H100, port 8002
#   ./scripts/launch_vllm.sh meta-llama/Meta-Llama-3-8B-Instruct 8002 1
#
# Historical helper defaults below: dtype auto and max-model-len 8192.
# This helper is not the evaluated SMAT-R serving configuration.
#
# SLURM template (for HPC users): uncomment and adjust the #SBATCH lines below.
# The script works fine without SLURM on a local multi-GPU box.
#
# #SBATCH --job-name=smat_vllm
# #SBATCH --partition=YOUR_GPU_PARTITION
# #SBATCH --nodes=1
# #SBATCH --gres=gpu:h100:4
# #SBATCH --cpus-per-task=32
# #SBATCH --mem=256G
# #SBATCH --time=24:00:00
# #SBATCH --output=logs/vllm_%j.log

set -euo pipefail

MODEL=${1:-"meta-llama/Llama-3.3-70B-Instruct"}
PORT=${2:-8000}
TP=${3:-4}  # tensor-parallel size (= number of GPUs to shard across)

echo "=== SMAT vLLM server ==="
echo "Model:           $MODEL"
echo "Port:            $PORT"
echo "Tensor parallel: $TP"
echo "Host:            $(hostname)"
if command -v nvidia-smi >/dev/null; then
    echo "GPUs visible:    $(nvidia-smi -L | wc -l)"
fi
echo "========================"

exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --tensor-parallel-size "$TP" \
    --port "$PORT" \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    --dtype auto
