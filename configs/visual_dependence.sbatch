#!/bin/bash
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# Runs one baseline model over the visual-dependence inputs written by build_visdep_inputs.
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-VL-7B-Instruct,TAG=qwen25vl7b configs/visual_dependence.sbatch
export VLLM_WORKER_MULTIPROC_METHOD=spawn
V=${TC3_VQA_VISDEP:-$TC3_VQA_WORK/visdep}
python -m tc3_vqa.eval.eval_visdep --model "$MODEL" --input "$V/visdep_input.json" --out "$V/visdep_${TAG}.jsonl" --tensor-parallel-size 2
