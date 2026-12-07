#!/bin/bash
# sun, sift1M, audio, HIGGS, gist, deep1M,notre
datasets=("gist" "sun" "notre" "audio" )
# source ~/anaconda3/etc/profile.d/conda.sh
# conda activate python
# cd /c/Users/86189/OneDrive/python/k-mean加权聚类  
# bash /c/Users/86189/OneDrive/python/k-mean加权聚类/run_experiments.sh
# 使用 Python 文件的绝对路径
script_path="C:\Users\86189\OneDrive\python\k-mean加权聚类\2025alpha_experiment_kmeans1.py"

# python "C:\Users\86189\OneDrive\python\k-mean加权聚类\2025alpha_experiment_kmeans1.py" --dataset notre --err 1 --k 0

for dataid in "${datasets[@]}"s
do
    echo "Running: python3 $script_path --dataset $dataid --err 0 --k 1"
    python "$script_path" --dataset "$dataid" --err 0 --k 1 || echo "Command failed for $dataid with --err 0 --k 1"
done


for dataid in "${datasets[@]}"
do
    echo "Running: python3 $script_path --dataset $dataid --err 1 --k 0"
    python "$script_path" --dataset "$dataid" --err 1 --k 0 || echo "Command failed for $dataid with --err 1 --k 0"
done


