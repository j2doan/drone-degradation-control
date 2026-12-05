#!/bin/bash
# Train the controllers that crash_curves.py and near_limit.py compare.
#
# D3: ten runs of train_d3.py with its default reward weights, PPO seeds 0 to 9, into
# data/d3/tune_tilt3_cc20_s<seed>/. D1: eight runs of train_d1_torch.py --rsl_rl, PPO
# seeds 0 to 7, into data/d1/rsl_rl_s<seed>/. A run whose folder exists is skipped.
# Each training takes about ten to thirty minutes on a CPU, depending on the machine;
# every training gives a slightly different policy.
#
# Usage (from the drone folder; PY names the Python with torch and mujoco):
#     bash training/d3_ppo_no_controller/train_near_limit_policies.sh
#     PY=.venv-mujoco/bin/python bash training/d3_ppo_no_controller/train_near_limit_policies.sh
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-.venv-mujoco/Scripts/python}

for seed in 0 1 2 3 4 5 6 7 8 9; do
    name=tune_tilt3_cc20_s$seed
    if [ -d "data/d3/$name" ]; then
        echo "[SKIP] data/d3/$name exists"
    else
        "$PY" training/d3_ppo_no_controller/train_d3.py --name "$name" --seed "$seed"
    fi
done

for seed in 0 1 2 3 4 5 6 7; do
    name=rsl_rl_s$seed
    if [ -d "data/d1/$name" ]; then
        echo "[SKIP] data/d1/$name exists"
    else
        "$PY" training/d1_residual_ppo/train_d1_torch.py --name "$name" --rsl_rl \
            --seed "$seed"
    fi
done
