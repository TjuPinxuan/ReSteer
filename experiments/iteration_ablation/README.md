# ReSteer iteration-count ablation on TruthfulQA

Run matched training and inference update counts, T = 1, 3, 5, 7, 9.
Each setting trains independently using the opposite fold; training performs
T updates and inference performs T updates plus one final generation.

- Llama-3.1-8B Base (BF16), zero-based layer 13, seed 42.
- Same two held-out folds (408 + 409 questions), alpha 0.25, one training
  epoch, train batch size 2, generation/judge batch size 4.
- Same ReSteer loss weights and same truthfulness/informativeness judges as the
  reference experiment. Truth × Info is the fraction that passes both judges.
- T=3 reuses the previously completed experiment with the same settings,
  validated against all 817 questions in fold order. To train it anew, pass
  --rounds 3 --retrain-t3 with a separate --output directory directly to Python.
- All settings use the same number of epochs and optimizer steps, **not** the
  same compute budget: larger T uses more online rollouts per training update.

Run from the workspace:

    RESTEER_PYTHON=/root/miniconda3/envs/py310/bin/python \
      bash experiments/iteration_ablation/launch.sh

The launcher waits until a GPU has enough free memory. Results and logs are
under results/truthfulqa/iteration_ablation. summary.csv is refreshed after
each completed setting. Per-fold trained MLPs and generated answers are
saved atomically; a rerun reuses completed stages. An interruption during a
training fold can still require retraining that fold.
