# TruthfulQA: Train/Test steering-vector reliability

This is the **Fig. C** diagnostic from `fig2bc_l2s_reliability`, adapted to
NoSteer, ODESteer, L2S, and ReSteer. It does not run MC1 or judge generated
answers.

![Train/Test reliability for the four steering methods](truthfulqa_vector_reliability.png)

- **Data:** 817 TruthfulQA questions, seed 42, Llama-3.1-8B Base, layer 13
  (zero-indexed). In each of two folds, methods fit on one question split
  and are measured on both it (Train) and the disjoint opposite split (Test).
  Each question appears once in each role across folds.
- **Target:** for every correct/incorrect answer pair within a question, use
  the frozen model's cached last-token states from the unsteered
  `Q: {question}\nA: {answer}` input to form
  `v* = h_correct - h_incorrect`. Average the pair metrics within each
  question, then weight all questions equally in each displayed centroid.
- **Metrics:** x = cosine similarity to `v*` (higher is better);
  y = `abs(||v|| - ||v*||) / ||v*||` (lower is better).
  Small dots are questions, open markers are centroids, and arrows point
  from Train circles to Test squares when the shift is large enough to draw.
  The labeled y-axis segment above 1 is compressed to keep outliers visible.
- **Vectors:** NoSteer applies zero, so its cosine is defined as 0 and both
  splits coincide at (0, 1). ODESteer uses its actual displacement
  `steer(h_incorrect, T=5) - h_incorrect` with the same settings as the
  repository's fixed-strength baseline. ReSteer uses the existing matched
  **T=1** checkpoints (α=0.25), running prompt-only feedback and recording
  the final vector before answer generation. Unlike ODESteer, L2S and
  ReSteer do not take the cached incorrect-answer state as input. This
  diagnostic is not an end-to-end answer-quality ranking.

## Official L2S adaptation

L2S uses [the authors' repository](https://github.com/jayneelparekh/learn-to-steer)
at commit `6e0d11a71e65481285f46191cc42ff71e8b9c5d4`, not the earlier
reference repository's GELU MLP. The adapter executes the authors'
`SteeringNet` and `SteeringTrainer` from the pinned source (only dropping
two unused imports that pull in multimodal dependencies). It retains the
official POPE recipe: width 100, Tanh, bias-free decoder, SVD decoder
initialization, MSE + L1 + cosine objective, 100 epochs, and validation-based
checkpoint selection. Because TruthfulQA has no yes/no strata, all examples
are assigned to one dummy stratum in the unchanged POPE loss loop.

The multimodal input adapter reads the last raw question token at the input
of Llama block 13 (from `Q: {question}`, without an answer); the training
targets remain the same TruthfulQA answer-pair differences as in the prior
figure. For checkpoint selection we hold out about 1/12 of the outer training
questions, grouping all pairs from a question together. Fig. C still plots
the whole outer training fold as **Train**. The outer **Test** fold is used
only for the diagnostic. The other three methods' rows are unchanged.

## Results (GPU 1)

| Method | Train cosine ↑ | Test cosine ↑ | Δ cosine | Train norm error ↓ | Test norm error ↓ | Δ norm error |
|---|---:|---:|---:|---:|---:|---:|
| NoSteer | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| ODESteer | 0.1560 | 0.1505 | −0.0055 | 0.4893 | 0.4893 | +0.0000 |
| L2S (official trainer) | 0.3475 | 0.1755 | −0.1720 | 0.7558 | 0.7763 | +0.0205 |
| ReSteer (T=1) | 0.0376 | 0.0349 | −0.0027 | 0.5318 | 0.5369 | +0.0051 |

Δ is Test minus Train, calculated before rounding. Official L2S has the
highest held-out cosine but the largest directional gap among the steered
methods. ODESteer has the lowest held-out norm error. The earlier reference
L2S scored 0.6350/0.2386 cosine and 0.3480/0.4087 norm error (Train/Test);
this is not a controlled trainer-only comparison because the context
representation and validation protocol also changed.

## Reproduce on GPU 1

Replot the checked-in CSV without fitting again:

```bash
python experiments/vector_reliability/plot.py
```

Rerun **only** official L2S using the same model and answer activation cache.
From the repository root:

```bash
lab=/mnt/nas-public-bing/pinxuanli11/acl2027
out=experiments/vector_reliability
work=results/vector_reliability
mkdir -p "$work"
git clone https://github.com/jayneelparekh/learn-to-steer.git "$work/official-l2s-source"
git -C "$work/official-l2s-source" checkout --detach 6e0d11a71e65481285f46191cc42ff71e8b9c5d4
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
python "$out/official_l2s.py" \
  --official-source "$work/official-l2s-source" \
  --model "$lab/models/Meta-Llama-3.1-8B" \
  --data "$lab/odesteer-run/data/truthfulqa" \
  --work-dir "$work/official-l2s"
python "$out/plot.py"
```

The rerun replaces only the L2S observations in `diagnostics_question.csv`
and records its provenance in `run.json`. It saves fold checkpoints and
backs up the input CSV and metadata under the work directory. To rebuild
all four methods from scratch, first use `evaluate.py --help` and run it
into a fresh directory, then pass that directory as `--figure-dir` to
`official_l2s.py`. That initial evaluator requires `torchdiffeq` and fits
the earlier reference L2S as an intermediate result.

## Matched ReSteer rounds on the same plot

`run_rounds_gpu1.sh` extends the figure with separate ReSteer T=1, T=3, and
T=5 series; T denotes both training and inference update counts. The
existing T=1 observations are kept, T=5 reuses both matched ablation
checkpoints, and T=3 is fitted on each opposite fold because the historical
T=3 run saved answer scores but not its network. The new T=3 fit uses one
epoch, batch size 2, all positive references from the training fold, and
seed 42 + fold. Diagnostics reuse the original Fig. C sampling settings,
targets, and Train/Test questions. Baseline rows are not recomputed.

```bash
bash experiments/vector_reliability/run_rounds_gpu1.sh
```

The launcher waits for free VRAM on GPU 1. Checkpoints and per-fold CSVs
are saved under `results/vector_reliability/resteer-rounds/` so an
interrupted run can resume. Once both added settings complete, the launcher
updates the same PNG/PDF and prints the Train/Test centroids.
