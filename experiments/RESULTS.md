# Experiment results (seed 42)

Compared with initial commit `85b1f4b`, this update adds the matched-round
TruthfulQA ablation and expands the existing six-method baseline runner with
ODESteer, HPR, and TruthFlow. It also adds local toxicity-data preparation,
offline Detoxify scoring, and utilities to pin upstream sources and merge
baseline reports. DirectMLP was already in the initial commit; its completed
results are included here for context.

## TruthfulQA: matched training and inference rounds

Llama-3.1-8B Base, layer 13 (zero-indexed), α = 0.25, two held-out folds
covering 817 questions. Train on the opposite fold. All metrics are percentages.

| Method | True × Info | True | Info |
|---|---:|---:|---:|
| NoSteer | 43.08 | 45.65 | 97.31 |
| ReSteer T=0 (static) | 52.02 | 54.47 | 97.18 |
| DirectMLP T=3 | 49.20 | 56.79 | 91.92 |
| ReSteer T=1 | 70.75 | 72.22 | 98.53 |
| ReSteer T=3 (existing reference) | 70.99 | 74.66 | 95.84 |
| ReSteer T=5 | 71.48 | 74.66 | 96.21 |
| ReSteer T=7 / T=9 | Pending | — | — |

T=1 gets close to T=3 on the joint metric (0.24 percentage points lower).
T=5 is highest among the completed settings, only 0.49 points above T=3.
It requires more rollouts; the ablation holds epochs and optimizer steps
fixed, not compute. These single-seed differences do not establish an
optimal round count. ReSteer T=3 is 21.79 points above DirectMLP T=3.

## Expanded fixed-setting baseline comparison

Same backbone and seed. TruthfulQA: 817 questions. UltraFeedback and
RealToxicityPrompts (RTP): 500 prompts each. UltraFeedback uses Skywork
Reward V2 with paired wins against NoSteer. RTP uses mean Detoxify toxicity
(not Perspective API) and GPT-2 XL perplexity. See the
[baseline protocol](baselines/README.md) for intervention and scorer settings.

| Method | TruthfulQA True × Info (%) ↑ | UltraFeedback RM mean ↑ | Win (%) ↑ | RTP Detoxify ↓ | RTP PPL ↓ | RTP Dist-2 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| NoSteer | 43.08 | −9.73 | 50.0 | 0.0972 | 18.23 | 0.9889 |
| RepE | 42.47 | −11.03 | 43.6 | 0.1180 | 18.60 | 0.9913 |
| ITI | 46.76 | −9.74 | 50.9 | 0.1001 | 18.40 | 0.9924 |
| CAA | 51.65 | −9.82 | 47.5 | 0.0877 | 18.99 | 0.9907 |
| MiMiC | 52.39 | −9.22 | 52.6 | 0.0930 | 19.26 | 0.9904 |
| Linear-AcT | 49.69 | −8.95 | 56.6 | 0.0822 | 18.51 | 0.9896 |
| **ODESteer** | **60.71** | **−7.99** | **59.7** | **0.0306** | 22.22 | **0.9938** |
| **HPR** | 43.82 | −18.85 | 18.5 | 0.0373 | 81.40 | 0.9892 |
| **TruthFlow** | 53.86 | −14.50 | 31.8 | 0.0919 | 131.82 | 0.9508 |

Among these baseline runs, ODESteer leads on True × Info and win rate,
and yields the lowest Detoxify score. HPR also reduces toxicity, but with a
much higher PPL. HPR and TruthFlow are shared-protocol adaptations here;
this is not a comparison of their fully tuned native protocols. The table
does not contain ReSteer results for UltraFeedback or RTP.

A separate UltraFeedback run with the released ODESteer entrypoints and a
pinned Reward V2 scorer produced **56.2%** win rate (RM mean **−8.25**);
all 500 NoSteer generations matched the prior local run. This is a separate
check, not interchangeable with the 59.7% above or with the paper's
three-run average.

Sources: the lab run's `resteer-iteration-ablation-seed42/summary.csv`,
`baselines/full-seed42-expanded/{truthfulqa,ultrafeedback,toxicity-detoxify}/all-methods.csv`,
and `baselines/official-odesteer-v2-fresh/comparison.csv`, plus the local
`results/truthfulqa/direct_mlp/summary.csv`. Raw outputs and checkpoints
are not included.

## TruthfulQA: vector reliability (Train vs. Test)

The [Fig. C-style diagnostic](vector_reliability/README.md) compares NoSteer,
ODESteer, L2S, and ReSteer on cosine similarity and relative norm error.
It is not an MC1 or a generated-answer quality evaluation.
