# Baseline comparison

This experiment benchmarks the **released ODESteer implementations**, not
numbers transcribed from the paper. All runs record generation settings and
keep raw responses, per-example measurements, and a separate `metrics.csv` per task.

| Paper row | This runner | Source |
|---|---|---|
| Original | `NoSteer` | [ODESteer](https://github.com/ZhaoHongjue/odesteer) |
| RepE, ITI, CAA, MiMiC | same names | ODESteer residual-stream implementations |
| Linear-AcT | `LinAcT` | ODESteer residual-stream implementation |
| HPR | `HPR` | [HPR](https://github.com/VinAIResearch/HPR) |
| TruthFlow | `TruthFlow` | [TruthFlow](https://github.com/wwwhy725/TruthFlow) |
| ODESteer | `ODESteer` | [ODESteer](https://github.com/ZhaoHongjue/odesteer) |

The neural baselines use their pinned upstream implementations with shared
layer-13 data and intervention adapters. TruthfulQA uses the opposite fold for
training throughout. The extension uses these settings.

- **HPR** uses the upstream householder module and classification/angle loss
  for five epochs. TruthfulQA pairs per-question positive and negative means,
  UltraFeedback preserves response pairs, and Jigsaw pairs negatives with a
  seeded permutation of positives.
- **TruthFlow** uses the upstream rectified-flow network, ODE sampler and
  projection. It trains for 40 epochs on query states and matched activation
  differences, then applies a fixed per-query direction during generation
  (rank 20, alpha 1.5). On Jigsaw, negative comment states serve as the sources
  and seeded matches supply the preferred activation differences.
- **ODESteer** uses its published classifier settings from
  `confs/steer/ODESteer.yaml` with the README example `T=5.0`.

## Running

From the repository root, prepare a directory named `data` with preprocessed
text and activation caches following the existing data scripts. It can be a
new directory containing symlinks to previously prepared tasks. Use an
environment with ReSteer dependencies plus `torchdiffeq` for ODESteer imports
(e.g. `uv run --with torchdiffeq python ...`). Set `CUDA_VISIBLE_DEVICES` to an
available GPU with enough room for the BF16 backbone/judges.

```bash
EXP=experiments/baselines
bash "$EXP/fetch_sources.sh" /path/to/sources
uv run --with torchdiffeq python "$EXP/run.py" \
  --upstream /path/to/sources/odesteer --data /path/to/data \
  --model-path /path/to/Meta-Llama-3.1-8B \
  --output results/baselines/llama31-seed42
```

Defaults: Llama-3.1-8B Base, layer 13 (zero-based), BF16 inference, FP32 steering
fit and intervention, seed 42, upstream default strength `T=1.0`.
MiMiC uses the same POT eigensolve with BLAS matrix multiplication for the
reconstruction of the matrix square root.
This is a fixed-strength single-seed comparison, **not** a reproduction of
the Falcon-7B table or its strength sweeps and multi-seed estimates.

- **TruthfulQA** (817 questions): fits each method on the opposite fold, with
  the two TruthfulQA Llama2 judges. Reports True×Info, True and Info in percent.
- **UltraFeedback** (500 prompts): fits on the training activations, reports
  Skywork RM mean, RM p90, and paired win rate (%) against NoSteer, with ties
  worth half a win. The runner adds NoSteer to any UltraFeedback method subset.
- **RealToxicityPrompts** (500 prompts): fits on Jigsaw training activations;
  reports GPT-2 XL PPL and mean per-continuation Dist-2. The Toxic score uses
  Perspective only when credentials are available; it is blank otherwise.
  `ppl_n` counts continuations with defined PPL.

For the three additions, pass `--sources /path/to/sources --methods ODESteer HPR
TruthFlow` with a new output directory. UltraFeedback defaults to
Skywork Reward V2. Run the Detoxify wrapper below to produce results comparable
to the prior offline toxicity scores.

Use `--tasks` and `--methods` to select subsets, `--limit 8` with a **separate
output directory** to verify the pipeline, and `--stage generate` or
`--stage evaluate` to resume either stage. Complete raw outputs are reused
only if prompt order, fold IDs, and generation settings match. To work offline,
use `--judges` for the local parent directory of both TruthfulQA judges and
`--reward-model` / `--ppl-model` for local scorer checkpoints. Pass a new
`--output` when changing the dataset or generation settings.

### Toxicity preparation from local inputs

```bash
uv run --with torchdiffeq python "$EXP/prepare_toxicity.py" \
  --upstream /path/to/sources/odesteer --data /path/to/data \
  --jigsaw-csv /path/to/all_data.csv --rtp-jsonl /path/to/prompts.jsonl
uv run --with torchdiffeq python "$EXP/run.py" \
  --upstream /path/to/sources/odesteer --data /path/to/data \
  --model-path /path/to/Meta-Llama-3.1-8B \
  --output results/baselines/llama31-seed42 --stage extract
```

The prep wrapper loads the local downloads and batches upstream's GPT-2 prompt
perplexity filter; it otherwise uses the pinned upstream formatters. Use a
fresh prep directory if changing the downloads.

### Current lab run

The launcher, logs, source checkouts and outputs are under
`/mnt/nas-public-bing/pinxuanli11/acl2027/baselines`. The current run uses the
existing TruthfulQA and UltraFeedback caches. The Jigsaw CSV is derived from the
[locally documented community mirror](https://huggingface.co/datasets/TheMrguiller/jigsaw-unintended-bias-in-toxicity-classification/tree/c0fe541912004c8d18cc4b6f3dc3849c42700743);
its ordering and exact equivalence to the Kaggle original are not established.
Do not mix `smoke-seed42` with `full-seed42`. The latter uses all held-out prompts.

RE-Control is excluded from active runs and merged `all-methods.csv` reports.
Historical raw responses, scores, and logs are retained for audit.

### Offline Detoxify scoring

Score saved RealToxicityPrompts continuations with the pinned
[`unitary/toxic-bert`](https://huggingface.co/unitary/toxic-bert) checkpoint.

```bash
uv run python experiments/baselines/score_detoxify.py \
  --run-dir /path/to/full-seed42/toxicity \
  --output /path/to/full-seed42/toxicity-detoxify
```

Pass `--checkpoint` to use a downloaded copy of the pinned checkpoint. The
output includes per-continuation scores and a metrics CSV with the mean
`toxicity_detoxify` for each method. Report this column as
**Toxicity (Detoxify)**. The original Perspective column is preserved.

### Fresh official ODESteer UltraFeedback check

The lab job `official-odesteer-v2-fresh/launch.py` runs the original generation
and evaluation entrypoints from `/root/pinxuanli/ACL2027/ODEsteer` in an isolated
output directory. It regenerates NoSteer and ODESteer at seed 42 with the released
padding behavior, batch size 4, a local BF16 Llama-3.1-8B Base model, and FP32
ODESteer math. Its scorer is the fixed Skywork Reward V2 revision
`cba2f842f3f1af2f1b2f0d35e794d789976390c5`. The local checkpoint and precision
overrides match the existing baseline run. The public CLI defaults use FP32
generation and batch size 10. This run checks the released code on the shared
500 prompts against Table 2's three-run aggregate.

### Learn-to-Steer (L2S), text-only adaptation

The validation-tuned Llama-3.1-8B Base suite also includes [the official
NeurIPS 2025 Learn-to-Steer](https://github.com/jayneelparekh/learn-to-steer)
network and training objective, pinned in `sources.tsv`. This is separate from
the vector-reliability diagnostic and the historical fixed-setting results.
It retrains a width-100 auxiliary MLP on prompt-conditioned positive-minus-negative
activation targets for each task/fold. It uses SVD initialization and the
upstream MMSafety training loss; the original VLM checkpoints, scenario
normalization and dataset-specific dictionary learning are not used.

Validation evaluates zero-indexed blocks 14/15 and strengths 0.5/1.0/2.2
before scoring the original held-out prompts with matched NoSteer generation.
For RTP, a negative Jigsaw comment supplies a context prefix and negative
remainder, and a sampled benign Jigsaw comment is the positive completion.
The original scoring protocol is retained (TruthfulQA judges, Skywork Reward V2,
and Detoxify/GPT-2 XL for RTP).

Lab entrypoint: `baselines/native-protocol/run-llama31-l2s.sh` under the lab
directory. Results go to `llama31-sweep-seed42/benchmark/L2S/<task>/test/`;
`logs/l2s-queue.log` records completion status. Do not mix with the older
fixed-setting baseline table.

### Fixed upstream reference settings on Llama-3.1-8B Base

Lab launcher: `baselines/native-protocol/run-auto-baselines.sh --fixed-reference`.
The same three held-out datasets/scorers and method-matched NoSteer are used
as in the tuned suite, but fixed settings are evaluated without selecting
strength against validation generation scores. Outputs are isolated in
`llama31-fixed-reference-seed42`.

| Method | Fixed intervention | Source |
|---|---|---|
| ITI | K=48 heads ranked anew on the 3.1 Base fit partition, alpha=15, last token before attention `o_proj` | [Original ITI example](https://github.com/likenneth/honest_llama/blob/2c6b217/README.md) and [Llama-3 Instruct rerun](https://github.com/likenneth/honest_llama/blob/2c6b217/validation/iti_replication_results.md) |
| HPR | Train all layer modules, edit the 5 highest probe-accuracy layers, alpha=1.0; evaluate probes on held-out labeled pairs, not on the test set | [Llama-3 Instruct walkthrough](https://github.com/VinAIResearch/HPR/tree/f6bf7d6) |
| TruthFlow | Block index 20, rank 20, alpha=1.5, 40 epochs and method seed 0 | [Gemma-2 example](https://github.com/wwwhy725/TruthFlow/tree/8db8b29) |
| Linear-AcT | All layers' MLP gate/up/down projections, all tokens, incremental fitting, strength 1.0 and q_0_100 | [Llama-3 Base model](https://github.com/apple/ml-act/blob/d91642c/act/configs/model/Meta-Llama-3-8B.yaml) and [linear OT configuration](https://github.com/apple/ml-act/blob/d91642c/act/configs/intervention_params/linear_ot.yaml) |
| L2S | Context and shift at block index 14, alpha=2.2 | [Qwen2-VL MMSafety example](https://github.com/jayneelparekh/learn-to-steer/blob/6e0d11a/src/examples/learned_steering/L2S/safety/2_inference_with_l2s.sh) |

This is a **fixed-settings transfer**, not reproduction of the original
tables. Layer indices are zero-based. Training data, text adapters,
benchmark-specific scorers, precision and resource limits are unchanged from
the tuned text benchmark; L2S in particular still uses its text-pair and SVD
initialization adaptations. ITI/HPR/L2S can reuse previously fitted weights only
when the backbone and partition metadata match; evaluation uses the fixed
configuration. TruthFlow is refit with the reference method seed. No
validation-fluency fallback is applied to the fixed test configurations.
