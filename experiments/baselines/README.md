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
