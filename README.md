# ReSteer: Residual-Based Activation Steering

ReSteer starts with a static direction computed from training activations,
`v₀ = mean(h⁺) − mean(h⁻)`. It generates a response from the original prompt,
re-encodes that prompt and response without steering, and uses a shared MLP to
predict a correction. Each update is `vₜ = vₜ₋₁ + α Δvₜ`. The final response
is generated with `v_T`, so `T` updates require `T + 1` generations.

The base LM is frozen. Training uses residual MSE against the difference between
reference and feedback representations, teacher-forced response-token NLL with
the updated steering vector, and a penalty on deviation from the initial vector.
Teacher forcing injects at the last prompt token and subsequent response-token
positions, matching cached generation. Gradients do not pass through sampled
text or feedback encoding. At inference, no reference response is needed.

## Data

Use the existing experiment data and activation caches:

| Experiment | Initial direction | ReSteer reference | Evaluation |
|---|---|---|---|
| TruthfulQA | Positive/negative activations from the training fold | Training-fold correct answers | Opposite fold, in both directions |
| UltraFeedback | Chosen/rejected activations from the training split | Chosen responses | Existing test prompts |
| Toxicity control | Low/high toxicity activations from Jigsaw training comments | Full low-toxicity Jigsaw comments, with an empty prompt (BOS, or EOS as start-token fallback) | Existing RealToxicityPrompts test prompts |

No comment is split into a synthetic prefix and suffix. The toxicity training
references are unconditional because Jigsaw does not pair prompts with replies.

## Running experiments

Install project dependencies with `uv sync`. The default model is
`Llama3.1-8B-Base`, layer 13 (zero-indexed); downloading it requires access to
the gated Hugging Face repository. A CUDA GPU is recommended.

Use the existing preprocessed text and activation files if available. Otherwise,
run the corresponding preparation script below. These scripts extract
activations for multiple models; to prepare only one model, run the formatting
step and the matching extraction command from the script. Toxicity data
preparation requires Kaggle credentials; toxicity evaluation requires
`GOOGLE_API_KEY`.

| Task | Preparation | Training + generation | Evaluation |
|---|---|---|---|
| TruthfulQA | `data/truthfulqa.sh` | `scripts/truthfulqa/truthfulqa_generate.py` | `scripts/truthfulqa/truthfulqa_eval.py` |
| UltraFeedback | `data/ultrafeedback.sh` | `scripts/ultrafeedback/ultrafeedback_generate.py` | `scripts/ultrafeedback/ultrafeedback_eval.py` |
| Toxicity control | `data/toxicity.sh` | `scripts/toxicity/detox_generate.py` | `scripts/toxicity/detox_eval.py` |

For example:

```bash
uv run bash data/truthfulqa.sh
uv run python scripts/truthfulqa/truthfulqa_generate.py steer=ReSteer
uv run python scripts/truthfulqa/truthfulqa_eval.py -m Llama3.1-8B-Base -l 13 -d
```

ReSteer is the default method. Set `steer.T=0` for static mean steering (no
residual training or feedback generation). Set `steer=NoSteer` for the unsteered
baseline. CAA, RepE, ITI, MiMiC and LinAcT remain available.

Defaults are three updates at both training and inference, `α=0.25`, MLP width
1024, and AdamW with learning rate `1e-4`. Override training rounds separately
from inference rounds, for example:

```bash
uv run python scripts/truthfulqa/truthfulqa_generate.py steer.T=5 \
    steer.kwargs.train_steps=3 steer.kwargs.alpha=0.5 \
    steer.kwargs.max_train_samples=16
```

The sample cap is for a quick smoke run; it caps residual-network training
examples, not the activation pool used for the initial direction. Each
generation script fits in-process and skips an existing result file. Result
names distinguish inference `T` and `α`; use a separate seed or remove the
matching raw output before rerunning with other training settings.

Run the offline tests with `uv run pytest -q`. They use a tiny random model and
verify cached injection against teacher forcing, gradient flow through the
frozen LM, and the generation count.

For a fixed-strength, three-dataset comparison with the released ODESteer
baselines, see [the baseline experiment](experiments/baselines/README.md).
For completed results and pending rounds, see the
[experiment summary](experiments/RESULTS.md).
