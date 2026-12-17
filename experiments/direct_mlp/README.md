# DirectMLP TruthfulQA baseline

The MLP sees one vector, the final-token activation of a question and an
incorrect answer at layer 13. Its output is trained against the mean
activation of the same question's correct answers with mean per-example
Euclidean distance. The frozen Llama model is used for held-out generation only.
Each of three steering updates adds 0.25 times the difference between the
predicted target and the feedback representation to the running steering vector.
The initial vector uses the original pooled positive and negative means.

The two held-out folds cover all 817 questions and use seed 42 and the same
judges as the prior ReSteer experiment. Fold outputs and judge scores are
saved under results/truthfulqa/direct_mlp. A rerun reuses completed folds.

Run from the repository root with the same local checkpoints:

    LAB=/mnt/nas-public-bing/pinxuanli11/acl2027
    PYTHONPATH=src:scripts/truthfulqa HF_HUB_OFFLINE=1 \
      python experiments/direct_mlp/run_truthfulqa.py \
      --model "$LAB/models/Meta-Llama-3.1-8B" --judges "$LAB/models"
