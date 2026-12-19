"""Add matched train/inference ReSteer T=3 and T=5 to the Fig. C data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
from lightning import seed_everything
from omegaconf import OmegaConf
from transformers import GenerationConfig

from evaluate import (
    FIELDS, LAYER, MODEL_KEY, ROOT, SEED, SPLITS, HuggingFaceLM,
    load_fold, restore_resteer, resteer_vectors, vector_metrics,
)

ROUNDS = (3, 5)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_t3(lm, data_dir, train, fold, settings, path):
    from truthfulqa_generate import messages_for

    with (data_dir / "texts" / f"pos_{1-fold}.jsonl").open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    examples = [
        (lm.tokenizer.apply_chat_template(messages_for(row["question"]), tokenize=False,
                                          add_generation_prompt=True), row["answer"])
        for row in records if isinstance(row["answer"], str) and row["answer"].strip()
    ]
    method = lm.steer_model
    seed_everything(SEED + fold)
    method.train_steps = 3
    method.train_batch_size = settings["train_batch_size"]
    method.fit(*train[:2], examples=examples)
    torch.save({"rounds": 3, "training_fold": 1 - fold,
                "mean_vector": method.mean_vector,
                "network": method.network.state_dict()}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def question_rows(method, fold, split, data, vectors):
    pos, neg, groups = data
    for (idx, _, p, n), vector in zip(groups, vectors, strict=True):
        target = pos[p, None, :] - neg[None, n, :]
        cosine, error = vector_metrics(vector, target)
        yield dict(fold=fold, split=split, method=method, q_idx=idx,
                   num_pairs=len(p) * len(n), cosine_similarity=cosine.mean().item(),
                   magnitude_relative_error=error.mean().item())


def merge_rounds(base, extra):
    def key(row):
        return tuple(str(row[col]) for col in ("fold", "split", "q_idx", "num_pairs"))
    template = [key(r) for r in base if r["method"] == "ReSteer"]
    expected = set(template)
    if not expected or len(template) != len(expected):
        raise ValueError("Missing or duplicate T=1 observations")
    for t in ROUNDS:
        keys = [key(r) for r in extra if r["method"] == f"ReSteer T={t}"]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f"T={t} observations do not match T=1")
    return [r for r in base if r["method"] not in {f"ReSteer T={t}" for t in ROUNDS}] + extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "t5-checkpoints", "work-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required.")
    sys.path.insert(0, str(ROOT / "scripts/truthfulqa"))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.figure_dir / "diagnostics_question.csv"
    meta_path = args.figure_dir / "run.json"
    meta = json.loads(meta_path.read_text())
    if meta["layer"] != LAYER or meta["model_key"] != MODEL_KEY or meta["rounds"] != 1:
        raise ValueError("Expected the T=1 Fig. C base at layer 13 on Llama-3.1-8B")
    for stem, expected in meta["split_sha256"].items():
        if hashlib.sha256((args.data / "texts" / f"{stem}.jsonl").read_bytes()).hexdigest() != expected:
            raise ValueError(f"TruthfulQA split mismatch for {stem}")
    with csv_path.open(newline="") as handle:
        base = list(csv.DictReader(handle))
    settings = OmegaConf.to_container(OmegaConf.load(ROOT / "confs/steer/ReSteer.yaml").kwargs)
    settings.update(train_steps=3, train_batch_size=2)
    if settings["alpha"] != meta["resteer_alpha"]:
        raise ValueError("ReSteer alpha differs from the base run")
    data = [load_fold(args.data, i) for i in (0, 1)]
    config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=.7,
                              top_p=.9, repetition_penalty=1.1)

    lm = None
    extra = []
    for t in (5, 3):
        checkpoints = args.work_dir if t == 3 else args.t5_checkpoints
        for fold in (0, 1):
            fold_csv = args.work_dir / f"T{t}-fold{fold}.csv"
            if not fold_csv.exists():
                if lm is None:
                    lm = HuggingFaceLM(str(args.model), "ReSteer",
                                       default_generation_config=config,
                                       steer_model_kwargs=settings, steer_layer_idx=LAYER,
                                       device={"": 0}, dtype=torch.bfloat16)
                train = data[1-fold]
                path = checkpoints / f"fold{fold}-trained.pt"
                if t == 3 and not path.exists():
                    print(f"Fitting T=3 fold {fold} on split {1-fold}", flush=True)
                    save_t3(lm, args.data, train, fold, settings, path)
                restore_resteer(lm, fold, train, checkpoints, t)
                rows = []
                for split, subset in zip(SPLITS, (train, data[fold]), strict=True):
                    print(f"Evaluating T={t} fold {fold} {split}", flush=True)
                    vectors = resteer_vectors(lm, subset[2], meta["batch_size"], t)
                    rows.extend(question_rows(f"ReSteer T={t}", fold, split, subset, vectors))
                write_csv(fold_csv, rows)
            with fold_csv.open(newline="") as handle:
                extra.extend(csv.DictReader(handle))

    merged = merge_rounds(base, extra)
    meta["resteer_round_sweep"] = {
        "train_and_inference_rounds": [1, *ROUNDS],
        "t1_source": meta["resteer_checkpoints"],
        "t3_source": str(args.work_dir), "t3_train_seed_by_fold": [SEED, SEED + 1],
        "t3_train_batch_size": 2, "t5_source": str(args.t5_checkpoints),
        "model": str(args.model), "eval_seed": SEED,
    }
    write_csv(csv_path, merged)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Added {len(extra)} observations for T=3 and T=5", flush=True)


if __name__ == "__main__":
    main()
