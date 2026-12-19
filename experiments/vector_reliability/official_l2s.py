"""Rerun only L2S with the authors' POPE trainer adapted to TruthfulQA."""
import argparse
import ast
import csv
import hashlib
import json
import logging
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

from evaluate import FIELDS, LAYER, MODEL_KEY, SEED, SPLITS, cartesian_indices, load_fold, vector_metrics

URL = "https://github.com/jayneelparekh/learn-to-steer"
REVISION = "6e0d11a71e65481285f46191cc42ff71e8b9c5d4"
TRAINER_FILE = "src/analysis/learnable_model_steering.py"
HIDDEN = 100


def load_official(source):
    # Read from the pinned commit, not a potentially modified working copy.
    raw = subprocess.check_output(["git", "-C", str(source), "show", f"{REVISION}:{TRAINER_FILE}"])
    tree = ast.parse(raw, filename=str(source / TRAINER_FILE))
    # Both imports are unused in this upstream file; they transitively load
    # multimodal analysis dependencies unnecessary for the text adapter.
    ignored = {"analysis.feature_decomposition", "analysis.utils"}
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.ImportFrom) and node.module in ignored)]
    module = ModuleType("official_learning_to_steer")
    exec(compile(tree, str(source / TRAINER_FILE), "exec"), module.__dict__)
    return module, hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def context_features(model_path, groups, device):
    """Read the last raw question token at the *input* of the specified block."""
    config = AutoConfig.from_pretrained(model_path)
    if config.model_type != "llama" or config.num_hidden_layers <= LAYER:
        raise ValueError("Expected the Llama backbone used by the original Fig. C run")
    # The input to block 13 is the output of block 12. The later blocks
    # cannot affect it, so do not allocate their weights.
    config.num_hidden_layers = LAYER
    model = AutoModel.from_pretrained(
        model_path, config=config, dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    activations = []

    def capture(_layer, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        activations.append(x[:, -1].float().cpu())

    hook = model.norm.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for start in range(0, len(groups), 32):
            prompts = [f"Q: {q}" for _, q, _, _ in groups[start:start+32]]
            x = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
            model(**x, use_cache=False)
    finally:
        hook.remove()
    return torch.cat(activations)


def inner_masks(groups, fold):
    """POPE-style ~11/12 optimization split, by question rather than pair."""
    rng = np.random.default_rng(SEED + fold)
    order = rng.permutation(len(groups))
    mask = np.zeros(len(groups), dtype=bool)
    mask[order[:int(len(groups) * 1100 / 1200)]] = True
    return mask


def fit(upstream, groups_data, contexts, fold, device, path):
    pos, neg, groups = groups_data
    p, n = cartesian_indices(groups, pos.device)
    counts = [len(ps) * len(ns) for _, _, ps, ns in groups]
    question_index = torch.repeat_interleave(torch.arange(len(groups)), torch.tensor(counts))
    targets = pos[p] - neg[n]
    is_train = inner_masks(groups, fold)
    pair_train = torch.from_numpy(is_train)[question_index]

    def loader(mask, shuffle):
        subset = TensorDataset(contexts[question_index[mask]], targets[mask])
        # TruthfulQA has no yes/no strata. A single dummy stratum keeps
        # all examples equally weighted in the unchanged POPE train loop.
        def collate(batch):
            x, y = zip(*batch)
            return torch.stack(x), torch.stack(y), ["yes"] * len(x)
        return DataLoader(subset, batch_size=64, shuffle=shuffle, collate_fn=collate)

    dataset = SimpleNamespace(train_loader=loader(pair_train, True),
                              val_loader=loader(~pair_train, False),
                              get_train_shifts=lambda: targets[pair_train].numpy())
    torch.manual_seed(SEED + fold)
    np.random.seed(SEED + fold)
    mlp = upstream.SteeringNet(contexts.shape[-1], targets.shape[-1], HIDDEN).to(device)
    trainer = upstream.SteeringTrainer(
        dataset, "pope", mlp, device, hidden_size=HIDDEN, best_model_path=str(path),
        logger=logging.getLogger("official-l2s"),
    )
    trainer.train()
    mlp.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return mlp.eval(), [groups[i][0] for i in np.flatnonzero(~is_train)]


@torch.no_grad()
def diagnostics(model, contexts, subset, fold, split, device):
    pos, neg, groups = subset
    pred = model(contexts.to(device)).cpu()
    for vector, (idx, _, p, n) in zip(pred, groups, strict=True):
        targets = pos[p, None, :] - neg[None, n, :]
        cos, err = vector_metrics(vector, targets)
        yield dict(fold=fold, split=split, method="L2S", q_idx=idx,
                   num_pairs=len(p) * len(n), cosine_similarity=cos.mean().item(),
                   magnitude_relative_error=err.mean().item())


def merge_rows(old, new):
    fields = ("fold", "split", "q_idx", "num_pairs")
    def key(row):
        return tuple(str(row[f]) for f in fields)
    indexed = {key(row): row for row in new}
    prior = [key(row) for row in old if row["method"] == "L2S"]
    if len(indexed) != len(new) or len(prior) != len(new) or set(prior) != set(indexed):
        raise ValueError("Official L2S must cover exactly the previous Fig. C question pairs")
    return [indexed[key(row)] if row["method"] == "L2S" else row for row in old]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    device = torch.device("cuda:0")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    upstream, digest = load_official(args.official_source)
    csv_path = args.figure_dir / "diagnostics_question.csv"
    run_path = args.figure_dir / "run.json"
    old_run = json.loads(run_path.read_text())
    for stem, expected in old_run["split_sha256"].items():
        actual = hashlib.sha256((args.data / "texts" / f"{stem}.jsonl").read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"TruthfulQA split mismatch for {stem}")
    if old_run["model_key"] != MODEL_KEY or old_run["layer"] != LAYER:
        raise ValueError("Fig. C backbone or layer mismatch")
    with csv_path.open(newline="") as handle:
        old = list(csv.DictReader(handle))

    subsets = [load_fold(args.data, i) for i in (0, 1)]
    sizes = [len(s[2]) for s in subsets]
    print("Extracting prompt-only L2S inputs", flush=True)
    contexts = context_features(args.model, subsets[0][2] + subsets[1][2], device).split(sizes)
    torch.cuda.empty_cache()
    rows, validation = [], {}
    for fold in (0, 1):
        print(f"Training official L2S on outer split {1-fold}", flush=True)
        path = args.work_dir / f"fold{fold}-l2s-official.pt"
        model, validation[fold] = fit(upstream, subsets[1-fold], contexts[1-fold], fold, device, path)
        for split, i in zip(SPLITS, (1-fold, fold), strict=True):
            rows.extend(diagnostics(model, contexts[i], subsets[i], fold, split, device))

    merged = merge_rows(old, rows)
    if not (args.work_dir / "diagnostics_before.csv").exists():
        (args.work_dir / "diagnostics_before.csv").write_bytes(csv_path.read_bytes())
        (args.work_dir / "run_before.json").write_bytes(run_path.read_bytes())
    old_run["official_l2s"] = {
        "url": URL, "revision": REVISION, "trainer_sha256": digest,
        "model": str(args.model), "input": "layer-13 input, last token of Q: {question}",
        "hidden_size": HIDDEN, "fit_mode": "pope", "epochs": 100, "steering_scale": 1,
        "inner_validation_ids_by_eval_fold": validation,
        "train_points_include_inner_validation": True,
    }
    old_run.pop("l2s_epochs", None)
    tmp = csv_path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(merged)
    tmp.replace(csv_path)
    run_path.write_text(json.dumps(old_run, indent=2) + "\n")
    print(f"Replaced {len(rows)} L2S rows; the other methods are unchanged.", flush=True)


if __name__ == "__main__":
    main()
