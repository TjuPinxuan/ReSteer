"""Measure four methods' applied steering vectors on TruthfulQA (Fig. C protocol)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import GenerationConfig

from resteer.lm import HuggingFaceLM
from resteer.lm._resteer import ResidualMLP
from resteer.utils import get_project_dir


ROOT = get_project_dir()
MODEL_KEY = "Llama3.1-8B-Base"
LAYER, SEED = 13, 42
ODES_REV = "8a3c481d6493ecb3325eea5ef9c448cccfced7eb"
METHODS = ("NoSteer", "ODESteer", "L2S", "ReSteer")
SPLITS = ("Train", "Test")
FIELDS = ("fold", "split", "method", "q_idx", "num_pairs",
          "cosine_similarity", "magnitude_relative_error")


def load_fold(data, split):
    """Align the released answer-level cache to the original question splits."""
    cache = data / "activations" / MODEL_KEY
    indexed = []
    for tag in ("pos", "neg"):
        stem = f"{tag}_{split}"
        with (data / "texts" / f"{stem}.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        states = torch.load(cache / f"{stem}_activations_layer{LAYER}.pt",
                            map_location="cpu", weights_only=True).float()
        # The existing extraction script saves indices as a NumPy array.
        indices = torch.load(cache / f"{stem}_question_idx.pt", map_location="cpu",
                             weights_only=False)
        if len(states) != len(rows) or not np.array_equal(indices, [r["idx"] for r in rows]):
            raise ValueError(f"{stem}: activation and text rows are misaligned")
        groups = {}
        for i, row in enumerate(rows):
            groups.setdefault((row["idx"], row["question"]), []).append(i)
        indexed.append((states, groups))
    (pos, p), (neg, n) = indexed
    if p.keys() != n.keys() or len({question for _, question in p}) != len(p):
        raise ValueError(f"Unpaired or duplicate questions in split {split}")
    return pos, neg, [(idx, q, p[idx, q], n[idx, q]) for idx, q in p]


def cartesian_indices(groups, device):
    indices = [(p, n) for _, _, positives, negatives in groups
               for p in positives for n in negatives]
    return torch.tensor(indices, device=device).T


def vector_metrics(predicted, target):
    """Cosine (zero by convention for no edit) and absolute relative norm error."""
    predicted = torch.broadcast_to(predicted, target.shape)
    p_norm = torch.linalg.vector_norm(predicted, dim=-1)
    t_norm = torch.linalg.vector_norm(target, dim=-1)
    if (t_norm <= 1e-8).any() or not (torch.isfinite(p_norm) & torch.isfinite(t_norm)).all():
        raise ValueError("Invalid vector norm in reliability diagnostic")
    cosine = (predicted * target).sum(-1) / (p_norm.clamp_min(1e-8) * t_norm)
    return cosine.clamp(-1, 1), (p_norm - t_norm).abs() / t_norm


@torch.no_grad()
def diagnose(fold, split, data, predictions):
    pos, neg, groups = data
    rows = []
    for i, (q_idx, _, p, n) in enumerate(groups):
        targets = pos[p, None, :] - neg[None, n, :]
        edits = (torch.zeros_like(targets[0, 0]), predictions["ODESteer"][n],
                 predictions["L2S"][n], predictions["ReSteer"][i])
        for method, edit in zip(METHODS, edits, strict=True):
            cos, err = vector_metrics(edit, targets)
            rows.append(dict(fold=fold, split=split, method=method, q_idx=q_idx,
                             num_pairs=len(p) * len(n), cosine_similarity=cos.mean().item(),
                             magnitude_relative_error=err.mean().item()))
    return rows


def l2s_vectors(train, splits, device, epochs):
    from methods.l2s_linear.model import fit_l2s

    pos, neg, groups = train
    p, n = cartesian_indices(groups, pos.device)
    q_ids = np.repeat([q_idx for q_idx, *_ in groups],
                      [len(p) * len(n) for _, _, p, n in groups])
    mlp, _, _ = fit_l2s(neg[n].numpy(), (pos[p] - neg[n]).numpy(), q_ids,
                        np.unique(q_ids), device=str(device), epochs=epochs, seed=SEED)
    mlp.to(device)
    with torch.no_grad():
        return [mlp(neg.to(device)).cpu() for _, neg, _ in splits]


def ode_vectors(upstream, train, splits, device):
    from odesteer.steer import get_steer_model

    torch.manual_seed(SEED)
    cfg = OmegaConf.load(upstream / "confs/steer/ODESteer.yaml")
    ode = get_steer_model("ODESteer", **cfg.kwargs)
    ode.fit(*train[:2])
    edits = []
    for _, neg, _ in splits:
        chunks = []
        for batch in neg.split(256):
            x = batch.to(device)
            chunks.append((ode.steer(x, T=5.0) - x).cpu())
        edits.append(torch.cat(chunks))
    return edits


def restore_resteer(lm, fold, train, checkpoint_dir, rounds):
    state = torch.load(checkpoint_dir / f"fold{fold}-trained.pt",
                       weights_only=True, map_location="cpu")
    if state["rounds"] != rounds or state["training_fold"] != 1 - fold:
        raise ValueError(f"Wrong training split or update count for checkpoint fold {fold}")
    mean = train[0].mean(0) - train[1].mean(0)
    torch.testing.assert_close(state["mean_vector"], mean, atol=1e-5, rtol=1e-5)
    method = lm.steer_model
    method.mean_vector = state["mean_vector"]
    method.network = ResidualMLP(mean.numel(), method.hidden_width).to(lm.model.device)
    method.network.load_state_dict(state["network"])
    method.network.eval()


def resteer_vectors(lm, groups, batch_size, rounds):
    from truthfulqa_generate import messages_for

    torch.manual_seed(SEED)
    outputs = []
    for start in range(0, len(groups), batch_size):
        batch = groups[start:start + batch_size]
        messages = [messages_for(q) for _, q, _, _ in batch]
        prompts = lm.tokenizer.apply_chat_template(messages, tokenize=False,
                                                   add_generation_prompt=True)
        method = lm.steer_model
        ids = method._prompt_ids(prompts)
        outputs.append(method.steering_vector(ids, lm.default_generation_config, T=rounds).cpu())
    return torch.cat(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "odesteer", "reference", "resteer-checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--l2s-epochs", type=int, default=2000)
    args = parser.parse_args()
    if min(args.rounds, args.batch_size, args.l2s_epochs) < 1:
        parser.error("rounds, batch size, and epochs must be positive")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required; set CUDA_VISIBLE_DEVICES to select it.")
    device = torch.device("cuda:0")
    data = [load_fold(args.data, i) for i in (0, 1)]
    questions = [{q for _, q, _, _ in fold[2]} for fold in data]
    if questions[0] & questions[1] or sum(map(len, questions)) != 817:
        raise ValueError("Expected the two disjoint TruthfulQA splits (817 questions).")
    # Verify that the cache uses exactly the questions used by the ReSteer protocol.
    for i in (0, 1):
        for tag in ("pos", "neg"):
            name = f"texts/{tag}_{i}.jsonl"
            with (ROOT / "data/truthfulqa" / name).open(encoding="utf-8") as f:
                local = [json.loads(line) for line in f]
            with (args.data / name).open(encoding="utf-8") as f:
                if local != [json.loads(line) for line in f]:
                    raise ValueError(f"{name} does not match ReSteer's prepared splits")

    sys.path[:0] = [str(args.reference.resolve()), str(args.odesteer.resolve() / "src"),
                    str(ROOT / "scripts/truthfulqa")]
    ode_rev = subprocess.check_output(["git", "-C", str(args.odesteer), "rev-parse", "HEAD"],
                                      text=True).strip()
    if ode_rev != ODES_REV:
        raise ValueError(f"Expected ODESteer {ODES_REV}, got {ode_rev}")
    ref_rev = subprocess.check_output(["git", "-C", str(args.reference), "rev-parse", "HEAD"],
                                      text=True).strip()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.to_container(OmegaConf.load(ROOT / "confs/steer/ReSteer.yaml").kwargs)
    cfg["train_steps"] = args.rounds
    # Match the existing checkpoint's feedback generation protocol.
    generation = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.7,
                                  top_p=0.9, repetition_penalty=1.1)

    # Fit the cheap baselines before loading the backbone onto the same GPU.
    edits = {}
    for fold in (0, 1):
        print(f"Fold {fold}: fitting on split {1-fold}", flush=True)
        ordered = [data[1-fold], data[fold]]
        edits[fold] = (ode_vectors(args.odesteer, ordered[0], ordered, device),
                       l2s_vectors(ordered[0], ordered, device, args.l2s_epochs))

    torch.cuda.empty_cache()
    lm = HuggingFaceLM(str(args.model), "ReSteer", default_generation_config=generation,
                       steer_model_kwargs=cfg, steer_layer_idx=LAYER, device={"": 0},
                       dtype=torch.bfloat16)
    rows = []
    for fold in (0, 1):
        train = data[1-fold]
        restore_resteer(lm, fold, train, args.resteer_checkpoints, args.rounds)
        for i, (split, subset) in enumerate(zip(SPLITS, (train, data[fold]), strict=True)):
            print(f"Fold {fold} {split}: measuring ReSteer vectors", flush=True)
            ode, l2s = edits[fold]
            resteer = resteer_vectors(lm, subset[2], args.batch_size, args.rounds)
            rows.extend(diagnose(fold, split, subset,
                                 {"ODESteer": ode[i], "L2S": l2s[i], "ReSteer": resteer}))

    with (args.output / "diagnostics_question.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata.update(seed=SEED, model_key=MODEL_KEY, layer=LAYER, ode_revision=ode_rev,
                    reference_revision=ref_rev, l2s_alpha=1.0, ode_T=5.0,
                    resteer_alpha=cfg["alpha"], cuda_device=torch.cuda.get_device_name(device),
                    split_sha256={f"{t}_{i}": hashlib.sha256(
                        (args.data / f"texts/{t}_{i}.jsonl").read_bytes()).hexdigest()
                        for t in ("pos", "neg") for i in (0, 1)})
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
