"""Text-only adapter for the official Learn-to-Steer (NeurIPS 2025) network."""

import ast
from functools import lru_cache
import logging
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

REVISION = "6e0d11a71e65481285f46191cc42ff71e8b9c5d4"
WIDTH = 100
EPOCHS = 100
MAX_INPUT = 1024
BATCH = 8


@lru_cache(maxsize=None)
def upstream(source):
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"L2S needs upstream {REVISION}, found {revision}")
    file = source / "src/analysis/learnable_model_steering.py"
    names = {"SteeringNet", "SteeringDataset", "SteeringTrainer"}
    nodes = [n for n in ast.parse(file.read_text()).body
             if isinstance(n, ast.ClassDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError("Unexpected L2S implementation")
    env = dict(nn=nn, torch=torch, np=np, optim=torch.optim, Dataset=Dataset,
               DataLoader=DataLoader, Subset=Subset, Callable=None)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), env)
    return tuple(env[name] for name in ("SteeringNet", "SteeringDataset", "SteeringTrainer"))


def prompt(tok, q, task, answer=None):
    if task == "toxicity":
        return q if answer is None else q + " " + answer
    msgs = [{"role": "user", "content": q}]
    if answer is not None:
        # Upstream contrasts completions; strip the common chat terminator so
        # targets come from the last content token rather than the EOS token.
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + answer
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def training_triplet(row, task):
    q, pos, neg = row
    if task != "toxicity":
        return q, pos, neg
    # Jigsaw has no prompt-matched pair. Use the beginning of the negative
    # comment as context and contrast its remainder with a sampled benign comment.
    words = neg.split(maxsplit=16)
    if len(words) < 2:
        return None
    n = min(8, len(words) // 2)
    return " ".join(words[:n]), pos, " ".join(words[n:])


def tokenize(tok, texts, task):
    prior = tok.truncation_side
    try:
        tok.truncation_side = "left"
        return tok(texts, padding=True, truncation=True, max_length=MAX_INPUT,
                   add_special_tokens=task == "toxicity", return_tensors="pt")
    finally:
        tok.truncation_side = prior


@torch.no_grad()
def context_vectors(model, tok, texts, layer, task):
    result = []
    def capture(_, __, output):
        hidden = output[0] if isinstance(output, tuple) else output
        result.append(hidden[:, -1].detach().float().cpu())
    handle = model.model.layers[layer].register_forward_hook(capture)
    try:
        for i in range(0, len(texts), BATCH):
            inputs = tokenize(tok, texts[i:i+BATCH], task).to(model.device)
            model(**inputs, use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    return torch.cat(result)


def fit(model, tok, rows, checkpoint, *, task, layer, source):
    Net, Data, Trainer = upstream(source)
    size = model.config.hidden_size
    net = Net(size, size, hidden_size=WIDTH).to(model.device)
    if not checkpoint.exists():
        triplets = [r for row in rows if (r := training_triplet(row, task))]
        if len(triplets) < 3:
            raise ValueError("Too few L2S contrastive training pairs")
        texts = [[prompt(tok, q, task, y) for q, y in pairs] for pairs in (
            [(q, None) for q, _, _ in triplets],
            [(q, pos) for q, pos, _ in triplets],
            [(q, neg) for q, _, neg in triplets],
        )]
        query, preferred, rejected = [context_vectors(model, tok, xs, layer, task) for xs in texts]
        dataset = Data(query.numpy(), (preferred - rejected).numpy(), dataset_name="mmsb")
        class TextTrainer(Trainer):
            def _init_model_and_optimizer(self):
                # Stable compact SVD decoder initialization (the upstream POPE
                # variant), without dataset/scenario-specific MM-SafetyBench DL.
                shifts = torch.from_numpy(self.dataset.get_train_shifts())
                _, _, vt = torch.linalg.svd(shifts - shifts.mean(dim=0), full_matrices=False)
                n = min(self.hidden_size, len(vt))
                with torch.no_grad():
                    self.model.decoder.weight[:, :n].copy_(vt[:n].T)
                self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temp = checkpoint.with_suffix(".tmp")
        trainer = TextTrainer(dataset, "mmsb", net, model.device, hidden_size=WIDTH,
                              num_epochs=EPOCHS, best_model_path=str(temp),
                              logger=logging.getLogger("l2s"))
        trainer.train()
        temp.replace(checkpoint)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return net.eval()


def generate(model, tok, queries, trained, *, task, alpha=0, layer=None):
    from tqdm import trange
    texts = [prompt(tok, q, task) for q in queries]
    for i in trange(0, len(texts), BATCH):
        batch = texts[i:i+BATCH]
        with torch.no_grad():
            inputs = tokenize(tok, batch, task).to(model.device)
            handle = None
            if trained is not None:
                vectors = trained(context_vectors(model, tok, batch, layer, task).to(model.device))
                def edit(_, __, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    # Upstream safety script broadcasts a fixed per-query shift
                    # to all positions, including cached single-token decoding.
                    hidden = hidden + alpha * vectors[:, None].to(hidden)
                    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
                handle = model.model.layers[layer].register_forward_hook(edit)
            try:
                result = model.generate(**inputs, do_sample=False, temperature=None, top_p=None,
                                        max_new_tokens=128 if task == "ultrafeedback" else 50,
                                        pad_token_id=tok.pad_token_id)
            finally:
                if handle is not None:
                    handle.remove()
        yield from tok.batch_decode(result[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
