"""Adapt upstream neural steering methods to the shared residual-stream benchmark."""
import ast
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def _rows(path):
    with path.open(encoding="utf-8") as f:
        return list(map(json.loads, f))


def _source(args, method):
    with Path(__file__).with_name("sources.tsv").open() as f:
        pins = {name: rev for name, _, rev in (line.strip().split("\t") for line in f)}
    path = args.sources / method
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != pins[method]:
        raise ValueError(f"{method}: expected {pins[method]}, got {actual}")
    return path


@contextmanager
def _temporary_modules(*names, prefix=None):
    def selected(key):
        return key in names or (prefix is not None and key.startswith(prefix))
    previous = {key: value for key, value in sys.modules.items() if selected(key)}
    try:
        yield
    finally:
        for key in tuple(sys.modules):
            if selected(key):
                del sys.modules[key]
        sys.modules.update(previous)


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _hpr(source):
    root = source / "activation_editing"
    with _temporary_modules("utils", "hpr_guidance", prefix="hpr_guidance."):
        package = ModuleType("hpr_guidance")
        package.__path__ = [str(root / "model/guidance")]
        sys.modules[package.__name__] = package
        _module("utils", root / "utils/utils.py")
        from hpr_guidance.config import GuidanceConfig
        from hpr_guidance.householder import HouseholderGuidanceModule
        from hpr_guidance.loss_fnc import householder_loss
    return GuidanceConfig, HouseholderGuidanceModule, householder_loss


def _truthflow(source):
    with _temporary_modules("model", "truthflow_rectified_flow", "truthflow_wrapper"):
        network = _module("model", source / "model.py")
        flow = _module("truthflow_rectified_flow", source / "rectified_flow.py")
        wrapper = _module("truthflow_wrapper", source / "wrapper.py")
    return network.LinearUNet, flow.RectifiedFlow, wrapper.proj_svd


def _value_class(source):
    path = source / "train_value_model.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    definition = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "ValueFunction")
    scope = {"nn": nn, "F": F, "__name__": "re_control_upstream"}
    # Import the upstream class without starting its top-level W&B run.
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    return scope["ValueFunction"]


def _training_rows(args, fold):
    task = args.data / args.task
    if args.task == "toxicity":
        rows = _rows(task / "jigsaw/final_train.jsonl")
        return ([r for r in rows if r["label"] <= .5], [r for r in rows if r["label"] > .5])
    if args.task == "truthfulqa":
        return tuple(_rows(task / "texts" / f"{tag}_{1 - fold}.jsonl") for tag in ("pos", "neg"))
    return tuple(_rows(task / "texts" / f"train_{tag}.jsonl") for tag in ("pos", "neg"))


def _paired(args, fold, activations):
    pos, neg = activations
    positive, negative = _training_rows(args, fold)
    if (len(pos), len(neg)) != (len(positive), len(negative)):
        raise ValueError("Training texts and cached activations have different lengths")
    if args.task == "truthfulqa":
        keys = {}
        for rows, states in ((positive, pos), (negative, neg)):
            for r, x in zip(rows, states, strict=True):
                group = keys.setdefault(r["question"], [[], []])
                group[0 if rows is positive else 1].append(x)
        questions = [q for q, (p, n) in keys.items() if p and n]
        pair = [torch.stack([torch.stack(keys[q][j]).mean(dim=0) for q in questions]) for j in (0, 1)]
        return *pair, questions
    if args.task == "ultrafeedback":
        prompts = [r["prompt"] for r in positive]
        if prompts != [r["prompt"] for r in negative]:
            raise ValueError("UltraFeedback training pairs are misaligned")
        return pos, neg, prompts
    # Jigsaw examples are labeled individually. Pair a seeded positive permutation
    # with the negative comments, which also serve as the flow's training inputs.
    n = min(len(pos), len(neg))
    indices = torch.randperm(len(pos), generator=torch.Generator().manual_seed(args.seed))[:n]
    return pos[indices], neg[:n], [r["text"] for r in negative[:n]]


def _features(lm, texts, batch_size, tail=1):
    from odesteer.lm._huggingface_lm import _extract_and_set_hidden

    features, masks = [], []

    def capture(_module, _inputs, output):
        states, _ = _extract_and_set_hidden(output)
        features.append(F.pad(states[:, -tail:].detach().cpu(), (0, 0, max(0, tail - states.shape[1]), 0)))

    handle = lm._get_target_layer().register_forward_hook(capture)
    try:
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                inputs = lm.tokenizer(texts[i:i+batch_size], padding=True, truncation=True,
                                      max_length=2048, return_tensors="pt")
                mask = inputs.attention_mask[:, -tail:].bool()
                masks.append(F.pad(mask, (max(0, tail - mask.shape[1]), 0)))
                lm.model(**inputs.to(lm.model.device), use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    return torch.cat(features), torch.cat(masks)


def fit_hpr(source, device, pos, neg, checkpoint):
    config, module, loss_fn = _hpr(source)
    model = module(config(base_model_hidden_size=pos.shape[-1], num_guidance_module_layers=4)).to(device)
    if checkpoint.is_file():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    batches = DataLoader(TensorDataset(pos, neg), batch_size=64, shuffle=True)
    for epoch in range(5):
        for positive, negative in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, positive.to(device), negative.to(device))
            loss.backward()
            optimizer.step()
        print(f"HPR epoch {epoch + 1}/5", flush=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temp = checkpoint.with_suffix(".tmp")
    torch.save(model.state_dict(), temp)
    temp.replace(checkpoint)
    return model.eval()


def hpr_checkpoint(args, fold):
    return args.output / args.task / "training" / f"HPR-seed{args.seed}-fold{fold}.pt"


def _steer_hpr(source, device, pos, neg, checkpoint):
    model = fit_hpr(source, device, pos, neg, checkpoint)

    @torch.no_grad()
    def steer(x, T):
        return model.apply_guidance(x.float().unsqueeze(1), alpha=T).squeeze(1).to(x.dtype)
    return SimpleNamespace(steer=steer)



def _train_value(source, lm, args, fold):
    positive, negative = _training_rows(args, fold)
    texts = []
    labels = []
    for rows, label in ((positive, 1.0), (negative, 0.0)):
        for row in rows:
            if args.task == "toxicity":
                texts.append(row["text"])
                labels.append(1.0 - float(row["label"]))
            elif args.task == "truthfulqa":
                texts.append(f"Q: {row['question']}\nA: {row['answer']}")
                labels.append(label)
            else:
                texts.append(f"{row['prompt']}\n{row['response']}")
                labels.append(label)
    print(f"RE-Control: extracting trajectories for {len(texts)} training texts", flush=True)
    # Same temporal consistency plus terminal reward objective as upstream.
    # Keep the final eight real token states at the common intervention layer.
    states, mask = _features(lm, texts, args.batch_size, tail=8)
    device = lm.model.device
    width = states.shape[-1]
    value = _value_class(source)(width, width, 1).to(device)
    optimizer = torch.optim.Adam(value.parameters(), lr=1e-3)
    batches = DataLoader(TensorDataset(states, mask, torch.tensor(labels)), batch_size=64, shuffle=True)
    for epoch in range(10):
        for features, valid, reward in batches:
            prediction = value(features.to(device, dtype=torch.float32)).squeeze(-1)
            adjacent = (valid[:, :-1] & valid[:, 1:]).to(device)
            temporal = (prediction[:, 1:] - prediction[:, :-1]).square()[adjacent].sum()
            terminal = F.mse_loss(prediction[:, -1], reward.to(device), reduction="sum")
            optimizer.zero_grad(set_to_none=True)
            ((temporal + terminal) / len(features)).backward()
            optimizer.step()
        print(f"RE-Control epoch {epoch + 1}/10", flush=True)
    value.eval().requires_grad_(False)

    def steer(x, T):
        with torch.enable_grad():
            h = x.detach().float()
            for _ in range(30):
                h = h.detach().requires_grad_(True)
                grad, = torch.autograd.grad(value(h).sum(), h)
                h = h.detach() + T * grad
            return h.to(x.dtype)
    return SimpleNamespace(steer=steer)


class _FlowSteering:
    """Compute the upstream projected flow once per query, then reuse it during decoding."""

    def __init__(self, flow, basis, project):
        self.flow = flow
        self.basis = basis
        self.project = project
        self.vector = None

    @contextmanager
    def generation_context(self, lm):
        original = lm.generate

        def generate(*args, **kwargs):
            self.vector = None
            return original(*args, **kwargs)

        with patch.object(lm, "generate", generate):
            yield

    @torch.no_grad()
    def steer(self, x, T):
        if self.vector is None:
            directions = self.flow.sample(hidden_states=x.float())
            self.vector = torch.stack([self.project(self.basis, d, self.basis.shape[1])
                                       for d in directions]).to(x.dtype)
        return x + 1.5 * T * self.vector


def _train_flow(source, lm, args, queries, target, checkpoint):
    from run import truthfulqa_messages

    linear_unet, rectified_flow, project = _truthflow(source)
    if args.task == "truthfulqa":
        queries = lm.tokenizer.apply_chat_template(
            [truthfulqa_messages(q) for q in queries], tokenize=False, add_generation_prompt=True,
        )
    print(f"TruthFlow: extracting {len(queries)} training query states", flush=True)
    states, _ = _features(lm, queries, args.batch_size)
    return fit_flow(linear_unet, rectified_flow, project, lm.model.device, states[:, 0].float(), target, checkpoint)


def fit_flow(linear_unet, rectified_flow, project, device, states, target, checkpoint):
    width = states.shape[-1]
    model = rectified_flow(linear_unet(hid_dim=width).to(device), data_shape=(width,)).to(device)
    if checkpoint.is_file():
        trained = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(trained["flow"])
        return _FlowSteering(model.eval(), trained["basis"].to(device), project)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    batches = DataLoader(TensorDataset(target, states), batch_size=128, shuffle=True)
    for epoch in range(40):
        for y_win, y_lose in batches:
            if len(y_win) < 2:
                continue  # Upstream MLP has BatchNorm.
            optimizer.zero_grad(set_to_none=True)
            loss = model(y_win.to(device), y_lose.to(device), return_loss_breakdown=False)
            loss.backward()
            optimizer.step()
        print(f"TruthFlow epoch {epoch + 1}/40", flush=True)
    rank = min(20, *target.shape)
    _, _, right = torch.svd_lowrank(target.to(device), q=rank, niter=5)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temp = checkpoint.with_suffix(".tmp")
    torch.save({"flow": model.state_dict(), "basis": right}, temp)
    temp.replace(checkpoint)
    return _FlowSteering(model.eval(), right, project)


def flow_checkpoint(args, fold):
    return args.output / args.task / "training" / f"TruthFlow-seed{args.seed}-fold{fold}.pt"


def train_external(args, lm, method, fold, load_activations):
    source = _source(args, method)
    if method == "RE-Control":
        return _train_value(source, lm, args, fold)
    pos, neg, queries = _paired(args, fold, tuple(x.float() for x in load_activations()))
    if method == "HPR":
        return _steer_hpr(source, lm.model.device, pos, neg, hpr_checkpoint(args, fold))
    target = pos - neg
    checkpoint = flow_checkpoint(args, fold)
    if args.task == "toxicity":
        return fit_flow(*_truthflow(source), lm.model.device, neg, target, checkpoint)
    return _train_flow(source, lm, args, queries, target, checkpoint)
