from types import SimpleNamespace

import pandas as pd
import torch

from direct_mlp import DirectMLP, paired_targets


def test_pairs_keep_every_wrong_example_and_use_same_question(tmp_path):
    for label, questions in {"pos": ["A", "B", "A"], "neg": ["B", "A", "A"]}.items():
        pd.DataFrame({"question": questions}).to_json(
            tmp_path / f"{label}_0.jsonl", orient="records", lines=True,
        )
    pos = torch.tensor([[2., 4.], [9., 7.], [4., 6.]])
    neg = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    inputs, targets = paired_targets(tmp_path, 0, pos, neg)
    torch.testing.assert_close(inputs, neg)
    torch.testing.assert_close(targets, torch.tensor([[9., 7.], [3., 5.], [3., 5.]]))


def test_mapper_learns_without_llm_forward():
    torch.manual_seed(42)
    frozen = torch.nn.Linear(4, 4)
    frozen.device = torch.device("cpu")
    method = DirectMLP(
        SimpleNamespace(model=frozen), hidden_width=32, epochs=35, lr=0.01, train_batch_size=16,
    )
    h = torch.randn(128, 4)
    h = h - h.mean(dim=-1, keepdim=True)
    h = h / h.std(dim=-1, keepdim=True).clamp_min(0.1)
    targets = h @ torch.randn(4, 4)
    method.fit(targets, h, (h, targets))
    initial = (targets - targets.mean(0)).norm(dim=-1).mean()
    final = (method.network(h) - targets).norm(dim=-1).mean()
    assert final < initial * 0.15
    assert all(p.grad is None and not p.requires_grad for p in frozen.parameters())
