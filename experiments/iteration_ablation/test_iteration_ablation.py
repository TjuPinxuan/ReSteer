"""Offline checks for the matched-round experiment wiring."""
from types import SimpleNamespace

import pandas as pd
import pytest

import run_truthfulqa as runner


@pytest.mark.parametrize("rounds", runner.ROUNDS)
def test_generate_matches_train_and_inference_rounds(rounds, tmp_path, monkeypatch):
    seen = []

    def fake_model(*args, steer_model_kwargs, **kwargs):
        seen.append(("train", steer_model_kwargs["train_steps"]))
        return SimpleNamespace()

    def fake_batch_chat(model, messages, T, batch_size):
        seen.append(("infer", T))
        return ["response"] * len(messages)

    monkeypatch.setattr(runner, "HuggingFaceLM", fake_model)
    monkeypatch.setattr(runner, "batch_chat", fake_batch_chat)
    monkeypatch.setattr(runner, "fit_or_restore", lambda *args: None)
    monkeypatch.setattr(runner, "fold_rng", lambda: {})
    monkeypatch.setattr(runner, "release_gpu", lambda: None)
    monkeypatch.setattr(runner, "load_tqa_gen_questions", lambda fold: [f"Question {fold}"])
    runner.generate(tmp_path, tmp_path, rounds)
    assert seen == [("train", rounds), ("infer", rounds)] * 2


def test_summary_includes_pending_groups(tmp_path):
    questions = [f"Q{i}" for i in range(817)]
    group = tmp_path / "T3"
    group.mkdir()
    pd.DataFrame({"prompt": questions, "true": [1] * 817, "info": [0] * 817}).to_json(
        group / "scored.jsonl", lines=True, orient="records",
    )
    runner.summarize(tmp_path, questions)
    report = pd.read_csv(tmp_path / "summary.csv")
    assert report.T_train.tolist() == list(runner.ROUNDS)
    assert report.T_train.equals(report.T_test)
    assert report.status.tolist() == ["pending", "complete", "pending", "pending", "pending"]
    assert report.loc[1, "true_info"] == 0
