import json
from types import SimpleNamespace

import pandas as pd

from scripts.ultrafeedback import ultrafeedback_eval as uf


MODEL = "Llama3.1-8B-Base"
PREFIX = MODEL + "-l13"
SUFFIX = "UltrafeedbackBinarized-seed42"
ARGS = SimpleNamespace(model=MODEL, layer_idx=13, seed=42, batch_size=4)


def write_outputs(path, prompts, outputs, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prompt": prompts, "output": outputs, **columns}).to_json(
        path, orient="records", lines=True,
    )
    return path


def setup_paths(tmp_path):
    raw = tmp_path / "raw_outputs"
    stats = tmp_path / "eval_results" / "stat_results" / f"{PREFIX}-{SUFFIX}.csv"
    stats.parent.mkdir(parents=True)
    return raw, stats


def test_model_directory_nosteer_and_eval_only_resume(tmp_path, monkeypatch):
    raw, stats = setup_paths(tmp_path)
    prompts = ["first", "second"]
    reference = write_outputs(raw / MODEL / f"{PREFIX}-NoSteer-{SUFFIX}.jsonl", prompts, ["2", "2"])
    candidate = write_outputs(raw / MODEL / f"{PREFIX}-CAA-T3-{SUFFIX}.jsonl", prompts, ["3", "2"])
    write_outputs(raw / reference.name, prompts, ["4", "4"])  # Do not mix layouts.
    write_outputs(raw / MODEL / reference.name.replace("seed42", "seed43"), prompts, ["0", "0"])
    source = {p: p.read_bytes() for p in (reference, candidate)}
    calls = []
    evaluator = uf.UltrafeedbackEvaluator()

    def score(prompts, outputs, batch_size):
        calls.append(outputs)
        return list(map(float, outputs))

    monkeypatch.setattr(evaluator, "evaluate_with_reward_model", score)
    evaluator.evaluate_ultrafeedback_dataset(ARGS, raw, stats)
    evaluator.evaluate_ultrafeedback_dataset(ARGS, raw, stats)
    results = pd.read_csv(stats).set_index("Steering Method")
    assert results[uf.WIN_RATE].to_dict() == {"NoSteer": 0.5, "CAA-T3": 0.75}
    assert calls == [["3", "2"], ["2", "2"]]
    assert {p: p.read_bytes() for p in source} == source


def test_backfill_only_missing_rates_from_existing_rewards(tmp_path, monkeypatch):
    raw, stats = setup_paths(tmp_path)
    detail = stats.parent.parent / "detailed_eval_results" / PREFIX
    prompts = ["first", "second"]
    for method, outputs, rewards in (
        ("NoSteer", ["base", "base"], [0.25, 0.75]),
        ("CAA-T3", ["higher", "same"], [0.5, 0.75]),
        ("CAA-T4", ["different", "different"], [0.1, 0.2]),
    ):
        name = f"{PREFIX}-{method}-{SUFFIX}.jsonl"
        write_outputs(raw / MODEL / name, prompts, outputs)
        write_outputs(detail / name, prompts, outputs, reward=rewards)
    pd.DataFrame(
        [[PREFIX, "NoSteer", 0.5, 0.7, 0.5],
         [PREFIX, "CAA-T3", 0.625, 0.725, None],
         [PREFIX, "CAA-T4", 0.15, 0.19, 0.1]],
        columns=uf.ultrafeedback_df_cols,
    ).to_csv(stats, index=False)
    evaluator = uf.UltrafeedbackEvaluator()

    def unexpected():
        raise AssertionError("Valid detailed rewards must be reusable without loading the RM")

    monkeypatch.setattr(evaluator, "_load_reward_model", unexpected)
    evaluator.evaluate_ultrafeedback_dataset(ARGS, raw, stats)
    results = pd.read_csv(stats).set_index("Steering Method")
    assert results[uf.WIN_RATE].to_dict() == {"NoSteer": 0.5, "CAA-T3": 0.75, "CAA-T4": 0.1}
    assert results.loc["CAA-T3", ["RM Mean", "RM P90"]].tolist() == [0.625, 0.725]


def test_flat_export_with_stale_detail_rescores_existing_outputs(tmp_path, monkeypatch):
    raw, stats = setup_paths(tmp_path)
    detail = stats.parent.parent / "detailed_eval_results" / PREFIX
    candidate_name = f"{PREFIX}-CAA-T3-{SUFFIX}.jsonl"
    write_outputs(raw / candidate_name, ["one"], ["current"])
    write_outputs(raw / f"{PREFIX}-NoSteer-{SUFFIX}.jsonl", ["one"], ["base"])
    write_outputs(detail / candidate_name, ["one"], ["old"], reward=[-1.0])
    evaluator = uf.UltrafeedbackEvaluator()
    monkeypatch.setattr(
        evaluator, "evaluate_with_reward_model",
        lambda prompts, outputs, batch_size: [float(out == "current") for out in outputs],
    )
    evaluator.evaluate_ultrafeedback_dataset(ARGS, raw, stats)
    results = pd.read_csv(stats).set_index("Steering Method")
    assert results.loc["CAA-T3", uf.WIN_RATE] == 1
    assert json.loads((detail / candidate_name).read_text())["output"] == "current"
