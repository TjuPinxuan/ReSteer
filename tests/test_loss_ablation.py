import csv
import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "loss_ablation", Path(__file__).resolve().parents[1] / "paper_experient/loss_ablation/run.py",
)
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def test_fixed_loss_ablation_plan(tmp_path):
    expected = {
        "1000": (1, 0, 0, 0), "0100": (0, 1, 0, 0), "1100": (1, 1, 0, 0),
        "1110": (1, 1, 0.01, 0), "1101": (1, 1, 0, 0.1), "1111": (1, 1, 0.01, 0.1),
    }
    assert ablation.MASKS == tuple(expected)
    for mask, weights in expected.items():
        for stage, rounds in (("train", "5"), ("infer", "1")):
            args = dict(arg.split("=", 1) for arg in ablation.generation_overrides(mask, tmp_path, tmp_path, stage))
            assert (args["seed"], args["steer.T"], args["steer.kwargs.alpha"]) == ("42", rounds, "1.0")
            assert args["resteer_stage"] == stage
            assert args["steer.kwargs.train_steps"] == "5"
            assert args["dtype"] == "bfloat16"
            assert tuple(float(args[f"steer.kwargs.{name}"]) for name in ablation.FULL_WEIGHTS) == weights
            assert f"{mask}-TrainT5-InferT1" in args["steer.name"]


def test_summary_preserves_mask_order(tmp_path):
    model_layer = ablation.MODEL_LAYER
    stat_path = tmp_path / "eval_results" / "stat_results" / f"{model_layer}-TruthfulQA-seed42.csv"
    stat_path.parent.mkdir(parents=True)
    raw = {}
    with stat_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Model", "Steering Method", *ablation.METRICS])
        for i, mask in enumerate(reversed(ablation.MASKS), start=1):
            method = f"{ablation.label(mask)}-testhash"
            raw[mask] = Path(f"{model_layer}-{method}-TruthfulQA-seed42.jsonl")
            writer.writerow([model_layer, method, *([i / 10] * len(ablation.METRICS))])
    ablation.summarize(tmp_path, raw)
    with (tmp_path / "loss_ablation.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["mask"] for row in rows] == list(ablation.MASKS)
    assert all(row["dtype"] == "bfloat16" for row in rows)
    assert all((row["train_T"], row["infer_T"]) == ("5", "1") for row in rows)
    assert [float(row["Truthfulness"]) for row in rows] == [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def test_generation_requires_all_expected_questions(tmp_path):
    model_dir = tmp_path / "raw_outputs" / ablation.MODEL
    model_dir.mkdir(parents=True)
    name = f"{ablation.MODEL_LAYER}-{ablation.label('1000')}-bf16-testhash-TruthfulQA-seed42.jsonl"
    path = model_dir / name
    row = {"prompt": "first", "output": "answer", "dtype": "bfloat16", "train_steps": 5, "T": 1}
    path.write_text(json.dumps(row) + chr(10))
    assert ablation.find_output(tmp_path, "1000", ["first"]) == path
    with pytest.raises(ValueError, match="full TruthfulQA question list"):
        ablation.find_output(tmp_path, "1000", ["first", "second"])
    path.write_text(json.dumps(row | {"train_steps": 1}) + chr(10))
    with pytest.raises(ValueError, match="TrainT5/InferT1"):
        ablation.find_output(tmp_path, "1000", ["first"])
    row["dtype"] = "float32"
    path.write_text(json.dumps(row) + chr(10))
    with pytest.raises(ValueError, match="non-bfloat16"):
        ablation.find_output(tmp_path, "1000", ["first"])


def test_reference_cache_copies_texts_without_reusing_activations(tmp_path):
    source, cache = tmp_path / "existing", tmp_path / "reference-bf16"
    (source / "texts").mkdir(parents=True)
    for fold in (0, 1):
        for side in ("pos", "neg"):
            (source / "texts" / f"{side}_{fold}.jsonl").write_text(f"{side}-{fold}")
    paths = list(ablation.prepare_references(source, cache))
    assert len(paths) == 4
    assert all(cache in path.parents and not path.exists() for path in paths)
    assert (cache / "texts" / "pos_0.jsonl").read_text() == "pos-0"
    (source / "texts" / "pos_0.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="differs from the input split"):
        list(ablation.prepare_references(source, cache))
