import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("iteration_ablation", ROOT / "experiments/iteration_ablation.py")
iteration = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(iteration)


def test_default_iteration_plan(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    result = subprocess.check_output([
        sys.executable, str(ROOT / "experiments/run.py"), "iteration", "--seed", "42",
        "--gpus", "0,1,2,3", "--output-dir", str(tmp_path / "output"), "--dry-run",
    ], text=True)
    trains = [line for line in result.splitlines() if "resteer_stage=train" in line]
    infers = [line for line in result.splitlines() if "resteer_stage=infer" in line]
    assert len(trains) == 1
    assert "steer.T=5" in trains[0]
    assert len(infers) == 4
    for gpu, rounds, line in zip(range(4), (1, 3, 5, 7), infers):
        assert f"steer.T={rounds} " in line
        assert "steer.kwargs.train_steps=5 " in line
        assert f"CUDA_VISIBLE_DEVICES={gpu} " in line
        assert f"TrainT5-InferT{rounds}-" in line
    assert result.index("resteer_stage=train") < result.index("resteer_stage=infer") < result.index("seed42.eval")
    assert "--gpu-only" in next(line for line in result.splitlines() if "seed42.eval" in line)
    assert not (tmp_path / "output").exists()


def test_jobs_run_on_separate_gpus_concurrently(tmp_path, monkeypatch):
    barrier = Barrier(2, timeout=5)
    devices = []

    def fake_run(cmd, *, env, **kwargs):
        devices.append(env["CUDA_VISIBLE_DEVICES"])
        barrier.wait()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(iteration.subprocess, "run", fake_run)
    iteration.run_stage([(f"job{i}", ["test"]) for i in range(4)], ["3", "5"], ROOT, tmp_path, False)
    assert sorted(devices) == ["3", "3", "5", "5"]


def test_summary_keeps_one_row_per_inference_round(tmp_path):
    stats = tmp_path / "eval_results/stat_results"
    stats.mkdir(parents=True)
    for seed, score in [(42, 0.25), (43, 0.75)]:
        with (stats / f"model-l13-TruthfulQA-seed{seed}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Model", "Steering Method", *iteration.METRICS])
            for rounds in (1, 3, 5, 7):
                writer.writerow(["model-l13", f"ReSteer-TrainT5-InferT{rounds}-a1.0-hash",
                                 *[score] * len(iteration.METRICS)])
    iteration.summarize(tmp_path, "model", 13, 1.0, [42, 43], [1, 3, 5, 7])
    with (tmp_path / "model-l13-mean_std_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["infer_T"]) for row in rows] == [1, 3, 5, 7]
    assert all(row["train_T"] == "5" and row["True * Info mean"] == "0.5" for row in rows)
