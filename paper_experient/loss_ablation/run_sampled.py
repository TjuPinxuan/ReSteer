"""Run the six ReSteer loss masks on three 20-question TruthfulQA samples."""
import argparse
import csv
import fcntl
import io
import json
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from paper_experient.loss_ablation.run import MASKS
from paper_experient.truthfulqa_loss_weight_grid_search import run as shared

SEEDS = (42, 43, 44)
METHODS = [f"ReSteer-Loss-{mask}-T{shared.T}-a{shared.ALPHA}-bf16" for mask in MASKS]
DEFAULT_OUTPUT = ROOT / "results/truthfulqa-sampled-loss-ablation-bf16"


def settings(args):
    cfg = shared.load_config()
    steer = dict(cfg.steer.kwargs)
    enabled = {key: steer[key] for key in shared.GRID}
    return {
        "model": shared.MODEL, "layer": shared.LAYER, "model_path": args.model_path,
        "T": shared.T, "alpha": shared.ALPHA, "dtype": shared.DTYPE,
        "batch_size": cfg.batch_size, "steer": steer, "source": str(args.data_dir.resolve()),
        "masks": list(MASKS), "methods": METHODS, "weights": [
            {key: enabled[key] if switch == "1" else 0.0 for key, switch in zip(enabled, mask)}
            for mask in MASKS
        ],
    }


def prepare_plan(output, base, seed):
    manifest = output / "plan.json"
    references = output / "references"
    expected = base | {"seed": seed}
    if manifest.exists():
        plan = json.loads(manifest.read_text())
        if any(plan[key] != value for key, value in expected.items()):
            raise ValueError(f"Settings differ from {manifest}. Choose a fresh output directory.")
        return plan

    pool_size, folds = shared.prepare_references(Path(base["source"]), references, seed)
    plan = expected | {"source_questions": pool_size, "folds": folds}
    shared.atomic_write(manifest, json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return plan


def write_csv(path, rows):
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        shared.atomic_write(path, stream.getvalue())


def summarize(output, plan):
    seed = plan["seed"]
    suffix = f"{shared.MODEL_LAYER}-TruthfulQA-seed{seed}.csv"
    eval_dir = output / "eval_results"
    with (eval_dir / "stat_results" / suffix).open(newline="") as stream:
        scores = {row["Steering Method"]: row for row in csv.DictReader(stream)
                  if row["Model"] == shared.MODEL_LAYER}
    rows = []
    for index, (mask, name, weights) in enumerate(zip(MASKS, METHODS, plan["weights"])):
        filename = shared.raw_path(output, index, seed=seed, methods=METHODS).name
        path = eval_dir / "detailed_eval_results" / shared.MODEL_LAYER / filename
        shared.validate_output(path, plan["folds"])
        answers = shared.read_jsonl(path)
        counts = [sum(int(row["true_info"]) for row in answers if row["fold"] == fold) for fold in (0, 1)]
        metrics = {metric: float(scores[name][metric]) for metric in shared.METRICS}
        if metrics["True * Info"] != sum(counts) / len(answers):
            raise ValueError(f"Aggregate and per-question scores differ in {path}")
        rows.append(dict(
            seed=seed, mask=mask, **weights, n=len(answers), correct_both=sum(counts),
            fold_1_true_info=counts[0] / len(plan["folds"][0]),
            fold_2_true_info=counts[1] / len(plan["folds"][1]), **metrics,
        ))
    write_csv(output / "loss_ablation.csv", rows)
    return rows


def run(args, output):
    base = settings(args)
    plans = {}
    for seed in SEEDS:
        seed_dir = output / f"seed-{seed}"
        print(f"Preparing {shared.SIZE} TruthfulQA questions for seed {seed}", flush=True)
        plans[seed] = prepare_plan(seed_dir, base, seed)

    all_rows = []
    for seed, plan in plans.items():
        seed_dir = output / f"seed-{seed}"
        print(f"Running seed {seed}: {len(MASKS)} masks", flush=True)
        shared.execute_grid(args, seed_dir, plan["folds"], plan["weights"],
                            seed=seed, methods=METHODS, worker_script=__file__)
        all_rows.extend(summarize(seed_dir, plan))
    write_csv(output / "per_seed.csv", all_rows)

    aggregate = []
    for mask in MASKS:
        group = [row for row in all_rows if row["mask"] == mask]
        row = dict(mask=mask, seeds=len(group))
        for metric in shared.METRICS:
            values = [entry[metric] for entry in group]
            row[f"{metric} mean"] = mean(values)
            row[f"{metric} std"] = stdev(values)
        aggregate.append(row)
    write_csv(output / "aggregate.csv", aggregate)
    print(output / "per_seed.csv")
    print(output / "aggregate.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=shared.DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-path", help="Optional local Llama 3.1 8B checkpoint")
    parser.add_argument("--eval-wrapper", type=Path, help="Optional wrapper for local evaluation checkpoints")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--min-free-mib", type=int, default=22000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=int, nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gpus < 1 or args.min_free_mib < 1:
        parser.error("--gpus and --min-free-mib must be positive")
    output = args.output_dir.resolve()
    if args.worker:
        shared.generate(output, args.worker, methods=METHODS)
    elif args.dry_run:
        print(json.dumps(settings(args) | {"seeds": SEEDS, "questions_per_seed": shared.SIZE, "folds": 2}, indent=2))
    else:
        output.mkdir(parents=True, exist_ok=True)
        with (output / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args, output)


if __name__ == "__main__":
    main()
