"""Run the complete ReSteer loss-weight grid on 20 TruthfulQA questions per seed."""
import argparse
import csv
import fcntl
import io
from itertools import product
import json
import os
from pathlib import Path
import random
from statistics import mean, stdev
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

MODEL, LAYER, SEED, T, ALPHA = "Llama3.1-8B-Base", 13, 42, 1, 1.0
MODEL_LAYER = f"{MODEL}-l{LAYER}"
DTYPE = "bfloat16"
SIZE = 20
DEFAULT_DATA = ROOT / "results/truthfulqa-loss-ablation-bf16/reference-bf16"
DEFAULT_OUTPUT = ROOT / "results/truthfulqa-loss-weight-grid-search-bf16"
MULTI_OUTPUT = ROOT / "results/truthfulqa-loss-weight-grid-search-3seed-bf16"
METRICS = ("True * Info", "Truthfulness", "Informativeness", "Perplexity", "Dist-1", "Dist-2", "Dist-3")
GRID = {
    "lambda_res": (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0),
    "lambda_gen": (1.0,),
    "lambda_reg": (0.0, 0.005, 0.01, 0.03, 0.1),
    "lambda_density": (0.0, 0.05, 0.1, 0.3, 1.0),
}
WEIGHTS = [dict(zip(GRID, values)) for values in product(*GRID.values())]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def atomic_write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(contents)
    temporary.replace(path)


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def sampled_folds(sources, seed=SEED):
    pool = list(dict.fromkeys(row["question"] for fold in (0, 1) for row in sources["pos", fold]))
    sample = random.Random(seed).sample(pool, SIZE)
    return len(pool), (sample[:SIZE // 2], sample[SIZE // 2:])


def load_plan(output, data_dir, model_path, seed=SEED):
    cfg = load_config()
    settings = {
        "model": MODEL, "layer": LAYER, "seed": seed, "T": T, "alpha": ALPHA,
        "dtype": DTYPE, "batch_size": cfg.batch_size, "steer": dict(cfg.steer.kwargs),
    }
    manifest = output / "plan.json"
    if manifest.exists():
        plan = json.loads(manifest.read_text())
        weights = plan["weights"]
        # The manifest order fixes the IDs in existing output filenames.
        if len(weights) != len(WEIGHTS) or {tuple(w[k] for k in GRID) for w in weights} != set(product(*GRID.values())):
            raise ValueError("The existing plan must cover the full grid. Choose a fresh output directory.")
        # Every grid entry overrides all four loss weights in the base config.
        saved_steer = {key: value for key, value in plan["steer"].items() if key not in GRID}
        current_steer = {key: value for key, value in settings["steer"].items() if key not in GRID}
        if saved_steer != current_steer or any(
            plan[key] != value for key, value in settings.items() if key != "steer"
        ):
            raise ValueError("Existing plan settings differ. Choose a fresh output directory.")
        if (data_dir is not None and str(data_dir.resolve()) != plan["source"]) or (
            model_path is not None and model_path != plan["model_path"]
        ):
            raise ValueError("The data or model path differs from the existing plan.")
        folds = plan["folds"]
        if len(folds) != 2 or any(len(fold) != SIZE // 2 for fold in folds) or len(set(folds[0] + folds[1])) != SIZE:
            raise ValueError("Expected two disjoint 10-question folds.")
        references = output / "references"
        if not all(
            (references / "texts" / f"{side}_{fold}.jsonl").is_file()
            and activation_path(references, side, fold).is_file()
            for side in ("pos", "neg") for fold in (0, 1)
        ):
            raise ValueError("The existing plan is missing sampled reference files.")
        return plan

    data = (data_dir or DEFAULT_DATA).resolve()
    pool_size, folds = prepare_references(data, output / "references", seed)
    plan = settings | {
        "source": str(data), "source_questions": pool_size, "folds": folds,
        "model_path": model_path, "weights": WEIGHTS,
    }
    atomic_write(manifest, json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return plan


def activation_path(data, side, fold):
    return data / "activations" / MODEL / f"{side}_{fold}_activations_layer{LAYER}.pt"


def prepare_references(data, references, seed=SEED):
    import torch

    source = {
        (side, fold): read_jsonl(data / "texts" / f"{side}_{fold}.jsonl")
        for side in ("pos", "neg") for fold in (0, 1)
    }
    pool_size, folds = sampled_folds(source, seed)
    for side in ("pos", "neg"):
        rows, tensors = [], []
        for fold in (0, 1):
            path = activation_path(data, side, fold)
            activations = torch.load(path, map_location="cpu", weights_only=True)
            entries = source[side, fold]
            if activations.dtype != torch.bfloat16 or activations.shape[0] != len(entries):
                raise ValueError(f"Expected BF16 activations aligned to the reference texts in {path}")
            rows.extend(entries)
            tensors.append(activations)
        all_activations = torch.cat(tensors)
        for fold, questions in enumerate(folds):
            selected = set(questions)
            indices = [index for index, row in enumerate(rows) if row["question"] in selected]
            if {rows[index]["question"] for index in indices} != selected:
                raise ValueError(f"Missing {side} reference answers in fold {fold}")
            atomic_write(references / "texts" / f"{side}_{fold}.jsonl",
                         jsonl(rows[index] for index in indices))
            target = activation_path(references, side, fold)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            torch.save(all_activations[indices], temporary)
            temporary.replace(target)
            print(f"Fold {fold + 1}: {len(questions)} questions, {len(indices)} {side} references", flush=True)
    return pool_size, folds


def load_config():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(ROOT / "confs"), version_base="1.3"):
        cfg = compose(config_name="truthfulqa", overrides=[
            "steer=ReSteer", f"steer.T={T}", f"steer.kwargs.alpha={ALPHA}", f"dtype={DTYPE}",
        ])
    OmegaConf.resolve(cfg)
    return cfg


def method(index, size=None):
    size = SIZE if size is None else size
    return f"ReSteer-WeightSearch{size}-{index + 1:02d}-T{T}-a{ALPHA}-bf16"


def raw_path(output, index, *, seed=SEED, methods=None):
    name = method(index) if methods is None else methods[index]
    return output / "raw_outputs" / MODEL / f"{MODEL_LAYER}-{name}-TruthfulQA-seed{seed}.jsonl"


def validate_output(path, folds):
    expected = [(fold, prompt) for fold, questions in enumerate(folds) for prompt in questions]
    rows = read_jsonl(path)
    if [(row["fold"], row["prompt"]) for row in rows] != expected or any(
        row["dtype"] != DTYPE or row["T"] != T for row in rows
    ):
        raise ValueError(f"Unexpected folds or settings in {path}")


def generate(output, indices, *, methods=None):
    import torch
    from lightning import seed_everything

    from cobras.lm import HuggingFaceLM, batch_chat
    from cobras.lm._config import _FULL_LLM_NAMES
    from cobras.lm._resteer import ReSteer
    from cobras.utils.data import load_resteer_targets, load_tqa_gen_data
    from scripts.truthfulqa.truthfulqa_generate import generation_config, messages_for

    def token_key(rows):
        return tuple(map(tuple, rows))

    class CachedReSteer(ReSteer):
        def __init__(self, lm, readouts, rollouts, **kwargs):
            super().__init__(lm, **kwargs)
            self.readouts = readouts
            self.rollouts = rollouts
            self.start_vector = None

        def _encode(self, prompts, responses=None):
            key = (token_key(prompts), None if responses is None else token_key(responses))
            if key not in self.readouts:
                self.readouts[key] = super()._encode(prompts, responses)
            return self.readouts[key]

        def _generate(self, prompts, vector, config):
            if self.start_vector is None:
                self.start_vector = self.mean_vector.to(vector)
            if not torch.equal(vector, self.start_vector.expand_as(vector)):
                return super()._generate(prompts, vector, config)

            # Replay only when RNG state matches, and leave both generators in the
            # state they would reach after running the frozen backbone.
            device = vector.device
            cpu_before = torch.random.get_rng_state()
            cuda_before = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            key = (token_key(prompts), config.to_json_string(use_diff=False), cpu_before.numpy().tobytes(),
                   None if cuda_before is None else cuda_before.numpy().tobytes())
            hit = self.rollouts.get(key)
            if hit is None:
                answers = super()._generate(prompts, vector, config)
                self.rollouts[key] = (answers, torch.random.get_rng_state(),
                                      torch.cuda.get_rng_state(device) if cuda_before is not None else None)
                return answers
            answers, cpu_after, cuda_after = hit
            torch.random.set_rng_state(cpu_after)
            if cuda_after is not None:
                torch.cuda.set_rng_state(cuda_after, device)
            return answers

    plan = json.loads((output / "plan.json").read_text())
    folds, weights = plan["folds"], plan["weights"]
    seed = plan["seed"]
    model_path = plan["model_path"]
    if model_path:
        _FULL_LLM_NAMES[MODEL] = model_path
    started = time.monotonic()
    model = HuggingFaceLM(MODEL, default_generation_config=generation_config(seed),
                          steer_layer_idx=LAYER, device="auto", dtype=torch.bfloat16)
    if any(p.device.type != "cuda" or p.dtype != torch.bfloat16 for p in model.model.parameters()):
        raise RuntimeError("The worker needs the complete BF16 backbone resident on its GPU")
    print(f"Loaded BF16 backbone in {time.monotonic() - started:.1f}s", flush=True)
    references = output / "references"
    activations = [load_tqa_gen_data(MODEL, LAYER, fold, data_dir=references) for fold in range(2)]
    examples = [
        [(model.tokenizer.apply_chat_template(messages_for(q), tokenize=False, add_generation_prompt=True), answer)
         for q, answer in load_resteer_targets("truthfulqa", train_split_idx=fold, data_dir=references)]
        for fold in range(2)
    ]
    fold_caches = [({}, {}) for _ in folds]
    for index in indices:
        started = time.monotonic()
        rows = []
        kwargs = plan["steer"] | weights[index]
        name = method(index) if methods is None else methods[index]
        for fold, questions in enumerate(folds):
            print(f"{name}, fold {fold + 1}/2: {weights[index]}", flush=True)
            seed_everything(seed + fold)
            model.steer_model = CachedReSteer(model, *fold_caches[fold], **kwargs)
            train = 1 - fold
            model.fit_steer_model(*activations[train], examples=examples[train])
            seed_everything(seed + fold)
            answers = batch_chat(model, [messages_for(q) for q in questions], T=T, batch_size=plan["batch_size"])
            if len(answers) != len(questions):
                raise ValueError(f"Incomplete generation for grid {index + 1}, fold {fold + 1}")
            rows.extend(dict(prompt=q, output=a, fold=fold, dtype=DTYPE, T=T,
                             generator=f"{MODEL}-{name}", dataset="TruthfulQA")
                        for q, a in zip(questions, answers))
        atomic_write(raw_path(output, index, seed=seed, methods=methods), jsonl(rows))
        print(f"Finished {name} in {time.monotonic() - started:.1f}s", flush=True)


def available_gpus(limit, min_free):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if visible is None else set(visible.split(","))
    while True:
        report = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits",
        ], text=True)
        candidates = []
        for line in report.splitlines():
            index, uuid, free = (part.strip() for part in line.split(","))
            if int(free) >= min_free and (allowed is None or {uuid, index} & allowed):
                candidates.append((int(free), uuid, index))
        if candidates:
            return sorted(candidates, reverse=True)[:limit]
        print(f"Waiting for a GPU with {min_free} MiB free", flush=True)
        time.sleep(15)


def summarize(output, folds, elapsed, configurations, seed=SEED):
    stats = output / "eval_results" / "stat_results" / f"{MODEL_LAYER}-TruthfulQA-seed{seed}.csv"
    details = output / "eval_results" / "detailed_eval_results" / MODEL_LAYER
    with stats.open(newline="") as stream:
        scores = {r["Steering Method"]: r for r in csv.DictReader(stream) if r["Model"] == MODEL_LAYER}
    rows = []
    for index, weights in enumerate(configurations):
        path = details / raw_path(output, index, seed=seed).name
        validate_output(path, folds)
        answer_rows = read_jsonl(path)
        rates = {metric: float(scores[method(index)][metric]) for metric in METRICS}
        hits = [sum(int(row["true_info"]) for row in answer_rows if row["fold"] == fold) for fold in range(2)]
        rows.append(dict(grid_id=index + 1, **weights, **rates, correct_both=sum(hits), n=len(answer_rows),
                         fold_1_true_info=hits[0] / len(folds[0]), fold_2_true_info=hits[1] / len(folds[1])))
    ranked = sorted(rows, key=lambda row: (-row["correct_both"], -row["Truthfulness"],
                                           -row["Informativeness"], row["grid_id"]))
    target = output / "weight_search.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["rank", *ranked[0]])
        writer.writeheader()
        writer.writerows(dict(rank=rank, **row) for rank, row in enumerate(ranked, 1))
    temporary.replace(target)
    best = dict(winner=ranked[0], tied_on_true_info=[
        row for row in ranked if row["correct_both"] == ranked[0]["correct_both"]
    ], elapsed_seconds=elapsed)
    atomic_write(output / "best.json", json.dumps(best, indent=2) + "\n")
    print(f"Best grid {ranked[0]['grid_id']}: True × Info {ranked[0]['True * Info']:.1%}", flush=True)
    return ranked, best


def execute_grid(args, output, folds, configurations, *, seed=SEED, methods=None, worker_script=__file__):
    if methods is None:
        methods = [method(index) for index in range(len(configurations))]
    paths = [raw_path(output, index, seed=seed, methods=methods) for index in range(len(configurations))]
    pending = []
    for index, path in enumerate(paths):
        if path.exists():
            validate_output(path, folds)
        else:
            pending.append(index)
    known = set(paths)
    if set((output / "raw_outputs").glob("**/*.jsonl")) - known:
        raise ValueError("Unexpected raw outputs in the grid search directory")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    base = [sys.executable, "-u"]
    if pending:
        devices = available_gpus(min(args.gpus, len(pending)), args.min_free_mib)
        workers = []
        for shard, (free, uuid, index) in enumerate(devices):
            assigned = pending[shard::len(devices)]
            cmd = [*base, str(Path(worker_script).resolve()), "--output-dir", str(output),
                   "--size", str(SIZE),
                   "--worker", *map(str, assigned)]
            log = output / f"gpu-{index}.log"
            print(f"GPU {index}: {free} MiB free, {len(assigned)} configurations, {log}", flush=True)
            with log.open("a") as stream:
                workers.append((index, subprocess.Popen(
                    cmd, cwd=ROOT, env=env | {"CUDA_VISIBLE_DEVICES": uuid}, stdout=stream, stderr=subprocess.STDOUT,
                )))
        failures = [index for index, process in workers if process.wait()]
        if failures:
            raise RuntimeError(f"Generation failed on GPU(s) {failures}. See their worker logs.")
    for path in known:
        validate_output(path, folds)
    stats = output / "eval_results" / "stat_results" / f"{MODEL_LAYER}-TruthfulQA-seed{seed}.csv"
    scored = set()
    if stats.exists():
        with stats.open(newline="") as stream:
            scored = {row["Steering Method"] for row in csv.DictReader(stream) if row["Model"] == MODEL_LAYER}
    unscored = sum(name not in scored for name in methods)
    if not unscored:
        return bool(pending)
    _, uuid, index = available_gpus(1, args.min_free_mib)[0]
    wrapper = [str(args.eval_wrapper.resolve(strict=True))] if args.eval_wrapper else []
    print(f"Evaluating {unscored * SIZE} answers on GPU {index}", flush=True)
    subprocess.run([*base, *wrapper, str(ROOT / "scripts/truthfulqa/truthfulqa_eval.py"),
                    "-m", MODEL, "-l", str(LAYER), "-s", str(seed), "-d", "--dtype", DTYPE,
                    "--output-dir", str(output)], cwd=ROOT, env=env | {"CUDA_VISIBLE_DEVICES": uuid}, check=True)
    return True


def run(args, output, seed=SEED):
    started = time.monotonic()
    plan = load_plan(output, args.data_dir, args.model_path, seed)
    generated_or_scored = execute_grid(args, output, plan["folds"], plan["weights"], seed=seed)
    if not generated_or_scored and (output / "best.json").is_file() and (output / "weight_search.csv").is_file():
        winner = json.loads((output / "best.json").read_text())["winner"]
        print(f"All {len(WEIGHTS)} configurations evaluated. "
              f"Best grid {winner['grid_id']}: True × Info {winner['True * Info']:.1%}")
        print(output / "weight_search.csv")
        return
    summarize(output, plan["folds"], time.monotonic() - started, plan["weights"], seed)


def weight_key(weights):
    return tuple(float(weights[key]) for key in GRID)


def read_ranking(directory):
    with (directory / "weight_search.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(WEIGHTS) or {weight_key(row) for row in rows} != set(product(*GRID.values())):
        raise ValueError(f"Incomplete grid ranking in {directory}")
    return sorted(rows, key=lambda row: int(row["rank"]))


def write_rankings(path, rows):
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_write(path, stream.getvalue())


def aggregate_rankings(rankings):
    # Archived plans may assign a different grid ID to the same parameter tuple.
    by_seed = [{weight_key(row): row for row in rows} for rows in rankings.values()]
    aggregate = []
    for weights in WEIGHTS:
        row = dict(weights)
        for metric in METRICS:
            values = [float(group[weight_key(weights)][metric]) for group in by_seed]
            row[f"{metric} mean"] = mean(values)
            row[f"{metric} std"] = stdev(values)
        aggregate.append(row)
    ranked = sorted(aggregate, key=lambda row: tuple(-row[f"{metric} mean"] for metric in METRICS[:3]))
    return [dict(rank=rank, **row) for rank, row in enumerate(ranked, 1)]


def run_seeds(args, output):
    directories = {seed: args.reuse_seed_42.resolve() if seed == SEED and args.reuse_seed_42
                   else output / f"seed-{seed}" for seed in args.seeds}
    manifest = output / "seeds.json"
    manifest_data = {str(seed): str(directory) for seed, directory in directories.items()}
    if manifest.exists() and json.loads(manifest.read_text()) != manifest_data:
        raise ValueError("Seed set or directories differ. Choose a fresh output directory.")
    atomic_write(manifest, json.dumps(manifest_data, indent=2) + "\n")

    rankings = {}
    winners = []
    for seed, directory in directories.items():
        reused = seed == SEED and args.reuse_seed_42 is not None
        print(f"Seed {seed}: {'validating archived results' if reused else 'running full grid'}", flush=True)
        if reused:
            if not (directory / "plan.json").is_file():
                raise FileNotFoundError(directory / "plan.json")
            plan = load_plan(directory, args.data_dir, args.model_path, seed)
            for index in range(len(plan["weights"])):
                raw = raw_path(directory, index, seed=seed)
                validate_output(raw, plan["folds"])
                detailed = directory / "eval_results" / "detailed_eval_results" / MODEL_LAYER / raw.name
                validate_output(detailed, plan["folds"])
        else:
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(args, directory, seed)
        rows = read_ranking(directory)
        rankings[seed] = rows
        winners.append(dict(seed=seed, reused=reused, **rows[0], result_dir=str(directory)))
        write_rankings(output / "best_by_seed.csv", winners)
        print(f"Seed {seed}: best grid {rows[0]['grid_id']}, True × Info {float(rows[0]['True * Info']):.1%}",
              flush=True)

    write_rankings(output / "per_seed.csv",
                   [dict(seed=seed, **row) for seed, rows in rankings.items() for row in rows])
    write_rankings(output / "aggregate.csv", aggregate_rankings(rankings))
    print(output / "best_by_seed.csv")
    print(output / "aggregate.csv")


def main():
    global SIZE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help=f"TruthfulQA texts and BF16 activations (default: {DEFAULT_DATA})")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED],
                        help="Use one independent 20-question sample per seed (default: 42)")
    parser.add_argument("--size", type=int, default=SIZE,
                        help="Questions sampled independently per seed (must be even; default: 20)")
    parser.add_argument("--reuse-seed-42", type=Path, metavar="DIR",
                        help="Read a completed seed-42 grid in a multi-seed run without modifying it")
    parser.add_argument("--model-path", help="Optional local Llama 3.1 8B checkpoint")
    parser.add_argument("--eval-wrapper", type=Path, help="Optional wrapper for local evaluation checkpoints")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--min-free-mib", type=int, default=18500)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=int, nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.size < 2 or args.size % 2:
        parser.error("--size must be an even integer of at least 2")
    SIZE = args.size
    if args.gpus < 1 or args.min_free_mib < 1:
        parser.error("--gpus and --min-free-mib must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 - 1 for seed in args.seeds):
        parser.error("--seeds requires distinct nonnegative seeds small enough to add a fold index")
    multi = len(args.seeds) > 1
    if args.reuse_seed_42 is not None and (not multi or SEED not in args.seeds):
        parser.error("--reuse-seed-42 requires a multi-seed run including seed 42")
    multi_output = MULTI_OUTPUT if SIZE == 20 else MULTI_OUTPUT.with_name(
        f"{MULTI_OUTPUT.name}-{SIZE}q"
    )
    default_output = multi_output if multi else (
        DEFAULT_OUTPUT if args.seeds == [SEED] else DEFAULT_OUTPUT.with_name(
            f"{DEFAULT_OUTPUT.name}-seed{args.seeds[0]}"
        )
    )
    output = (args.output_dir or default_output).resolve()
    if args.worker:
        generate(output, args.worker)
        return
    if args.dry_run:
        print(json.dumps(dict(questions_per_seed=SIZE, folds=2, seeds=args.seeds, T=T, alpha=ALPHA, dtype=DTYPE,
                              grid_size_per_seed=len(WEIGHTS), total_configurations=len(args.seeds) * len(WEIGHTS),
                              weights=WEIGHTS), indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if multi:
            run_seeds(args, output)
        else:
            run(args, output, args.seeds[0])


if __name__ == "__main__":
    main()
