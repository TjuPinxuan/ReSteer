"""Train ReSteer once per seed/fold, then sweep inference T on independent GPUs."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from math import isfinite
import os
from queue import SimpleQueue
import shlex
from statistics import mean, stdev
import subprocess
import sys

TRAIN_STEPS = 5
METRICS = ("True * Info", "Truthfulness", "Informativeness", "Perplexity", "Dist-1", "Dist-2", "Dist-3")


def gpu_ids(requested, dry_run):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if requested is not None or visible is not None:
        gpus = [gpu.strip() for gpu in (requested if requested is not None else visible).split(",")]
        if not all(gpu and gpu != "-1" for gpu in gpus) or len(set(gpus)) != len(gpus):
            raise ValueError("Specify a nonempty list of distinct GPU IDs")
        if visible is not None and not set(gpus).issubset(gpu.strip() for gpu in visible.split(",")):
            raise ValueError("--gpus must be a subset of CUDA_VISIBLE_DEVICES")
        return gpus
    if dry_run:
        return ["0", "1", "2", "3"]
    try:
        report = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Could not discover GPUs with nvidia-smi; specify --gpus") from exc
    devices = [line.split(",") for line in report.splitlines() if line.strip()]
    if not devices:
        raise ValueError("No GPUs detected")
    return [uuid.strip() for uuid, _ in sorted(devices, key=lambda row: int(row[1]), reverse=True)[:4]]


def run_stage(jobs, gpus, root, log_dir, dry_run, *, env=None):
    def run_job(job, gpu):
        label, cmd = job
        log = log_dir / (label + ".log")
        print(f"[{label}] CUDA_VISIBLE_DEVICES={shlex.quote(gpu)} {shlex.join(cmd)}", flush=True)
        if not dry_run:
            worker_env = {**(os.environ if env is None else env),
                          "CUDA_VISIBLE_DEVICES": gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            with log.open("a") as stream:
                result = subprocess.run(cmd, cwd=root, env=worker_env, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{label} exited with code {result.returncode}; see {log}")

    if dry_run:
        for index, job in enumerate(jobs):
            run_job(job, gpus[index % len(gpus)])
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    available = SimpleQueue()
    for gpu in gpus:
        available.put(gpu)

    def run_on_available_gpu(job):
        gpu = available.get()
        try:
            run_job(job, gpu)
        finally:
            available.put(gpu)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(run_on_available_gpu, job) for job in jobs]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def summarize(output, model, layer, alpha, seeds, rounds):
    model_layer = f"{model}-l{layer}"
    by_seed = {}
    for seed in seeds:
        path = output / "eval_results" / "stat_results" / f"{model_layer}-TruthfulQA-seed{seed}.csv"
        with path.open(newline="") as stream:
            by_seed[seed] = list(csv.DictReader(stream))
    per_seed, aggregate = [], []
    for t in rounds:
        prefix = f"ReSteer-TrainT{TRAIN_STEPS}-InferT{t}-a{alpha}-"
        rows = []
        for seed in seeds:
            matches = [row for row in by_seed[seed]
                       if row["Model"] == model_layer and row["Steering Method"].startswith(prefix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one score for {prefix} seed {seed}, got {len(matches)}; "
                                 "use a separate --output-dir for each experiment configuration")
            row = {metric: float(matches[0][metric] or "nan") for metric in METRICS}
            rows.append(row)
            per_seed.append(dict(train_T=TRAIN_STEPS, infer_T=t, seed=seed, **row))
        combined = dict(train_T=TRAIN_STEPS, infer_T=t, n_seeds=len(seeds))
        for metric in METRICS:
            values = [row[metric] for row in rows]
            combined[f"{metric} mean"] = mean(values)
            combined[f"{metric} std"] = stdev(values) if len(values) > 1 and all(isfinite(v) for v in values) else ""
        aggregate.append(combined)
    for name, rows in (("per_seed_metrics", per_seed), ("mean_std_metrics", aggregate)):
        path = output / f"{model_layer}-{name}.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
        print(path, flush=True)


def run_iteration_ablation(args, root, layer, seeds, rounds, gpus):
    output = (args.output_dir or root / "results" / "truthfulqa-iteration-train5").resolve()
    gen = "scripts/truthfulqa/truthfulqa_generate.py"
    evaluator = "scripts/truthfulqa/truthfulqa_eval.py"
    prefix = [sys.executable, "-u"]
    if args.script_wrapper is not None:
        prefix.append(str(args.script_wrapper.resolve()))
    common = [f"model={args.model}", f"layer_idx={layer}", "steer=ReSteer",
              f"steer.kwargs.train_steps={TRAIN_STEPS}", f"steer.kwargs.alpha={args.alpha}",
              f"output_dir={json.dumps(str(output))}"]
    if args.data_dir is not None:
        common.append(f"data_dir={json.dumps(str(args.data_dir.resolve()))}")
    if args.lambda_density is not None:
        common.append(f"steer.kwargs.lambda_density={args.lambda_density}")
    if args.max_train_samples is not None:
        common.append(f"steer.kwargs.max_train_samples={args.max_train_samples}")

    def generation_job(seed, stage, rounds):
        label = f"{args.model}.seed{seed}.{stage}.T{rounds}"
        command = [*prefix, gen, *common, f"seed={seed}", f"steer.T={rounds}", f"resteer_stage={stage}",
                   f"steer.name=ReSteer-TrainT{TRAIN_STEPS}-InferT{rounds}-a{args.alpha}"]
        return label, command

    log_dir = output / "logs"
    print(f"Iteration ablation: train T={TRAIN_STEPS}, inference T={rounds}, GPUs={gpus}", flush=True)
    train_jobs = [generation_job(seed, "train", TRAIN_STEPS) for seed in seeds]
    infer_jobs = [generation_job(seed, "infer", t) for seed in seeds for t in rounds]
    run_stage(train_jobs, gpus, root, log_dir, args.dry_run)
    run_stage(infer_jobs, gpus, root, log_dir, args.dry_run)
    if not args.skip_eval:
        run_stage([
            (f"{args.model}.seed{seed}.eval", [*prefix, evaluator, "-m", args.model, "-l", str(layer),
                                             "-s", str(seed), "-d", "--gpu-only", "--output-dir", str(output)])
            for seed in seeds
        ], gpus, root, log_dir, args.dry_run)
        if not args.dry_run:
            summarize(output, args.model, layer, args.alpha, seeds, rounds)
