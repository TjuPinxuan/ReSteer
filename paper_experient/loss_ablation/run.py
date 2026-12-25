"""Run the six ReSteer loss masks on the standard two-fold TruthfulQA split."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.iteration_ablation import gpu_ids, run_stage

MODEL, LAYER, SEED = "Llama3.1-8B-Base", 13, 42
TRAIN_T, INFER_T, ALPHA = 5, 1, 1.0
DTYPE, DTYPE_TAG = "bfloat16", "bf16"
MODEL_LAYER = f"{MODEL}-l{LAYER}"
MASKS = ("1000", "0100", "1100", "1110", "1101", "1111")
FULL_WEIGHTS = dict(lambda_res=1.0, lambda_gen=1.0, lambda_reg=0.01, lambda_density=0.1)
METRICS = ("True * Info", "Truthfulness", "Informativeness", "Perplexity", "Dist-1", "Dist-2", "Dist-3")


def weights(mask):
    return {key: weight if switch == "1" else 0.0
            for switch, (key, weight) in zip(mask, FULL_WEIGHTS.items())}


def label(mask):
    return f"ReSteer-Loss-{mask}-TrainT{TRAIN_T}-InferT{INFER_T}-a{ALPHA}"


def generation_overrides(mask, data, output, stage):
    rounds = TRAIN_T if stage == "train" else INFER_T
    return [f"model={MODEL}", f"layer_idx={LAYER}", f"seed={SEED}", "steer=ReSteer",
            f"steer.T={rounds}", f"resteer_stage={stage}", f"steer.name={label(mask)}",
            f"steer.kwargs.train_steps={TRAIN_T}", f"steer.kwargs.alpha={ALPHA}",
            f"dtype={DTYPE}",
            f"data_dir={json.dumps(str(data))}", f"output_dir={json.dumps(str(output))}",
            *(f"steer.kwargs.{key}={value}" for key, value in weights(mask).items())]


def reference_questions(data):
    questions = []
    for fold in (0, 1):
        with (data / "texts" / f"pos_{fold}.jsonl").open() as stream:
            questions.extend(dict.fromkeys(json.loads(line)["question"] for line in stream))
    if not questions:
        raise ValueError("TruthfulQA reference folds are empty")
    return questions


def prepare_references(source, target):
    target_texts = target / "texts"
    target_texts.mkdir(parents=True, exist_ok=True)
    for fold in (0, 1):
        for side in ("pos", "neg"):
            name = f"{side}_{fold}.jsonl"
            contents = (source / "texts" / name).read_bytes()
            path = target_texts / name
            if path.exists():
                if path.read_bytes() != contents:
                    raise ValueError(f"{path} differs from the input split; use a fresh output directory")
            else:
                path.write_bytes(contents)
            yield target / "activations" / MODEL / f"{side}_{fold}_activations_layer{LAYER}.pt"


def find_output(output, mask, questions):
    files = list((output / "raw_outputs" / MODEL).glob(
        f"{MODEL_LAYER}-{label(mask)}-{DTYPE_TAG}-*-TruthfulQA-seed{SEED}.jsonl"))
    if not files:
        return None
    if len(files) != 1:
        raise ValueError(f"Multiple outputs for {mask}; use a fresh output directory")
    with files[0].open() as stream:
        rows = [json.loads(line) for line in stream]
    if any(row.get("dtype") != DTYPE for row in rows):
        raise ValueError(f"{files[0]} contains non-{DTYPE} outputs")
    if any(row.get("train_steps") != TRAIN_T or row.get("T") != INFER_T for row in rows):
        raise ValueError(f"{files[0]} does not match TrainT{TRAIN_T}/InferT{INFER_T}")
    prompts = [row["prompt"] for row in rows]
    if prompts != questions:
        raise ValueError(f"{files[0]} does not match the full TruthfulQA question list")
    return files[0]


def summarize(output, raw_outputs):
    stats = output / "eval_results" / "stat_results" / f"{MODEL_LAYER}-TruthfulQA-seed{SEED}.csv"
    with stats.open(newline="") as stream:
        scores = {row["Steering Method"]: row for row in csv.DictReader(stream) if row["Model"] == MODEL_LAYER}
    rows = []
    for mask in MASKS:
        method = raw_outputs[mask].stem.removeprefix(f"{MODEL_LAYER}-").removesuffix(f"-TruthfulQA-seed{SEED}")
        if method not in scores:
            raise ValueError(f"Evaluation is missing the score for {mask}: {method}")
        score = scores[method]
        rows.append(dict(mask=mask, seed=SEED, train_T=TRAIN_T, infer_T=INFER_T,
                         alpha=ALPHA, dtype=DTYPE, **weights(mask),
                         **{metric: score[metric] for metric in METRICS}))
    target = output / "loss_ablation.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    print()
    print(target)
    print("mask  True * Info  Truthfulness  Informativeness")
    for row in rows:
        print(f"{row['mask']}  " + "  ".join(f"{float(row[m]):.4f}" for m in METRICS[:3]))


def gpu_with_vram(min_free_mib, visible):
    allowed = None if visible is None else set(visible.split(","))
    previous = set()
    while True:
        report = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits",
        ], text=True)
        candidates = []
        for line in report.splitlines():
            index, uuid, free = (part.strip() for part in line.split(","))
            if int(free) >= min_free_mib and (allowed is None or {uuid, index} & allowed):
                candidates.append((int(free), uuid, index))
        for free, uuid, index in sorted(candidates, reverse=True):
            if uuid in previous:
                print(f"Using GPU {index} ({free} MiB free)", flush=True)
                return uuid
        previous = {uuid for _, uuid, _ in candidates}
        print(f"Waiting for a GPU with at least {min_free_mib} MiB free in two consecutive checks.", flush=True)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/truthfulqa",
                        help="Source of the formatted TruthfulQA folds (texts/)")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / f"results/truthfulqa-loss-ablation-train{TRAIN_T}-infer{INFER_T}-{DTYPE_TAG}")
    parser.add_argument("--script-wrapper", type=Path, help="Optional Python wrapper for site-local model paths")
    parser.add_argument("--gpus", help="Comma-separated GPU IDs used concurrently for training and inference")
    parser.add_argument("--wait-for-vram", type=int, metavar="MIB", help="Wait for one GPU before each missing stage")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.wait_for_vram is not None and args.wait_for_vram <= 0:
        parser.error("--wait-for-vram must be positive")
    if args.wait_for_vram and os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        parser.error("CUDA_VISIBLE_DEVICES disables GPU selection")
    data, output = args.data_dir.resolve(), args.output_dir.resolve()
    wrapper = [str(args.script_wrapper.resolve(strict=True))] if args.script_wrapper else []
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    if args.gpus is not None and args.wait_for_vram is not None:
        parser.error("--gpus and --wait-for-vram cannot be used together")
    try:
        gpus = gpu_ids(args.gpus, args.dry_run) if args.gpus is not None else None
    except ValueError as exc:
        parser.error(str(exc))
    log_dir = output / "logs"

    def command(script, *overrides):
        return [sys.executable, "-u", *wrapper, str(ROOT / script), *overrides]

    def dispatch(jobs):
        if not jobs:
            return
        if gpus is not None:
            run_stage(jobs, gpus, ROOT, log_dir, args.dry_run, env=env)
            return
        for _, cmd in jobs:
            print(shlex.join(cmd), flush=True)
            if args.dry_run:
                continue
            stage_env = env.copy()
            if args.wait_for_vram:
                stage_env["CUDA_VISIBLE_DEVICES"] = gpu_with_vram(
                    args.wait_for_vram, env.get("CUDA_VISIBLE_DEVICES"),
                )
            subprocess.run(cmd, cwd=ROOT, env=stage_env, check=True)

    questions = [] if args.dry_run else reference_questions(data)
    references = output / f"reference-{DTYPE_TAG}"
    activation_paths = [] if args.dry_run else list(prepare_references(data, references))
    raw = {} if args.dry_run else {mask: find_output(output, mask, questions) for mask in MASKS}
    missing = [mask for mask in MASKS if raw.get(mask) is None]
    if missing and (args.dry_run or any(not path.is_file() for path in activation_paths)):
        dispatch([("extract-activations", command(
            "data/truthfulqa/extract_activations.py", "-m", MODEL, "-l", str(LAYER),
            "--data-dir", str(references), "--dtype", DTYPE,
        ))])
        if not all(path.is_file() for path in activation_paths):
            raise FileNotFoundError("BF16 extraction did not produce all TruthfulQA reference activations")

    for stage in ("train", "infer"):
        dispatch([
            (f"mask-{mask}-{stage}", command("scripts/truthfulqa/truthfulqa_generate.py",
                                             *generation_overrides(mask, references, output, stage)))
            for mask in missing
        ])

    if not args.dry_run:
        for mask in missing:
            raw[mask] = find_output(output, mask, questions)
            if raw[mask] is None:
                raise FileNotFoundError(f"Generation did not produce an output for {mask}")
        all_outputs = set((output / "raw_outputs").glob(f"**/{MODEL_LAYER}-*-TruthfulQA-seed{SEED}.jsonl"))
        if all_outputs != set(raw.values()):
            raise ValueError("Unexpected raw outputs; use a dedicated loss-ablation output directory")
        try:
            summarize(output, raw)
        except (FileNotFoundError, ValueError):
            pass
        else:
            return
    dispatch([("evaluate", command("scripts/truthfulqa/truthfulqa_eval.py", "-m", MODEL, "-l", str(LAYER),
                                   "-s", str(SEED), "-d", "--output-dir", str(output), "--dtype", DTYPE))])
    if not args.dry_run:
        summarize(output, raw)


if __name__ == "__main__":
    main()
