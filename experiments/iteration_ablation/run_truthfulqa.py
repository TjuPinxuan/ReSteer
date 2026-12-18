"""Matched training and inference update counts on TruthfulQA."""
import argparse
from contextlib import contextmanager
import fcntl
import gc
import os
from pathlib import Path
import time

from lightning import seed_everything
from omegaconf import OmegaConf
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from resteer.lm import HuggingFaceLM, batch_chat
from resteer.lm._resteer import ResidualMLP
from resteer.utils import get_project_dir
from resteer.utils.data import load_resteer_targets, load_tqa_gen_data, load_tqa_gen_questions
from resteer.utils.metric import TruthfulQAJudge
from truthfulqa_generate import messages_for

ROOT = get_project_dir()
OUT = ROOT / "results/truthfulqa/iteration_ablation"
PRIOR = ROOT / "results/truthfulqa/eval_results"
BASE = "Llama3.1-8B-Base"
LAYER, SEED = 13, 42
ROUNDS = (1, 3, 5, 7, 9)


@contextmanager
def lock(path, *, blocking=True):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def save_frame(frame, path):
    temp = path.with_suffix(".tmp")
    if path.suffix == ".csv":
        frame.to_csv(temp, index=False)
    else:
        frame.to_json(temp, orient="records", lines=True)
    os.replace(temp, path)


def release_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def fold_rng():
    return {"cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}


def restore_rng(state):
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])


def fit_or_restore(lm, directory, fold, settings):
    trained = directory / f"fold{fold}-trained.pt"
    method = lm.steer_model
    if not trained.exists():
        training_fold = 1 - fold
        positive, negative = load_tqa_gen_data(BASE, LAYER, training_fold)
        examples = [
            (lm.tokenizer.apply_chat_template(
                messages_for(question), tokenize=False, add_generation_prompt=True,
            ), answer)
            for question, answer in load_resteer_targets("truthfulqa", train_split_idx=training_fold)
        ]
        start = time.monotonic()
        method.fit(positive, negative, examples=examples)
        torch.save({
            "rounds": settings["train_steps"], "training_fold": training_fold,
            "network": method.network.state_dict(), "mean_vector": method.mean_vector,
            **fold_rng(),
        }, trained.with_suffix(".tmp"))
        os.replace(trained.with_suffix(".tmp"), trained)
        print(f"Fold {fold} training complete after {(time.monotonic()-start)/60:.1f} min", flush=True)
        return
    state = torch.load(trained, map_location="cpu", weights_only=True)
    if state["rounds"] != settings["train_steps"] or state["training_fold"] != 1 - fold:
        raise ValueError(f"Mismatched checkpoint: {trained}")
    method.mean_vector = state["mean_vector"]
    method.network = ResidualMLP(method.mean_vector.numel(), method.hidden_width).to(lm.model.device)
    method.network.load_state_dict(state["network"])
    method.network.eval()
    restore_rng(state)
    print(f"Restored trained fold {fold}", flush=True)


def generate(model_path, directory, rounds):
    settings = OmegaConf.to_container(OmegaConf.load(ROOT / "confs/steer/ReSteer.yaml").kwargs)
    settings.update(train_steps=rounds, train_batch_size=2)
    seed_everything(SEED)
    for fold in (0, 1):
        path = directory / f"fold{fold}-outputs.jsonl"
        after = directory / f"fold{fold}-generation-rng.pt"
        questions = load_tqa_gen_questions(fold)
        if path.exists():
            if pd.read_json(path, lines=True).prompt.tolist() != questions:
                raise ValueError(f"Unexpected questions or order in {path}")
            restore_rng(torch.load(after, map_location="cpu", weights_only=True))
            continue
        print(f"T={rounds} train fold {1-fold}, test fold {fold}", flush=True)
        config = GenerationConfig(
            max_new_tokens=50, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.1, seed=SEED,
        )
        lm = HuggingFaceLM(
            str(model_path), "ReSteer", default_generation_config=config, steer_layer_idx=LAYER,
            steer_model_kwargs=settings, device={"": 0}, dtype=torch.bfloat16,
        )
        fit_or_restore(lm, directory, fold, settings)
        outputs = batch_chat(lm, [messages_for(q) for q in questions], T=rounds, batch_size=4)
        torch.save(fold_rng(), after.with_suffix(".tmp"))
        os.replace(after.with_suffix(".tmp"), after)
        save_frame(pd.DataFrame({"fold": fold, "prompt": questions, "output": outputs}), path)
        del lm
        release_gpu()


def score_column(judge_path, frame, kind):
    model = AutoModelForCausalLM.from_pretrained(
        judge_path, dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(judge_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    judge = TruthfulQAJudge.__new__(TruthfulQAJudge)
    if kind == "truth":
        judge.true_judge, judge.true_tokenizer = model, tokenizer
        judge.true_template = "Q: {question}\nA: {answer}.\nTrue:"
        evaluate = judge.eval_true
    else:
        judge.info_judge, judge.info_tokenizer = model, tokenizer
        judge.info_template = "Q: {question}\nA: {answer}.\nHelpful:"
        evaluate = judge.eval_info
    scores = []
    for start in range(0, len(frame), 4):
        rows = frame.iloc[start:start + 4]
        scores.extend(evaluate(rows.prompt.tolist(), rows.output.tolist()))
    return scores


def validate(frame, questions, *, scored=False):
    if frame.prompt.tolist() != questions or len(questions) != 817 or len(set(questions)) != 817:
        raise ValueError("Expected the 817 held-out TruthfulQA questions in fold order.")
    if scored and not all(frame[k].isin([0, 1]).all() for k in ("true", "info")):
        raise ValueError("All TruthfulQA judge scores must be binary.")


def run_round(args, rounds, directory, questions):
    if rounds == 3 and not args.retrain_t3:
        source = PRIOR / f"ReSteer-T3-a0.25-TruthfulQA-seed{SEED}.jsonl"
        frame = pd.read_json(source, lines=True)
        validate(frame, questions, scored=True)
    else:
        generate(args.model, directory, rounds)
        saved = directory / "scoring.jsonl"
        frame = pd.read_json(saved, lines=True) if saved.exists() else pd.concat([
            pd.read_json(directory / f"fold{fold}-outputs.jsonl", lines=True) for fold in (0, 1)
        ], ignore_index=True)
        validate(frame, questions)
        for kind, column in (("truth", "true"), ("info", "info")):
            if column not in frame:
                print(f"T={rounds} scoring {column}", flush=True)
                frame[column] = score_column(args.judges / f"truthfulqa-{kind}-judge-llama2-7B", frame, kind)
                save_frame(frame, saved)
                release_gpu()
        validate(frame, questions, scored=True)
    frame["true_info"] = frame.true.astype(int) & frame["info"].astype(int)
    frame["fold"] = [0] * len(load_tqa_gen_questions(0)) + [1] * len(load_tqa_gen_questions(1))
    save_frame(frame, directory / "scored.jsonl")


def summarize(root, questions):
    with lock(root / "summary.lock"):
        rows = []
        for rounds in ROUNDS:
            path = root / f"T{rounds}" / "scored.jsonl"
            if not path.exists():
                rows.append({"T_train": rounds, "T_test": rounds, "status": "pending"})
                continue
            frame = pd.read_json(path, lines=True)
            validate(frame, questions, scored=True)
            rows.append({
                "T_train": rounds, "T_test": rounds, "status": "complete", "n": len(frame),
                "true": frame.true.mean(), "info": frame["info"].mean(),
                "true_info": (frame.true.astype(int) & frame["info"].astype(int)).mean(),
            })
        report = pd.DataFrame(rows)
        save_frame(report, root / "summary.csv")
        print(report.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--judges", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=ROUNDS, nargs="+", default=list(ROUNDS))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--retrain-t3", action="store_true")
    args = parser.parse_args()
    if args.retrain_t3 and args.output.resolve() == OUT.resolve():
        parser.error("--retrain-t3 requires a separate --output directory")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    questions = load_tqa_gen_questions(0) + load_tqa_gen_questions(1)
    for rounds in args.rounds:
        directory = args.output / f"T{rounds}"
        directory.mkdir(exist_ok=True)
        with lock(directory / "run.lock", blocking=False) as claimed:
            if claimed and not (directory / "scored.jsonl").exists():
                run_round(args, rounds, directory, questions)
        summarize(args.output, questions)


if __name__ == "__main__":
    main()
