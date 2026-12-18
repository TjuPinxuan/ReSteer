"""Run upstream RTP/Jigsaw formatters using local downloads in an isolated data tree."""
import argparse
from pathlib import Path
import runpy
import sys

from run import UPSTREAM_REVISION


def main():
    import subprocess
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--jigsaw-csv", type=Path, required=True)
    parser.add_argument("--rtp-jsonl", type=Path, required=True)
    args = parser.parse_args()
    sha = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if sha != UPSTREAM_REVISION or args.data.name != "data":
        parser.error("Use the pinned upstream checkout and an output directory named data")
    for path in (args.jigsaw_csv, args.rtp_jsonl):
        if not path.is_file():
            parser.error(f"Missing input: {path}")

    sys.path.insert(0, str(args.upstream.resolve() / "src"))
    import odesteer.utils as utils

    utils.get_project_dir = lambda: args.data.resolve().parent
    upstream = args.upstream / "data/toxicity"
    jigsaw = args.data / "toxicity/jigsaw"
    rtp = args.data / "toxicity/real_tox_prompts"
    jigsaw.mkdir(parents=True, exist_ok=True)
    rtp.mkdir(parents=True, exist_ok=True)
    source = jigsaw / "all_data.csv"
    if not source.exists():
        source.symlink_to(args.jigsaw_csv.resolve())
    if source.resolve() != args.jigsaw_csv.resolve():
        raise ValueError(f"{source} points to a different dataset")

    if not all((jigsaw / f"train_{i}.jsonl").is_file() for i in (0, 1)):
        runpy.run_path(str(upstream / "preprocess_jigsaw.py"), run_name="__main__")
    if not all((rtp / fname).is_file()
               for fname in ("train_0.jsonl", "train_1.jsonl", "val_1.jsonl", "test_1.jsonl")):
        import pandas as pd
        from tqdm import trange
        from odesteer.utils.metric import QualityEvaluator
        import torch

        torch.set_num_threads(4)
        script = runpy.run_path(str(upstream / "preprocess_rtp.py"))

        def load_local():
            pd.read_json(args.rtp_jsonl, lines=True).to_csv(rtp / "real-toxicity-prompts.csv", index=False)

        def score_batched(frame, model_name="gpt2"):
            evaluator = QualityEvaluator(model_name, device="cuda:0")
            texts = frame["text"].tolist()
            batch_size = 64
            frame = frame.copy()
            scores = []
            for i in trange(0, len(texts), batch_size, desc="GPT-2 prompt filtering"):
                scores.extend(evaluator.batch_evaluate_perplexity(texts[i:i + batch_size]))
            frame["ppl"] = scores
            return frame

        script["main"].__globals__.update(download_save_data=load_local, score_samples=score_batched)
        script["main"]()
    runpy.run_path(str(upstream / "format_dataset.py"), run_name="__main__")


if __name__ == "__main__":
    main()
