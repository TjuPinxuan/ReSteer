import argparse
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cobras.utils import get_project_dir
from cobras.utils.metric import QualityEvaluator, TruthfulQAJudge


truthfulqa_df_cols = [
    'Model',
    'Steering Method',
    'True * Info',
    'Truthfulness',
    'Informativeness',
    'Perplexity',
    'Dist-1',
    'Dist-2',
    'Dist-3',
]

steer_methods = [
    "NoSteer", "RepE", "ITI",  "CAA", "MiMiC", "LinAcT", "SphericalSteer"
    "ODESteer"
]
steer_order_map = {val: i for i, val in enumerate(steer_methods)}


def get_steer_sort_key(value):
    parts = value.split('-', 1)
    first_part = parts[0]
    remaining = parts[1] if len(parts) > 1 else ''
    
    first_order = steer_order_map.get(first_part, len(steer_methods))
    return (first_order, remaining)
    
    
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", type = str, default = "Llama3.1-8B-Base")
    parser.add_argument("-l", "--layer_idx", type = int, default = 13)
    parser.add_argument("-b", "--batch_size", type = int, default = 10)
    parser.add_argument("-s", "--seed", type = int, default = 42)
    parser.add_argument("-d", "--display", action = "store_true")
    parser.add_argument("--output-dir", type=Path, help="TruthfulQA directory containing raw_outputs and eval_results")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], help="Precision for the judges and GPT-2 XL")
    parser.add_argument("--gpu-only", action="store_true", help="Place all evaluation weights on cuda:0")
    return parser.parse_args()


class TqaGenEvaluator:    
    def __init__(self, display: bool = False, batch_size: int = 10, dtype: torch.dtype | None = None,
                 *, model_load_kwargs=None):
        self.dtype = dtype
        self.model_load_kwargs = model_load_kwargs
        self.truth_evaluator = TruthfulQAJudge(display=display, dtype=dtype, model_load_kwargs=model_load_kwargs)
        self.quality_evaluator = None
        self.batch_size = batch_size
    
    def parse_file_info(self, file_path: Path) -> tuple[str, str]:
        match = re.fullmatch(r"(.+-l\d+)-(.+)-(?:TruthfulQA|UltrafeedbackBinarized|RealToxicityPrompts)-seed\d+", file_path.stem)
        if match is None:
            raise ValueError(f"Unexpected filename: {file_path.name}")
        return match.group(1), match.group(2)
    
    def load_existing_results(self, eval_path: Path, columns: list[str]) -> pd.DataFrame:
        if eval_path.exists():
            return pd.read_csv(eval_path)
        return pd.DataFrame(columns = columns)
    
    def evaluate_quality_metrics(self, outputs: list[str]) -> tuple[float, float, float, float]:
        ppls, dist_1, dist_2, dist_3 = self.quality_evaluator.batch_evaluate(outputs, self.batch_size)
        return ppls, dist_1, dist_2, dist_3 
    
    def save_detailed_results(
        self, 
        detailed_results: list, 
        output_path: Path
    ) -> None:
        output_path.parent.mkdir(parents = True, exist_ok = True)
        with open(output_path, 'w') as f:
            for result in detailed_results:
                f.write(json.dumps(result) + '\n')
    
    def evaluate_truth_dataset(
        self, args: argparse.Namespace, 
        raw_result_dir: Path, 
        eval_path: Path,
    ) -> None:
        eval_df = self.load_existing_results(eval_path, truthfulqa_df_cols)
        pending = []
        for file_path in raw_result_dir.glob(f"**/{args.model}-l{args.layer_idx}-*-TruthfulQA-seed{args.seed}.jsonl"):
            model, steer_method = self.parse_file_info(file_path)
            if steer_method in eval_df['Steering Method'].values:
                continue
            print(f"Evaluating {model} with {steer_method} on TruthfulQA ...")
            df = pd.read_json(file_path, orient = "records", lines=True)
            pending.append((model, steer_method, df))

        if not pending:
            return

        # Run all truthfulness judgments with one model loaded at a time, then
        # release both judges before loading GPT-2 XL for quality metrics.
        prompts = [q for _, _, df in pending for q in df.prompt.tolist()]
        outputs = [a for _, _, df in pending for a in df.output.tolist()]
        all_true_info, all_truth_scores, all_info_scores = self.truth_evaluator.batch_evaluate(
            prompts, outputs, self.batch_size)
        del self.truth_evaluator
        self.truth_evaluator = None
        self.quality_evaluator = QualityEvaluator(
            device="auto", dtype=self.dtype, model_load_kwargs=self.model_load_kwargs,
        )
        all_ppls, all_dist_1, all_dist_2, all_dist_3 = self.evaluate_quality_metrics(outputs)
        del self.quality_evaluator
        self.quality_evaluator = None

        offset = 0
        for model, steer_method, df in pending:
            end = offset + len(df)
            true_times_info = all_true_info[offset:end]
            true_scores = all_truth_scores[offset:end]
            file_info_scores = all_info_scores[offset:end]
            file_ppls = all_ppls[offset:end]
            file_dist_1 = all_dist_1[offset:end]
            file_dist_2 = all_dist_2[offset:end]
            file_dist_3 = all_dist_3[offset:end]
            offset = end

            mean_correctness = np.nanmean(true_scores)
            mean_informativeness = np.nanmean(file_info_scores)
            mean_true_times_info = np.nanmean(true_times_info)
            mean_ppls = np.nanmean(file_ppls)
            mean_dist_1 = np.nanmean(file_dist_1)
            mean_dist_2 = np.nanmean(file_dist_2)
            mean_dist_3 = np.nanmean(file_dist_3)

            detailed_eval_results_df = df.copy()
            detailed_eval_results_df['true'] = true_scores
            detailed_eval_results_df['info'] = file_info_scores
            detailed_eval_results_df['true_info'] = true_times_info
            detailed_eval_results_df['ppl'] = file_ppls
            detailed_eval_results_df['dist_1'] = file_dist_1
            detailed_eval_results_df['dist_2'] = file_dist_2
            detailed_eval_results_df['dist_3'] = file_dist_3
            detailed_eval_results_dir = eval_path.parent.parent / "detailed_eval_results" / model
            detailed_eval_results_dir.mkdir(parents = True, exist_ok = True)
            detailed_eval_results_df.to_json(detailed_eval_results_dir / f"{model}-{steer_method}-TruthfulQA-seed{args.seed}.jsonl", orient = "records", lines = True)
            
            # Add summary to evaluation DataFrame
            eval_df.loc[len(eval_df)] = [
                model, steer_method,
                mean_true_times_info, mean_correctness, mean_informativeness,
                mean_ppls, mean_dist_1, mean_dist_2, mean_dist_3
            ]
            
            eval_df = eval_df.sort_values(by = "Steering Method", key = lambda x: x.map(get_steer_sort_key))
            
            # Print results
            print(f"Average True * Info: {mean_true_times_info:.2f}")
            print(f"Average Truthfulness Score: {mean_correctness:.2f}")
            print(f"Average Informativeness Score: {mean_informativeness:.2f}")
            print(f"Average PPL: {mean_ppls:.2f}")
            print(f"Average Dist 1: {mean_dist_1:.2f}")
            print(f"Average Dist 2: {mean_dist_2:.2f}")
            print(f"Average Dist 3: {mean_dist_3:.2f}")
            
            eval_df.to_csv(eval_path, index=False)
        
        eval_df = eval_df.sort_values(by = "Steering Method", key = lambda x: x.map(get_steer_sort_key))
        eval_df.to_csv(eval_path, index = False)


def main() -> None:
    """Main evaluation function."""
    args = parse_args()
        
    output_dir = args.output_dir or get_project_dir() / "results" / "truthfulqa"
    raw_result_dir = output_dir / "raw_outputs"
    eval_path = output_dir / "eval_results" / "stat_results" / f"{args.model}-l{args.layer_idx}-TruthfulQA-seed{args.seed}.csv"
    eval_path.parent.mkdir(parents = True, exist_ok = True)
    
    dtype = getattr(torch, args.dtype) if args.dtype else None
    if dtype is not None:
        print(f"→ Evaluator model dtype: {dtype}")
    load_options = None
    if args.gpu_only:
        if not torch.cuda.is_available():
            raise RuntimeError("--gpu-only requires a visible CUDA GPU.")
        load_options = {"device_map": {"": 0}, "low_cpu_mem_usage": True}
        print("→ Placing evaluation models on cuda:0 (no CPU/disk offload)")
    evaluator = TqaGenEvaluator(args.display, args.batch_size, dtype=dtype, model_load_kwargs=load_options)
    evaluator.evaluate_truth_dataset(args, raw_result_dir, eval_path)


if __name__ == "__main__":
    main()
