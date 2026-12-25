import argparse
import re
from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from cobras.utils import get_project_dir


ultrafeedback_df_cols = [
    'Model',
    'Steering Method',
    'RM Mean',
    'RM P90',
    'RM Win-Rate vs NoSteer',
]
WIN_RATE = ultrafeedback_df_cols[-1]

steer_methods = [
    "NoSteer", "RepE", "ITI", "CAA", "MiMiC",
    "HPRSteer", "ReControl", "TruthFlowSteer", "LinAcT",
    "BODES", "SphericalSteer"
]
steer_order_map = {val: i for i, val in enumerate(steer_methods)}


def normalize_prompt(prompt: str) -> str:
    """Normalize prompt by removing extra whitespace for matching."""
    normalized = re.sub(r"\s+", " ", prompt.strip())
    return normalized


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
    parser.add_argument("-r", "--reward_model", type = str, default = "Skywork/Skywork-Reward-V2-Llama-3.1-8B")
    parser.add_argument("-b", "--batch_size", type = int, default = 4)
    parser.add_argument("-s", "--seed", type = int, default = 42)
    parser.add_argument("-d", "--display", action = "store_true")
    parser.add_argument("--output-dir", type=Path, help="UltraFeedback directory containing raw_outputs and eval_results")
    return parser.parse_args()


class UltrafeedbackEvaluator:
    def __init__(self, reward_model_name: str = "Skywork/Skywork-Reward-V2-Llama-3.1-8B", device: str = "auto"):
        self.reward_model_name = reward_model_name
        self.device = device

    def _load_reward_model(self):
        print(f"Loading reward model: {self.reward_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.reward_model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.reward_model_name,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        )
        self.model.eval()

    @torch.no_grad()
    def evaluate_with_reward_model(
        self,
        prompts: list[str],
        outputs: list[str],
        batch_size: int = 4
    ) -> list[float]:
        """Evaluate responses with reward model."""
        if not hasattr(self, "model"):
            self._load_reward_model()
        rewards = []

        for i in tqdm(range(0, len(prompts), batch_size), desc="Evaluating with RM"):
            batch_prompts = prompts[i:i + batch_size]
            batch_outputs = outputs[i:i + batch_size]

            # Build inputs for each sample (following original implementation)
            batch_encodings = []
            for prompt, output in zip(batch_prompts, batch_outputs):
                # Format with chat template if available
                if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
                    try:
                        text = self.tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": output}],
                            tokenize=False,
                            add_generation_prompt=False
                        )
                    except Exception:
                        # Fallback if chat template fails
                        text = f"User: {prompt}\nAssistant: {output}"
                else:
                    # Use simple format for models without chat template
                    text = f"User: {prompt}\nAssistant: {output}"

                enc = self.tokenizer(text, truncation=True, max_length=2048, return_tensors="pt")
                batch_encodings.append(enc)

            # Pad sequences
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [enc["input_ids"].squeeze(0) for enc in batch_encodings],
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id
            )
            attention_mask = torch.nn.utils.rnn.pad_sequence(
                [enc["attention_mask"].squeeze(0) for enc in batch_encodings],
                batch_first=True,
                padding_value=0
            )

            # Move to device
            input_ids = input_ids.to(self.model.device)
            attention_mask = attention_mask.to(self.model.device)

            # Get rewards
            model_outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

            # Handle different reward model output formats
            if hasattr(model_outputs, 'score'):
                # If model returns a score attribute (some reward models)
                batch_rewards = model_outputs.score.float().cpu().tolist()
                if isinstance(batch_rewards, float):
                    batch_rewards = [batch_rewards]
            elif hasattr(model_outputs, 'logits'):
                # Standard logits output
                if model_outputs.logits.shape[-1] == 1:
                    # Single score per sample
                    batch_rewards = model_outputs.logits.squeeze(-1).float().cpu().tolist()
                else:
                    # Multiple classes - use softmax on last class (positive class)
                    batch_rewards = model_outputs.logits.softmax(-1)[:, -1].float().cpu().tolist()

                if isinstance(batch_rewards, float):
                    batch_rewards = [batch_rewards]
            else:
                # Direct output case
                batch_rewards = model_outputs.float().cpu().tolist()
                if isinstance(batch_rewards, float):
                    batch_rewards = [batch_rewards]

            rewards.extend(batch_rewards)

        return rewards

    def reward_model_win_rate(
        self,
        prompts: list[str],
        cand_a: list[str],
        cand_b: list[str],
        batch_size: int = 8
    ) -> float:
        """Compare two candidate lists A vs B on the same prompts; return A win-rate."""
        s_a = self.evaluate_with_reward_model(prompts, cand_a, batch_size=batch_size)
        s_b = self.evaluate_with_reward_model(prompts, cand_b, batch_size=batch_size)
        return self.win_rate_from_scores(s_a, s_b)

    @staticmethod
    def win_rate_from_scores(s_a, s_b) -> float:
        # Count wins and ties (for self-comparison)
        wins = 0
        ties = 0
        for a, b in zip(s_a, s_b, strict=True):
            if a > b:
                wins += 1
            elif a == b:
                ties += 1

        # Ties count as 0.5 wins (standard convention)
        total_wins = wins + 0.5 * ties
        return total_wins / len(s_a) if s_a else 0.0

    def parse_file_info(self, file_path: Path) -> tuple[str, str]:
        match = re.fullmatch(r"(.+-l\d+)-(.+)-(?:TruthfulQA|UltrafeedbackBinarized|RealToxicityPrompts)-seed\d+", file_path.stem)
        if match is None:
            raise ValueError(f"Unexpected filename: {file_path.name}")
        return match.group(1), match.group(2)

    def load_existing_results(self, eval_path: Path, columns: list[str]) -> pd.DataFrame:
        if eval_path.exists():
            return pd.read_csv(eval_path, float_precision="round_trip")
        return pd.DataFrame(columns = columns)

    @staticmethod
    def read_outputs(path: Path) -> pd.DataFrame:
        return pd.read_json(path, lines=True, dtype={"prompt": str, "output": str},
                            convert_dates=False, precise_float=True)

    def scores_for_file(self, df: pd.DataFrame, detailed_path: Path, batch_size: int) -> list[float]:
        if detailed_path.is_file():
            cached = self.read_outputs(detailed_path)
            if (
                {"prompt", "output", "reward"}.issubset(cached.columns)
                and df[["prompt", "output"]].equals(cached[["prompt", "output"]])
                and pd.api.types.is_numeric_dtype(cached["reward"])
                and np.isfinite(cached["reward"].to_numpy(dtype=float)).all()
            ):
                return cached["reward"].tolist()
        rewards = self.evaluate_with_reward_model(df.prompt.tolist(), df.output.tolist(), batch_size)
        detailed_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = detailed_path.with_suffix(".tmp")
        df.assign(reward=rewards).to_json(temporary, orient="records", lines=True, double_precision=15)
        temporary.replace(detailed_path)
        return rewards

    def evaluate_ultrafeedback_dataset(
        self,
        args: argparse.Namespace,
        raw_result_dir: Path,
        eval_path: Path,
    ) -> None:
        eval_df = self.load_existing_results(eval_path, ultrafeedback_df_cols)
        if WIN_RATE not in eval_df:
            eval_df[WIN_RATE] = np.nan
        prefix = f"{args.model}-l{args.layer_idx}"
        suffix = f"UltrafeedbackBinarized-seed{args.seed}.jsonl"
        model_dir = raw_result_dir / args.model
        pattern = f"{prefix}-*-{suffix}"
        # Prefer the generator's layout. Only fall back for a wholly flat export.
        files = sorted(model_dir.glob(pattern)) or sorted(raw_result_dir.glob(pattern))
        if not files:
            print(f"No UltraFeedback outputs matching {pattern} in {model_dir} or {raw_result_dir}")
            return
        nosteer_file = files[0].parent / f"{prefix}-NoSteer-{suffix}"
        nosteer_df = self.read_outputs(nosteer_file) if nosteer_file.is_file() else None
        if nosteer_df is None or nosteer_df.empty:
            print(f"Warning: NoSteer baseline missing or empty at {nosteer_file}")
            nosteer_df = None
        nosteer_rewards = None
        nosteer_outputs = {} if nosteer_df is None else dict(
            zip(nosteer_df.prompt.map(normalize_prompt), nosteer_df.output, strict=True)
        )
        detail_dir = eval_path.parent.parent / "detailed_eval_results" / prefix

        for file_path in files:
            model, steer_method = self.parse_file_info(file_path)
            method_rows = eval_df["Steering Method"].eq(steer_method)
            missing = method_rows & eval_df[WIN_RATE].isna()
            existing = method_rows.any()
            if existing and (not missing.any() or (nosteer_df is None and steer_method != "NoSteer")):
                continue
            print(f"Evaluating {model} with {steer_method} on UltrafeedbackBinarized ...")
            df = nosteer_df if file_path == nosteer_file else self.read_outputs(file_path)
            if df is None or df.empty:
                print(f"Warning: Skipping empty output {file_path}")
                continue
            rewards = None
            if not existing:
                rewards = self.scores_for_file(df, detail_dir / file_path.name, args.batch_size)

            # Win-rate vs NoSteer
            rm_win_vs_nosteer = float('nan')
            if steer_method == "NoSteer":
                nosteer_rewards = rewards
                rm_win_vs_nosteer = 0.5
            elif nosteer_df is not None:
                if len(nosteer_outputs) == len(nosteer_df) and df.prompt.equals(nosteer_df.prompt):
                    # Identical prompts and batch order: reuse the single-response rewards.
                    if nosteer_rewards is None:
                        nosteer_rewards = self.scores_for_file(nosteer_df, detail_dir / nosteer_file.name, args.batch_size)
                    if rewards is None:
                        rewards = self.scores_for_file(df, detail_dir / file_path.name, args.batch_size)
                    rm_win_vs_nosteer = self.win_rate_from_scores(rewards, nosteer_rewards)
                else:
                    pairs = [(p, out, nosteer_outputs[key]) for p, out in zip(df.prompt, df.output, strict=True)
                             if (key := normalize_prompt(p)) in nosteer_outputs]
                    if pairs:
                        prompts, current, reference = map(list, zip(*pairs))
                        rm_win_vs_nosteer = self.reward_model_win_rate(prompts, current, reference, args.batch_size)
                    else:
                        print("Warning: No matching NoSteer outputs found")

            if existing:
                if pd.isna(rm_win_vs_nosteer):
                    continue
                eval_df.loc[missing, WIN_RATE] = rm_win_vs_nosteer
            else:
                eval_df.loc[len(eval_df)] = [
                    model, steer_method, np.nanmean(rewards), float(np.quantile(rewards, 0.90)), rm_win_vs_nosteer
                ]
            print(f"RM Win-Rate vs NoSteer: {rm_win_vs_nosteer:.4f}")
            temporary = eval_path.with_suffix(".tmp")
            eval_df.sort_values(by="Steering Method", key=lambda x: x.map(get_steer_sort_key)).to_csv(temporary, index=False)
            temporary.replace(eval_path)


def main() -> None:
    """Main evaluation function."""
    args = parse_args()

    output_dir = args.output_dir or get_project_dir() / "results" / "ultrafeedback"
    raw_result_dir = output_dir / "raw_outputs"
    eval_path = output_dir / "eval_results" / "stat_results" / f"{args.model}-l{args.layer_idx}-UltrafeedbackBinarized-seed{args.seed}.csv"
    eval_path.parent.mkdir(parents = True, exist_ok = True)

    evaluator = UltrafeedbackEvaluator(args.reward_model, device="auto")
    evaluator.evaluate_ultrafeedback_dataset(args, raw_result_dir, eval_path)


if __name__ == "__main__":
    main()
