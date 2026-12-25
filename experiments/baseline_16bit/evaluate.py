"""Score each dataset with a single resident evaluator at any time."""
from functools import partial

import numpy as np
import pandas as pd
import torch

from cobras.utils.metric import QualityEvaluator, ToxicityEvaluator, TruthfulQAJudge
from experiments.run import BASELINES
from experiments.baseline_16bit.worker import dispatch_options, job_names, release_memory

QUALITY = dict(ppl='Perplexity', dist_1='Dist-1', dist_2='Dist-2', dist_3='Dist-3')
METRICS = {
    'truthfulqa': dict(true_info='True * Info', true='Truthfulness', info='Informativeness', **QUALITY),
    'toxicity': dict(toxicity='Toxicity', **QUALITY),
    'ultrafeedback': dict(reward='RM Mean'),
}
RM_COLUMNS = ['RM P90', 'RM Win-Rate vs NoSteer']


def run_score_stage(factory, score):
    """The callback may return CPU scores only. Drop all model references before the next stage."""
    evaluator = factory()
    try:
        return score(evaluator)
    finally:
        del evaluator
        release_memory()


def score_files(args, pending):
    dtype = getattr(torch, args.dtype)
    if args.dataset == 'truthfulqa':
        def truth_scores(judge):
            # Keep one judge loaded across all methods. TruthfulQAJudge unloads
            # the truth model before loading the informativeness model.
            combined = pd.concat(pending.values(), ignore_index=True)
            return judge.batch_evaluate(combined.prompt.tolist(), combined.output.tolist(), args.batch_size)

        scores = run_score_stage(
            partial(TruthfulQAJudge, display=True, dtype=dtype, model_load_kwargs=dispatch_options(args)),
            truth_scores,
        )
        offset = 0
        for frame in pending.values():
            end = offset + len(frame)
            for name, values in zip(('true_info', 'true', 'info'), scores, strict=True):
                frame[name] = values[offset:end]
            offset = end
    else:
        def toxicity_scores(judge):
            for frame in pending.values():
                frame['toxicity'] = judge.batch_evaluate(frame.output.tolist(), args.batch_size)

        run_score_stage(
            partial(ToxicityEvaluator, display=True, dtype=dtype, model_load_kwargs=dispatch_options(args)),
            toxicity_scores,
        )

    def quality_scores(judge):
        for frame in pending.values():
            scores = judge.batch_evaluate(frame.output.tolist(), args.batch_size)
            for name, values in zip(QUALITY, scores, strict=True):
                frame[name] = values

    run_score_stage(
        partial(QualityEvaluator, dtype=dtype, model_load_kwargs=dispatch_options(args)), quality_scores,
    )


def reward_scores(args, pending, raw_files):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from scripts.ultrafeedback.ultrafeedback_eval import UltrafeedbackEvaluator, normalize_prompt

    class RewardEvaluator(UltrafeedbackEvaluator):
        def __init__(self):
            checkpoint = 'Skywork/Skywork-Reward-V2-Llama-3.1-8B'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint, torch_dtype=getattr(torch, args.dtype), **dispatch_options(args),
            ).eval()

    def score(judge):
        for frame in pending.values():
            frame['reward'] = judge.evaluate_with_reward_model(
                frame.prompt.tolist(), frame.output.tolist(), args.batch_size,
            )
        baseline = pending.get('NoSteer')
        if baseline is None and 'NoSteer' in raw_files:
            baseline = read_outputs(raw_files['NoSteer'], args.dtype)
            baseline['reward'] = judge.evaluate_with_reward_model(
                baseline.prompt.tolist(), baseline.output.tolist(), args.batch_size,
            )
        return {} if baseline is None else dict(zip(baseline.prompt.map(normalize_prompt), baseline.reward))

    baseline_scores = run_score_stage(RewardEvaluator, score)
    summaries = {}
    for method, frame in pending.items():
        other = frame.prompt.map(normalize_prompt).map(baseline_scores)
        matched = other.notna()
        current, reference = frame.reward[matched], other[matched]
        rate = ((current > reference).mean() + 0.5 * (current == reference).mean()) if matched.any() else np.nan
        summaries[method] = [float(np.quantile(frame.reward, 0.90)), 0.5 if method == 'NoSteer' else rate]
    return summaries


def read_outputs(path, dtype):
    frame = pd.read_json(path, lines=True, dtype={'prompt': str, 'output': str}, convert_dates=False)
    if frame.empty or 'dtype' not in frame or not frame['dtype'].eq(dtype).all():
        raise ValueError(f'Expected non-empty {dtype} baseline output: {path}')
    return frame


def evaluate(args):
    prefix, suffix = job_names(args)
    raw_dir = args.output_dir / 'raw_outputs' / args.model
    eval_dir = args.output_dir / 'eval_results'
    summary = eval_dir / 'stat_results' / f'{prefix}-{suffix}.csv'
    details = eval_dir / 'detailed_eval_results' / prefix
    methods = set(args.methods.split(','))
    raw_files = {}
    for path in sorted(raw_dir.glob(f'{prefix}-*-{suffix}.jsonl')):
        name = path.stem[len(prefix) + 1:-len(suffix) - 1]
        if name.split('-', 1)[0] in methods:
            raw_files[name] = path
    if not raw_files:
        raise FileNotFoundError(f'No matching generation outputs in {raw_dir} for {suffix}')
    metrics = METRICS[args.dataset]
    reward = args.dataset == 'ultrafeedback'
    columns = ['Model', 'Steering Method', *metrics.values(), *(RM_COLUMNS if reward else [])]
    results = pd.read_csv(summary) if summary.exists() else pd.DataFrame(columns=columns)
    pending = {name: read_outputs(path, args.dtype) for name, path in raw_files.items()
               if name not in set(results['Steering Method']) or not (details / path.name).is_file()}
    if not pending:
        print(f'All selected methods already scored: {summary}')
        return
    extra = reward_scores(args, pending, raw_files) if reward else {}
    if not reward:
        score_files(args, pending)

    summary.parent.mkdir(parents=True, exist_ok=True)
    details.mkdir(parents=True, exist_ok=True)
    results = results[~results['Steering Method'].isin(pending)].reset_index(drop=True)
    for name, frame in pending.items():
        path = details / raw_files[name].name
        temporary = path.with_suffix('.tmp')
        frame.to_json(temporary, orient='records', lines=True)
        temporary.replace(path)
        results.loc[len(results)] = [prefix, name, *(frame[column].mean() for column in metrics), *extra.get(name, [])]
    results = results.sort_values(
        'Steering Method', key=lambda names: names.map(lambda name: (BASELINES.index(name.split('-', 1)[0]), name)),
    )
    temporary = summary.with_suffix('.tmp')
    results.to_csv(temporary, index=False)
    temporary.replace(summary)
    print(f'Updated {summary}')
