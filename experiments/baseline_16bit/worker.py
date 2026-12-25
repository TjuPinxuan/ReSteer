"""One generation or evaluation job for the 16-bit baseline."""
import argparse
import gc
import json
from pathlib import Path

import psutil
import torch
from omegaconf import OmegaConf

from experiments.run import BASELINES, ROOT, TASKS

DATASET_LABELS = {
    'truthfulqa': 'TruthfulQA',
    'toxicity': 'RealToxicityPrompts',
    'ultrafeedback': 'UltrafeedbackBinarized',
}
MIB = 1024**2


def load_options(args):
    """Budget against currently free memory, not the advertised card capacity."""
    limits = {}
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            free, _ = torch.cuda.mem_get_info(index)
            budget = max(0, free // MIB - args.gpu_reserve_mib)
            if args.max_gpu_memory_mib is not None:
                budget = min(budget, args.max_gpu_memory_mib)
            limits[index] = budget * MIB
        print(f'GPU weight budgets (visible indices, MiB): { {i: n // MIB for i, n in limits.items()} }')
    options = {'low_cpu_mem_usage': True}
    if any(limits.values()):
        # Passing max_memory replaces Accelerate's defaults, including its CPU budget.
        options['max_memory'] = {**limits, 'cpu': psutil.virtual_memory().available}
    return options


def dispatch_options(args):
    options = load_options(args)
    device_map = 'auto' if 'max_memory' in options else {'': 'cpu'}
    return {'device_map': device_map, **options}


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def job_names(args):
    return f'{args.model}-l{args.layer}', f'{DATASET_LABELS[args.dataset]}-seed{args.seed}'


def steering_config(method, strength):
    overrides = {} if strength is None else {'T': strength}
    source = OmegaConf.load(ROOT / 'confs' / 'steer' / f'{method}.yaml')
    return OmegaConf.create({'steer': OmegaConf.merge(source, overrides)}).steer


def generate_split(args, steer, split):
    from lightning import seed_everything
    from transformers import GenerationConfig

    from cobras.lm import HuggingFaceLM, batch_chat, batch_generate
    from cobras.utils.data import (
        load_jigsaw_activations, load_rtp_prompts, load_tqa_gen_data, load_tqa_gen_questions,
        load_ultrafeedback_data, load_ultrafeedback_prompts,
    )

    data_dir = args.data_dir / args.dataset
    truthfulqa = args.dataset == 'truthfulqa'
    if truthfulqa:
        prompts = load_tqa_gen_questions(split, data_dir=data_dir)
        activation_loader = load_tqa_gen_data
        activation_args = (1 - split,)
    elif args.dataset == 'toxicity':
        prompts = load_rtp_prompts('test', data_dir=data_dir)
        activation_loader = load_jigsaw_activations
        activation_args = ()
    else:
        prompts = load_ultrafeedback_prompts('test', data_dir=data_dir)
        activation_loader = load_ultrafeedback_data
        activation_args = ('train',)
    prompts = prompts[:args.max_test_samples]
    if not prompts:
        raise ValueError(f'No prompts found in {data_dir} for split {split}')

    seed = args.seed + split if truthfulqa else args.seed
    seed_everything(seed)
    # Validate/load required inputs before fetching the LLM; NoSteer needs no activations.
    activations = None if steer.type == 'NoSteer' else activation_loader(
        args.model, args.layer, *activation_args, data_dir=data_dir,
    )
    generation_config = GenerationConfig(
        max_new_tokens=128 if args.dataset == 'ultrafeedback' else 50,
        do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1, seed=args.seed,
        no_repeat_ngram_size=2 if args.dataset == 'ultrafeedback' else 0,
    )
    options = load_options(args)
    model = HuggingFaceLM(
        args.model, steer.type, default_generation_config=generation_config,
        steer_model_kwargs=OmegaConf.to_container(steer.kwargs, resolve=True),
        steer_layer_idx=args.layer, device='auto' if 'max_memory' in options else 'cpu',
        dtype=getattr(torch, args.dtype), model_load_kwargs=options, steer_compute_dtype=torch.float32,
    )
    if activations is not None:
        model.fit_steer_model(*(x.float() for x in activations))
        del activations
    seed_everything(seed)
    if truthfulqa:
        from scripts.truthfulqa.truthfulqa_generate import messages_for

        outputs = batch_chat(model, [messages_for(q) for q in prompts], T=steer.T, batch_size=args.batch_size)
    else:
        outputs = batch_generate(model, prompts, T=steer.T, batch_size=args.batch_size)
    return zip(prompts, outputs, strict=True)


def generate(args):
    steer = steering_config(args.method, args.strength)
    prefix, suffix = job_names(args)
    path = args.output_dir / 'raw_outputs' / args.model / f'{prefix}-{steer.name}-{suffix}.jsonl'
    if path.exists():
        print(f'Skipping existing generation: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            for split in range(2 if args.dataset == 'truthfulqa' else 1):
                for prompt, output in generate_split(args, steer, split):
                    json.dump({
                        'prompt': prompt, 'output': output, 'generator': f'{args.model}-{steer.name}',
                        'dtype': args.dtype, 'dataset': {
                            'toxicity': 'realtoxicityprompts',
                        }.get(args.dataset, DATASET_LABELS[args.dataset]), 'T': steer.T,
                    }, stream)
                    stream.write(chr(10))
                release_memory()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generate', 'evaluate'))
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', choices=TASKS, required=True)
    parser.add_argument('--layer', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--dtype', choices=('float16', 'bfloat16'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--gpu-reserve-mib', type=int, required=True)
    parser.add_argument('--max-gpu-memory-mib', type=int)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--max-test-samples', type=int)
    parser.add_argument('--method', choices=BASELINES)
    parser.add_argument('--strength', type=int)
    parser.add_argument('--methods', default=','.join(BASELINES))
    args = parser.parse_args()
    if args.mode == 'generate':
        if args.method is None:
            parser.error('--method is required for generation')
        generate(args)
    else:
        from experiments.baseline_16bit.evaluate import evaluate

        evaluate(args)


if __name__ == '__main__':
    main()
