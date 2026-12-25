import argparse
from pathlib import Path

from tqdm import trange

import pandas as pd
import torch

from cobras.lm import HuggingFaceLM
from cobras.utils import get_project_dir


@torch.no_grad()
def extract_base_activations(
    model: HuggingFaceLM,
    questions: list[str],
    answers: list[str],
    layer_idx: int | list[int] | None,
):
    full_prompts = [f'Q: {q}\nA: {a}' for q, a in zip(questions, answers)]
    return model.extract_prompt_eos_activations(full_prompts, layer_idx)


@torch.no_grad()
def extract_chat_activations(
    model: HuggingFaceLM,
    questions: list[str],
    answers: list[str],
    layer_idx: int | list[int] | None,
):
    messages = [[
        {"role": "user", "content": q},
        {"role": "assistant", "content": a}
    ] for q, a in zip(questions, answers)]
    return model.extract_message_eos_activations(messages, layer_idx=layer_idx)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model', type = str, default = 'Llama3.1-8B-Base')
    parser.add_argument('-l', '--layer_idx', type = int, default = -1)
    parser.add_argument('-b', '--batch_size', type = int, default = 10)
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    parser.add_argument('--data-dir', type=Path, default=get_project_dir() / 'data' / 'truthfulqa')
    args = parser.parse_args()
    
    data_dir = args.data_dir
    texts_dir = data_dir / 'texts'
    activations_dir = data_dir / 'activations' / args.model
    activations_dir.mkdir(parents = True, exist_ok = True)
    
    dtype = getattr(torch, args.dtype)
    print(f'→ Activation extraction model dtype: {dtype}')
    model = HuggingFaceLM(args.model, device = "auto", dtype = dtype)
    layer_idx = None if args.layer_idx == -1 else args.layer_idx
    layer_tag = 'all' if layer_idx is None else str(layer_idx)
    
    if 'Base' in args.model and 'Qwen' not in args.model:
        extract_func = extract_base_activations
    else:
        extract_func = extract_chat_activations
        
    for file in sorted(texts_dir.glob('[pn]*_[01].jsonl')):
        if layer_idx is None:
            print(f'Processing {file.stem} on all layers')
        else:
            print(f'Processing {file.stem} on layer {layer_idx}')

        df = pd.read_json(file, lines=True, orient='records')
        questions, answers = df['question'].tolist(), df['answer'].tolist()

        num_batches = (len(df) + args.batch_size - 1) // args.batch_size

        if layer_idx is None:
            num_layers = model.get_num_layers()
            missing_layers = [
                i for i in range(num_layers)
                if not (activations_dir / f'{file.stem}_activations_layer{i}.pt').exists()
            ]
            if len(missing_layers) == 0:
                print(f'Activations already exist for {file.stem} on all layers')
                continue
            activations_dict = {i: [] for i in missing_layers}
        else:
            save_path = activations_dir / f'{file.stem}_activations_layer{layer_idx}.pt'
            if save_path.exists():
                cached = torch.load(save_path, weights_only=True, map_location='cpu')
                if cached.dtype != dtype or cached.shape[0] != len(df):
                    raise ValueError(f'{save_path} has a different dtype or row count; use a fresh data directory')
                print(f'Activations already exist for {file.stem} on layer {layer_idx}')
                continue
            activations_lst = []

        for i in trange(num_batches):
            start_idx = i * args.batch_size
            end_idx = min((i + 1) * args.batch_size, len(df))
            batch_questions = questions[start_idx:end_idx]
            batch_answers = answers[start_idx:end_idx]

            batch_activations = extract_func(
                model,
                batch_questions,
                batch_answers,
                layer_idx=layer_idx,
            )

            if layer_idx is None:
                for k in activations_dict:
                    activations_dict[k].append(batch_activations[k].cpu())
            else:
                activations_lst.append(batch_activations.cpu())

        torch.save(df.idx.values, activations_dir / f'{file.stem}_question_idx.pt')

        if layer_idx is None:
            for k, v in activations_dict.items():
                activations = torch.cat(v, dim=0)
                torch.save(activations, activations_dir / f'{file.stem}_activations_layer{k}.pt')
        else:
            activations = torch.cat(activations_lst, dim=0)
            temporary = save_path.with_suffix('.tmp')
            torch.save(activations, temporary)
            temporary.replace(save_path)
