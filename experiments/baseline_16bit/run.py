"""Run the baseline sweep with 16-bit weights and one model at a time."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run import BASELINES, LAYERS, STRENGTHS, TASKS  # noqa: E402


def csv_values(value):
    return list(dict.fromkeys(item.strip() for item in value.split(',')))


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', '--models', dest='models', type=csv_values,
                        default='Llama3.1-8B-Base', help='Comma-separated models, run in order')
    parser.add_argument('--datasets', type=csv_values, default=','.join(TASKS))
    parser.add_argument('--methods', type=csv_values, default=','.join(BASELINES))
    parser.add_argument('--seeds', '--seed', type=csv_values, default='42,43,44')
    parser.add_argument('--dtype', choices=('float16', 'bfloat16'), default='float16')
    parser.add_argument('--batch-size', type=positive, default=1, help='Generation batch size')
    parser.add_argument('--eval-batch-size', type=positive, default=1)
    parser.add_argument('--gpu-reserve-mib', type=positive, default=2048)
    parser.add_argument('--max-gpu-memory-mib', type=positive, help='Optional per-GPU weight budget')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data', help='Prepared datasets and activations root')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results' / 'baseline_16bit')
    parser.add_argument('--max-test-samples', type=positive, help='Smoke-test cap per split; uses separate results')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--skip-eval', action='store_true')
    mode.add_argument('--eval-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    for name, values, choices in (('model', args.models, LAYERS), ('dataset', args.datasets, TASKS),
                                  ('method', args.methods, BASELINES)):
        if unknown := set(values) - set(choices):
            parser.error(f'Unknown {name}: {sorted(unknown)}; choose from {list(choices)}')
    try:
        seeds = list(dict.fromkeys(int(seed) for seed in args.seeds))
        if any(not 0 <= seed < 2**32 - 1 for seed in seeds):
            raise ValueError
    except ValueError:
        parser.error('Seeds must be integers in [0, 4294967294]')

    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve() / args.dtype
    if args.max_test_samples is not None:
        output_dir /= f'smoke-{args.max_test_samples}'
    paths = [str(ROOT / 'src'), str(ROOT)]
    if os.environ.get('PYTHONPATH'):
        paths.append(os.environ['PYTHONPATH'])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))

    def call(*parts):
        cmd = [sys.executable, '-u', str(HERE / 'worker.py'), *map(str, parts)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)

    for model in args.models:
        for dataset in args.datasets:
            methods = args.methods.copy()
            if dataset == 'ultrafeedback' and 'NoSteer' not in methods:
                methods.insert(0, 'NoSteer')
            for seed in seeds:
                common = ['--model', model, '--dataset', dataset, '--layer', LAYERS[model],
                          '--seed', seed, '--dtype', args.dtype, '--output-dir', output_dir / dataset,
                          '--gpu-reserve-mib', args.gpu_reserve_mib]
                if args.max_gpu_memory_mib is not None:
                    common += ['--max-gpu-memory-mib', args.max_gpu_memory_mib]
                if not args.eval_only:
                    for method in methods:
                        strengths = [None] if method in ('NoSteer', 'SphericalSteer') else STRENGTHS[model]
                        for strength in strengths:
                            extra = ['--strength', strength] if strength is not None else []
                            if args.max_test_samples is not None:
                                extra += ['--max-test-samples', args.max_test_samples]
                            call('generate', *common, '--data-dir', data_dir, '--method', method,
                                 '--batch-size', args.batch_size, *extra)
                if not args.skip_eval:
                    call('evaluate', *common, '--batch-size', args.eval_batch_size, '--methods', ','.join(methods))


if __name__ == '__main__':
    main()
