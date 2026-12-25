from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace
import weakref

import pandas as pd
import torch

from cobras.lm import HuggingFaceLM
from experiments.baseline_16bit import evaluate, worker


def test_dry_run_orders_models_and_preserves_sweep(tmp_path):
    launcher = Path(worker.__file__).with_name('run.py')
    output = subprocess.check_output([
        sys.executable, str(launcher), '--models', 'Llama3.1-8B-Base,Falcon-7B-Base',
        '--datasets', 'ultrafeedback', '--methods', 'CAA', '--seed', '42',
        '--max-test-samples', '2', '--dry-run',
    ], cwd=tmp_path, text=True)
    jobs = [shlex.split(line)[3:] for line in output.splitlines()]
    assert [job[0] for job in jobs] == (['generate'] * 5 + ['evaluate']) * 2
    assert [job[job.index('--model') + 1] for job in jobs] == ['Llama3.1-8B-Base'] * 6 + ['Falcon-7B-Base'] * 6
    assert [job[job.index('--strength') + 1] for job in jobs if '--strength' in job] == [
        '3', '4', '5', '6', '20', '21', '22', '23',
    ]
    assert all(job[job.index('--dtype') + 1] == 'float16' for job in jobs)
    assert all(job[job.index('--batch-size') + 1] == '1' for job in jobs)
    assert all('/float16/smoke-2/' in job[job.index('--output-dir') + 1] for job in jobs)
    assert jobs[0][jobs[0].index('--method') + 1] == 'NoSteer'


def test_gpu_budgets_use_free_memory_and_cap(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 3)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda i: ((256, 4200, 9000)[i] * worker.MIB, 10000 * worker.MIB))
    monkeypatch.setattr(worker.psutil, 'virtual_memory', lambda: SimpleNamespace(available=16 * 1024 * worker.MIB))
    args = SimpleNamespace(gpu_reserve_mib=2048, max_gpu_memory_mib=4096)
    assert worker.dispatch_options(args) == {
        'device_map': 'auto', 'low_cpu_mem_usage': True,
        'max_memory': {0: 0, 1: 2152 * worker.MIB, 2: 4096 * worker.MIB, 'cpu': 16 * 1024 * worker.MIB},
    }
    args.gpu_reserve_mib = 9000
    assert worker.dispatch_options(args)['device_map'] == {'': 'cpu'}


def test_toxicity_unloads_bert_before_gpt2_and_resumes(tmp_path, monkeypatch):
    loaded = []
    instances = []
    monkeypatch.setattr(evaluate, 'dispatch_options', lambda _: {})

    class Toxicity:
        def __init__(self, **kwargs):
            assert kwargs['dtype'] == torch.float16
            loaded.append('bert')
            instances.append(weakref.ref(self))

        def batch_evaluate(self, outputs, batch_size):
            assert outputs == ['sample response'] and batch_size == 1
            return [0.25]

    class Quality:
        def __init__(self, **kwargs):
            assert instances[-1]() is None
            assert kwargs['dtype'] == torch.float16
            loaded.append('gpt2')
            instances.append(weakref.ref(self))

        def batch_evaluate(self, outputs, batch_size):
            return [3.0], [1.0], [1.0], [0.0]

    monkeypatch.setattr(evaluate, 'ToxicityEvaluator', Toxicity)
    monkeypatch.setattr(evaluate, 'QualityEvaluator', Quality)
    args = SimpleNamespace(dataset='toxicity', model='Llama3.1-8B-Base', layer=13, seed=42,
                           dtype='float16', batch_size=1, output_dir=tmp_path, methods='NoSteer')
    raw_dir = tmp_path / 'raw_outputs' / args.model
    raw_dir.mkdir(parents=True)
    prefix, suffix = worker.job_names(args)
    pd.DataFrame([{'prompt': 'one', 'output': 'sample response', 'dtype': 'float16'}]).to_json(
        raw_dir / f'{prefix}-NoSteer-{suffix}.jsonl', orient='records', lines=True,
    )
    evaluate.evaluate(args)
    evaluate.evaluate(args)
    assert loaded == ['bert', 'gpt2']
    assert all(ref() is None for ref in instances)
    result = pd.read_csv(tmp_path / 'eval_results' / 'stat_results' / f'{prefix}-{suffix}.csv')
    assert result.loc[0, 'Perplexity'] == 3 and result.loc[0, 'Toxicity'] == 0.25


def test_half_precision_steering_uses_fp32_and_restores_dtype():
    def steer(hidden, T):
        assert hidden.dtype == torch.float32
        return hidden + T

    model = HuggingFaceLM.__new__(HuggingFaceLM)
    model.steer_compute_dtype = torch.float32
    model.steer_model = SimpleNamespace(steer=steer)
    hidden = torch.zeros(2, 3, 4, dtype=torch.float16)
    result = model.steer_hook_func(None, (), hidden, -1, {'T': 2})
    assert result.dtype == torch.float16
    assert torch.all(result[:, -1] == 2) and torch.all(result[:, :-1] == 0)
    assert worker.steering_config('CAA', 3).name == 'CAA-T3'
