from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


spec = spec_from_file_location(
    "loss_weight_grid_search",
    Path(__file__).resolve().parents[1] / "paper_experient/truthfulqa_loss_weight_grid_search/run.py",
)
grid = module_from_spec(spec)
spec.loader.exec_module(grid)


def test_each_seed_draws_20_and_splits_into_two_folds():
    sources = {("pos", fold): [{"question": str(i)} for i in range(100 * fold, 100 * (fold + 1))]
               for fold in (0, 1)}
    samples = []
    for seed in (42, 43, 44):
        pool_size, folds = grid.sampled_folds(sources, seed)
        assert pool_size == 200
        assert tuple(map(len, folds)) == (10, 10)
        assert len(set(folds[0] + folds[1])) == 20
        assert grid.sampled_folds(sources, seed) == (pool_size, folds)
        samples.append(set(folds[0] + folds[1]))
    assert all(samples[a] != samples[b] for a, b in ((0, 1), (0, 2), (1, 2)))


def test_aggregate_matches_weights_not_grid_id_or_rank():
    target = grid.WEIGHTS[-1]

    def ranking(weights, peak):
        return [
            dict(grid_id=i, **config, **dict.fromkeys(grid.METRICS, peak if config == target else 0.1))
            for i, config in enumerate(weights, 1)
        ]

    rows = grid.aggregate_rankings({
        42: ranking(grid.WEIGHTS, 0.5),
        43: ranking(reversed(grid.WEIGHTS), 0.6),
        44: ranking(grid.WEIGHTS[1:] + grid.WEIGHTS[:1], 0.7),
    })
    assert len(rows) == 175
    assert rows[0]["rank"] == 1
    assert grid.weight_key(rows[0]) == grid.weight_key(target)
    assert rows[0]["True * Info mean"] == pytest.approx(0.6)
    assert rows[0]["True * Info std"] == pytest.approx(0.1)
