import csv
from pathlib import Path
import runpy

import pytest
import torch

HERE = Path(__file__).parent
evaluator = runpy.run_path(str(HERE / "evaluate.py"))
plotter = runpy.run_path(str(HERE / "plot.py"))


def test_vector_metrics_zero_and_parallel():
    cos, err = evaluator["vector_metrics"](
        torch.tensor([[0., 0.], [2., 0.], [-1., 0.]]),
        torch.tensor([[1., 0.]]).expand(3, -1),
    )
    torch.testing.assert_close(cos, torch.tensor([0., 1., -1.]))
    torch.testing.assert_close(err, torch.tensor([1., 1., 0.]))


def test_diagnostics_aggregate_cartesian_pairs_per_question():
    data = (torch.tensor([[2., 0.], [3., 0.]]), torch.tensor([[1., 0.]]),
            [(0, "question", [0, 1], [0])])
    predictions = {method: torch.tensor([[1., 0.]])
                   for method in ("ODESteer", "L2S", "ReSteer")}
    rows = evaluator["diagnose"](0, "Train", data, predictions)
    assert len(rows) == 4 and all(r["num_pairs"] == 2 for r in rows)
    assert rows[0]["cosine_similarity"] == 0 and rows[0]["magnitude_relative_error"] == 1
    assert rows[-1]["cosine_similarity"] == 1 and rows[-1]["magnitude_relative_error"] == .25


def test_plot_rejects_missing_method_rows(tmp_path):
    path = tmp_path / "diagnostics.csv"
    headers = evaluator["FIELDS"]
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows([headers, (0, "Train", "NoSteer", 0, 2, 0, 1)])
    with pytest.raises(ValueError, match="same questions"):
        plotter["load_groups"](path)


def test_official_rerun_replaces_only_matching_l2s_rows(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    from official_l2s import merge_rows

    old = [
        dict(fold="0", split="Train", q_idx="4", num_pairs="3", method="L2S",
             cosine_similarity=".7"),
        dict(fold="0", split="Train", q_idx="4", num_pairs="3", method="ReSteer",
             cosine_similarity=".5"),
    ]
    new = dict(old[0], fold=0, q_idx=4, num_pairs=3, cosine_similarity=.2)
    assert merge_rows(old, [new]) == [new, old[1]]
    with pytest.raises(ValueError, match="exactly"):
        merge_rows(old, [dict(new, num_pairs=2)])


def test_matched_rounds_merge_and_draw_on_one_axes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    from resteer_rounds import merge_rounds

    def row(method, split):
        return dict(fold=0, split=split, q_idx=4, num_pairs=3, method=method,
                    cosine_similarity=.2, magnitude_relative_error=.6)

    base = [row(m, s) for m in plotter["COLORS"] for s in plotter["MARKERS"]]
    extra = [row(m, s) for m in plotter["SWEEP"] for s in plotter["MARKERS"]]
    with pytest.raises(ValueError, match="T=5"):
        merge_rounds(base, extra[:-1])
    merged = merge_rounds(base, extra)
    assert merged[:len(base)] == base
    assert merge_rounds(merged, extra) == merged
    csv_path = tmp_path / "rounds.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=evaluator["FIELDS"])
        writer.writeheader()
        writer.writerows(merged)

    fig = plotter["draw"](plotter["load_groups"](csv_path), official_l2s=True)
    (ax,) = fig.axes
    labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert {"ReSteer T=1", "ReSteer T=3", "ReSteer T=5", "Train", "Test"} <= labels
    fig.savefig(tmp_path / "rounds.png")
    plotter["plt"].close(fig)
