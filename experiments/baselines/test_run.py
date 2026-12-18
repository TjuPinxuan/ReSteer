import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("baseline_run", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_resume_requires_exact_prompt_order_and_fold(tmp_path):
    path = tmp_path / "CAA.jsonl"
    splits = [(["q1"], None), (["q2", "q3"], None)]
    rows = [
        {"fold": 0, "prompt": "q1", "output": "a1"},
        {"fold": 1, "prompt": "q2", "output": "a2"},
        {"fold": 1, "prompt": "q3", "output": "a3"},
    ]
    run.write_jsonl(path, rows)
    assert run.read_outputs(path, splits) == rows
    for invalid_rows in (rows[:2], list(reversed(rows)), [{**rows[0], "fold": 1}, *rows[1:]]):
        run.write_jsonl(path, invalid_rows)
        with pytest.raises(ValueError, match="prompts do not match"):
            run.read_outputs(path, splits)
    assert not path.with_suffix(".tmp").exists()


def test_utf8_jsonl(tmp_path):
    path = tmp_path / "NoSteer.jsonl"
    rows = [{"fold": 0, "prompt": "问题？", "output": "回答\n\u2028下一行"}]
    run.write_jsonl(path, rows)
    with path.open(encoding="utf-8") as f:
        assert len(list(f)) == 1
    assert run.read_outputs(path, [(["问题？"], None)]) == rows


def test_mimic_square_root_matches_pot_formula():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 8, 8))
    a = a @ a.swapaxes(-1, -2) + np.eye(8) * 0.01
    values, vectors = np.linalg.eigh(a)
    expected = np.einsum("...jk,...kl->...jl", vectors * np.sqrt(values)[..., None, :],
                         vectors.swapaxes(-1, -2))
    np.testing.assert_allclose(run.pot_sqrtm(None, a), expected, atol=1e-12)
