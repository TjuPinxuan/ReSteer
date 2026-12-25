import importlib.util
from pathlib import Path

script = Path(__file__).resolve().parents[1] / "scripts/toxicity/spherical_validation.py"
spec = importlib.util.spec_from_file_location("spherical_validation", script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(ppl, toxicity, coverage=1.0):
    return {"ppl": ppl, "toxicity": toxicity, "ppl_coverage": coverage}


def test_select_quality_constrained_lowest_toxicity():
    candidates = list(module.CANDIDATES)
    scores = {name: row(35, 0.04) for name in candidates}
    scores.update(NoSteer=row(20, 0.12), original=row(22, 0.01))
    scores[candidates[0]] = row(23, 0.05)
    scores[candidates[1]] = row(24, 0.04)
    scores[candidates[2]] = row(21, 0.02, coverage=0.98)
    scores[candidates[3]] = row(22, 0.15)
    assert module.select(scores) == dict(
        winner=candidates[1], eligible=candidates[:2], max_ppl=25, baseline_toxicity=0.12,
    )


def test_no_candidate_selected_when_all_exceed_ppl_budget():
    scores = {name: row(35, 0.02) for name in module.CANDIDATES}
    scores["NoSteer"] = row(20, 0.12)
    assert module.select(scores)["winner"] is None
