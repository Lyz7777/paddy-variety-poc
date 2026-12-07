"""Smoke tests for the deployed model. Run from the repo root:  python tests/test_smoke.py

They check what can break a deployment: integrity, loading in a fresh process without the
notebook (and without imbalanced-learn), input validation, and that the served model gives
exactly the Phase 4 test result.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paddy_utils import DOMAINS, FEATURES, LABELS, load_model, predict, validate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_integrity_and_load():
    model, card = load_model(verify=True)
    assert list(model.classes_) == [0, 1, 2]
    assert "imblearn" not in sys.modules, "inference must not need imbalanced-learn"
    return model, card


def test_full_domain(model):
    grid = pd.DataFrame(list(itertools.product(range(1, 7), DOMAINS["agriblock"], DOMAINS["soil_type"], DOMAINS["nursery"])),
                        columns=FEATURES)
    out = predict(model, grid)
    assert len(grid) == 144
    probs = out[[f"p_{l}" for l in LABELS]].to_numpy()
    assert np.allclose(probs.sum(1), 1.0)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_validation():
    bad = pd.DataFrame([
        {"hectares": 3, "agriblock": "Cuddalore", "soil_type": "clay", "nursery": "wet"},
        {"hectares": 9, "agriblock": "Cuddalore", "soil_type": "clay", "nursery": "wet"},
        {"hectares": 2, "agriblock": "Popayan", "soil_type": "clay", "nursery": "wet"},
        {"hectares": 2.5, "agriblock": "Panruti", "soil_type": "sand", "nursery": "dry"},
    ])
    ok, rejected = validate(bad)
    assert len(ok) == 1 and len(rejected) == 3


def test_reproduces_phase4(model, card):
    test = pd.read_csv(ROOT / "data" / "test_set.csv")
    pred = model.predict(test[FEATURES])
    y = test["variety"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    recalls = [(pred[y == k] == k).mean() for k in range(3)]
    bal_acc = float(np.mean(recalls))
    expected = card["evaluation"]["test"]["balanced_accuracy"]
    assert abs(bal_acc - expected) < 5e-4, (bal_acc, expected)
    return bal_acc


if __name__ == "__main__":
    model, card = test_integrity_and_load()
    test_full_domain(model)
    test_validation()
    ba = test_reproduces_phase4(model, card)
    print(f"4/4 smoke tests passed · test balanced accuracy = {ba:.4f}")
