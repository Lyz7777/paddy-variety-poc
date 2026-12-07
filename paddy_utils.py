"""Shared helpers for the Paddy variety proof of concept (CRISP-DM Phase 6).

The Phase 4 pipelines pickled `round_hectares` as `__main__.round_hectares`, so they
could only be loaded from the notebook that created them. Phase 6 re-exports the
champion with the function living here, in an importable module, so the model loads
in any process (Streamlit, a batch script, a test runner).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model" / "paddy_rf_v1.joblib"
CARD_PATH = HERE / "model" / "model_card.json"

FEATURES = ["hectares", "agriblock", "soil_type", "nursery"]
LABELS = ["CO_43", "delux ponni", "ponmani"]  # 0, 1, 2 (artifacts/label_mapping.json)
DOMAINS = {
    "agriblock": ["Chinnasalem", "Cuddalore", "Kallakurichi", "Kurinjipadi", "Panruti", "Sankarapuram"],
    "soil_type": ["alluvial", "clay"],
    "nursery": ["dry", "wet"],
}
HECTARES_RANGE = (1, 6)


def round_hectares(X: pd.DataFrame) -> pd.DataFrame:
    """Same transformation as Phase 4: integer hectares clipped to 1-6."""
    X = X.copy()
    X["hectares"] = X["hectares"].round().clip(*HECTARES_RANGE).astype(int)
    return X


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_card() -> dict:
    return json.loads(CARD_PATH.read_text(encoding="utf-8"))


def load_model(verify: bool = True):
    """Load the deployed pipeline; refuse to serve a file whose SHA-256 is not the registered one."""
    card = load_card()
    if verify:
        found = sha256(MODEL_PATH)
        expected = card["model"]["sha256"]
        if found != expected:
            raise RuntimeError(f"Model integrity check failed: SHA-256 {found[:12]}… != registered {expected[:12]}…")
    return joblib.load(MODEL_PATH), card


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into valid / rejected. The encoder raises on unknown categories, so
    nothing outside the training domain reaches the model."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    d = df.copy()
    for c in DOMAINS:
        d[c] = d[c].astype(str).str.strip()
    d["soil_type"] = d["soil_type"].str.lower()
    d["nursery"] = d["nursery"].str.lower()
    reasons = pd.Series("", index=d.index)
    hect = pd.to_numeric(d["hectares"], errors="coerce")
    bad_h = hect.isna() | (hect < HECTARES_RANGE[0]) | (hect > HECTARES_RANGE[1]) | (hect != hect.round())
    reasons[bad_h] += "hectares must be an integer 1-6; "
    for c, allowed in DOMAINS.items():
        bad = ~d[c].isin(allowed)
        reasons[bad] += f"{c} not in {allowed}; "
    d["hectares"] = hect
    ok = reasons == ""
    rejected = df.loc[~ok].assign(reason=reasons[~ok].str.rstrip("; "))
    return d.loc[ok, FEATURES].astype({"hectares": int}), rejected


def predict(model, X: pd.DataFrame) -> pd.DataFrame:
    """Probabilities per variety plus the top class and its probability."""
    proba = model.predict_proba(X[FEATURES])
    out = pd.DataFrame(proba, columns=[f"p_{l}" for l in LABELS], index=X.index)
    out["predicted_variety"] = np.array(LABELS)[proba.argmax(1)]
    out["max_probability"] = proba.max(1)
    return out


def psi(expected: dict, actual: pd.Series, eps: float = 1e-4) -> float:
    """Population Stability Index between a reference distribution and new data."""
    act = actual.astype(str).value_counts(normalize=True)
    keys = set(expected) | set(act.index)
    total = 0.0
    for k in keys:
        e = max(expected.get(k, 0.0), eps)
        a = max(float(act.get(k, 0.0)), eps)
        total += (a - e) * np.log(a / e)
    return float(total)


def drift_report(X: pd.DataFrame, card: dict) -> pd.DataFrame:
    ref = card["monitoring"]["reference_distributions"]
    rows = []
    for c in FEATURES:
        v = psi(ref[c], X[c])
        status = "stable" if v < 0.1 else ("watch" if v < 0.2 else "ALERT")
        rows.append({"input": c, "PSI": round(v, 3), "status": status})
    return pd.DataFrame(rows)
