"""Paddy variety classifier · CRISP-DM Phase 6 proof of concept (Streamlit)."""
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import paddy_utils as pu

st.set_page_config(page_title="Paddy variety PoC", page_icon="🌾", layout="wide")
LOG = Path(__file__).resolve().parent / "logs" / "predictions.csv"
COLORS = {"CO_43": "#d9822b", "delux ponni": "#2f8f5b", "ponmani": "#1f5fa8"}


@st.cache_resource
def get_model():
    return pu.load_model(verify=True)


@st.cache_data
def get_test():
    return pd.read_csv(Path(pu.__file__).parent / "data" / "test_set.csv")


LOG_COLUMNS = ["ts", "source", "hectares", "agriblock", "soil_type", "nursery", "predicted_variety", "max_probability", "rejected"]


def log_rows(X: pd.DataFrame, out: pd.DataFrame, source: str, rejected: int = 0) -> None:
    """Append to a fixed-schema CSV log (one row per prediction, one extra row with the rejected count)."""
    LOG.parent.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = X.join(out[["predicted_variety", "max_probability"]]).assign(ts=ts, source=source, rejected=0)
    if rejected:
        rows = pd.concat([rows, pd.DataFrame([{"ts": ts, "source": source, "rejected": rejected}])], ignore_index=True)
    rows.reindex(columns=LOG_COLUMNS).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def fmt3(x: float) -> str:
    """Round half up to 3 decimals (0.3695 -> 0.370), as in the written reports."""
    return f"{x + 1e-9:.3f}"


try:
    model, card = get_model()
except Exception as e:  # integrity or version problem: never serve a model we cannot vouch for
    st.error(f"The model could not be loaded safely: {e}")
    st.stop()

ev = card["evaluation"]["test"]

st.title("🌾 Rice (paddy) variety classifier — proof of concept")
st.caption("CRISP-DM Phase 6 · Data Intelligence · Universidad del Cauca · "
           "Liz Yurany Castiblanco Sierra · Yeimy Damarys Joaqui Joaqui")
st.warning(
    f"**Not a planting recommender.** On unseen data the model scores a balanced accuracy of "
    f"**{fmt3(ev['balanced_accuracy'])}** (95% CI {fmt3(ev['ci95'][0])}–{fmt3(ev['ci95'][1])}); chance is 0.333 and "
    f"the permutation test gives p = {ev['permutation_p_value']:.3f}. The four available inputs explain only "
    f"~{card['evaluation']['mutual_information_pct']:.1f}% of the uncertainty about the variety. "
    "This app demonstrates the deployed pipeline and shows that uncertainty honestly.", icon="⚠️")

tab_pred, tab_batch, tab_perf, tab_mon, tab_about = st.tabs(
    ["Single prediction", "Batch scoring", "Model performance", "Monitoring", "About"])

# ---------------------------------------------------------------- single prediction
with tab_pred:
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        st.subheader("Plot conditions")
        with st.form("plot"):
            hectares = st.slider("Hectares", 1, 6, 3)
            agriblock = st.selectbox("Agricultural block", pu.DOMAINS["agriblock"], index=1)
            soil = st.radio("Soil type", pu.DOMAINS["soil_type"], horizontal=True)
            nursery = st.radio("Nursery", pu.DOMAINS["nursery"], horizontal=True)
            go = st.form_submit_button("Predict", type="primary", use_container_width=True)
    with c2:
        X = pd.DataFrame([{"hectares": hectares, "agriblock": agriblock, "soil_type": soil, "nursery": nursery}])
        out = pu.predict(model, X)
        if go:
            log_rows(X, out, "single")
        probs = pd.DataFrame({"variety": pu.LABELS, "probability": [out[f"p_{l}"].iloc[0] for l in pu.LABELS]})
        top, pmax = out["predicted_variety"].iloc[0], out["max_probability"].iloc[0]
        st.subheader("Model output")
        m1, m2, m3 = st.columns(3)
        m1.metric("Most likely", top)
        m2.metric("Its probability", f"{pmax:.0%}", f"{pmax - 1/3:+.0%} vs. chance", delta_color="off")
        m3.metric("No-model rule", card["block_rule"][agriblock], help="Variety most planted in this block (training data)")
        bars = alt.Chart(probs).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("probability:Q", title="probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
            y=alt.Y("variety:N", sort=pu.LABELS, title=None),
            color=alt.Color("variety:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())), legend=None),
            tooltip=["variety", alt.Tooltip("probability:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"x": [1/3]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q")
        st.altair_chart((bars + rule).properties(height=180), use_container_width=True)
        st.info(f"The dashed line is chance (33%). On the test set the model's top probability averaged "
                f"{card['monitoring']['reference_max_probability']['mean']:.0%} and never passed 53%: "
                "with these inputs, identical plots were sown with different varieties.")

# ---------------------------------------------------------------- batch scoring
with tab_batch:
    st.subheader("Score a CSV file")
    st.write("Columns required: `hectares` (integer 1–6), `agriblock`, `soil_type` (alluvial / clay), "
             "`nursery` (dry / wet). Rows outside that domain are rejected with a reason instead of breaking the run.")
    sample_path = Path(pu.__file__).parent / "data" / "sample_batch.csv"
    st.download_button("Download sample file (20 rows, 2 invalid)", sample_path.read_bytes(), "sample_batch.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type="csv")
    use_sample = st.checkbox("Use the sample file instead", value=up is None)
    if up is not None or use_sample:
        df = pd.read_csv(up) if up is not None and not use_sample else pd.read_csv(sample_path)
        try:
            Xb, rejected = pu.validate(df)
        except ValueError as e:
            st.error(str(e)); st.stop()
        outb = pu.predict(model, Xb)
        if st.button("Log this batch for monitoring"):
            log_rows(Xb, outb, "batch", rejected=len(rejected))
            st.success("Logged.")
        k1, k2, k3 = st.columns(3)
        k1.metric("Rows scored", len(Xb))
        k2.metric("Rows rejected", len(rejected))
        k3.metric("Mean top probability", f"{outb['max_probability'].mean():.1%}" if len(outb) else "—")
        scored = df.loc[Xb.index].join(outb.round(3))
        st.dataframe(scored, use_container_width=True, hide_index=True)
        st.download_button("Download scored file", scored.to_csv(index=False).encode(), "scored.csv", "text/csv")
        if len(rejected):
            st.markdown("**Rejected rows**")
            st.dataframe(rejected, use_container_width=True, hide_index=True)
        if len(Xb) >= 30:
            st.markdown("**Input drift vs. training data (PSI)**")
            st.dataframe(pu.drift_report(Xb, card), hide_index=True)
        else:
            st.caption("Drift check (PSI) runs on batches of 30 rows or more.")

# ---------------------------------------------------------------- performance
with tab_perf:
    st.subheader("Test-set results (420 plots, used once)")
    test = get_test()
    pred = model.predict(test[pu.FEATURES])
    y = test["variety"].map({l: i for i, l in enumerate(pu.LABELS)}).to_numpy()
    live_ba = float(np.mean([(pred[y == k] == k).mean() for k in range(3)]))
    a, b, c, d = st.columns(4)
    a.metric("Balanced accuracy (live)", fmt3(live_ba), f"{live_ba - 1/3:+.3f} vs. chance", delta_color="off")
    b.metric("95% CI", f"{fmt3(ev['ci95'][0])}–{fmt3(ev['ci95'][1])}")
    c.metric("ROC AUC (macro)", f"{ev['roc_auc_macro']:.3f}")
    d.metric("Permutation p-value", f"{ev['permutation_p_value']:.3f}")
    models = pd.DataFrame(card["evaluation"]["all_models_test"]).rename(columns={"modelo": "model"})
    models["model"] = models["model"].replace({"Regresión logística": "Logistic regression", "Árbol de decisión": "Decision tree",
                                               "Base: clase mayoritaria": "Baseline: majority", "Base: aleatoria estratificada": "Baseline: random",
                                               "RNA_raw": "MLP raw", "RNA_smotenc": "MLP SMOTENC", "RNA_rus": "MLP RUS"})
    order = models.sort_values("balanced_accuracy", ascending=False)["model"].tolist()
    base = alt.Chart(models).encode(y=alt.Y("model:N", sort=order, title=None))
    ci = base.mark_rule(strokeWidth=2, color="#9aa7b5").encode(x=alt.X("bal_acc_IC95_inf:Q", title="Balanced accuracy (test) with 95% CI",
                                                                       scale=alt.Scale(domain=[0.25, 0.45]), axis=alt.Axis(tickCount=5)), x2="bal_acc_IC95_sup:Q")
    pt = base.mark_point(filled=True, size=90).encode(
        x="balanced_accuracy:Q",
        color=alt.condition(alt.datum.model == "Random Forest", alt.value("#1f5fa8"), alt.value("#555")))
    chance = alt.Chart(pd.DataFrame({"x": [1/3]})).mark_rule(strokeDash=[4, 4], color="#b22").encode(x="x:Q")
    st.altair_chart((ci + pt + chance).properties(height=300), use_container_width=True)
    st.caption("Every model's interval contains chance (red dashed line). The champion (blue) was chosen on validation.")
    sim = pd.DataFrame(card["evaluation"]["recommendation_simulation"])
    sim.columns = ["strategy", "hit rate", "balanced accuracy"]
    sim["strategy"] = ["Champion model (Random Forest)", "Always the most planted variety (ponmani)", "Most planted in the block (no model)"]
    st.markdown("**If it were used as a recommender** (test set)")
    st.dataframe(sim.round(3), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- monitoring
with tab_mon:
    st.subheader("Monitoring of this deployment")
    th = card["monitoring"]["thresholds"]
    st.write(f"No labels arrive in production, so monitoring watches the **inputs** (PSI vs. training: "
             f"< {th['psi_watch']} stable, > {th['psi_alert']} alert), the **model's confidence** (mean top probability, "
             f"reference {card['monitoring']['reference_max_probability']['mean']:.3f}) and the **share of rejected rows** "
             f"(alert above {th['rejected_share_alert']:.0%}).")
    if LOG.exists():
        log = pd.read_csv(LOG)
        scored = log.dropna(subset=["predicted_variety"])
        n_rej = int(log["rejected"].fillna(0).sum())
        share = n_rej / max(len(scored) + n_rej, 1)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Logged predictions", len(scored))
        k2.metric("Rejected rows", n_rej, "ALERT" if share > th["rejected_share_alert"] else "ok", delta_color="off")
        if len(scored):
            mp = scored["max_probability"].mean()
            shift = mp - card["monitoring"]["reference_max_probability"]["mean"]
            k3.metric("Mean top probability", f"{mp:.3f}", f"{shift:+.3f}", delta_color="off")
            k4.metric("Predicted CO_43 share", f"{(scored['predicted_variety'] == 'CO_43').mean():.0%}")
            if len(scored) >= 30:
                st.dataframe(pu.drift_report(scored.astype({"hectares": int}), card), hide_index=True)
            else:
                st.caption("PSI is shown once 30 or more predictions are logged.")
            st.dataframe(scored.drop(columns="rejected").tail(25), hide_index=True, use_container_width=True)
        st.caption("Logs live on this app instance and reset when Streamlit Cloud restarts it; a production version "
                   "would write them to persistent storage.")
    else:
        st.info("No predictions logged yet on this instance. Make a prediction or log a batch.")

# ---------------------------------------------------------------- about
with tab_about:
    st.subheader("About this deployment")
    m = card["model"]
    st.markdown(f"""
**Business question (Phase 1).** Can the plot's agronomic and climate conditions explain which rice variety was sown?
**Answer (Phase 5).** No — and that is a valid result. Identical plots were sown with different varieties, so the
data cannot support a recommender. Phase 6 therefore deploys a transparent **proof of concept**.

| | |
|---|---|
| Data | Paddy Dataset, UCI ML Repository id 1186 (CC BY 4.0), 2,788 valid plots, Tamil Nadu (India) |
| Inputs | `hectares`, `agriblock`, `soil_type`, `nursery` (38 other columns were exact functions of these; 2 were leakage) |
| Model | {m['algorithm']} · {m['hyperparameters']} · version {m['version']} |
| Integrity | SHA-256 `{m['sha256'][:16]}…` verified at start-up against the model card |
| Traceability | Same fitted trees as the Phase 4 file `{m['source_phase4_file']}` (probabilities identical) |
| Environment | Python {m['environment']['python']} · scikit-learn {m['environment']['scikit-learn']} · pandas {m['environment']['pandas']} |

**Intended use:** {card['intended_use']}
**Not intended for:** {card['not_intended_use']}

**What would make it useful (Phase 5 sensitivity analysis).** A new input that matches the variety in 30% of plots
would lift balanced accuracy to ≈0.54, and 50% to ≈0.67. Candidates: sowing date/season, seed price and availability,
commercial destination, anonymised plot/farmer ID, plot-level weather.
""")
