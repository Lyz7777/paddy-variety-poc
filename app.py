"""Paddy variety classifier · CRISP-DM Phase 6 proof of concept (Streamlit)."""
import itertools
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import paddy_utils as pu

st.set_page_config(page_title="Paddy variety PoC", page_icon="🌾", layout="wide")
HERE = Path(__file__).resolve().parent
LOG = HERE / "logs" / "predictions.csv"
REPO = "https://github.com/Lyz7777/paddy-variety-poc"
UCI = "https://archive.ics.uci.edu/dataset/1186/paddy+dataset"
COLORS = {"CO_43": "#E8955A", "delux ponni": "#5DB48A", "ponmani": "#5B8FD1"}
VAR_SCALE = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))
LOG_COLUMNS = ["ts", "source", "hectares", "agriblock", "soil_type", "nursery", "predicted_variety", "max_probability", "rejected"]

# ------------------------------------------------------------------ look
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1350px;}
.hero {background: linear-gradient(120deg, #EEE7F9 0%, #E4EFFA 50%, #E3F4EA 100%);
       border-radius: 22px; padding: 30px 36px 26px; margin-bottom: 18px;}
.hero h1 {font-size: 2.3rem; margin: 0 0 4px 0; color: #2D3748; line-height: 1.15;}
.hero p {color: #566175; margin: 0; font-size: 1.02rem;}
.chips {margin-top: 14px;}
.chip {display: inline-block; background: rgba(255,255,255,.75); border-radius: 999px; padding: 4px 13px;
       margin: 0 8px 6px 0; font-size: .86rem; color: #2D3748; border: 1px solid rgba(45,55,72,.08);}
.note {background: #FCE6D8; border-radius: 16px; padding: 14px 20px; color: #5A3B2A; font-size: .98rem; margin-bottom: 8px;}
.soft {background: #FFFFFF; border: 1px solid #ECE4D9; border-radius: 16px; padding: 16px 20px; color: #2D3748;}
.phase {border-radius: 16px; padding: 16px 18px; height: 100%; color: #2D3748;}
.phase b {display: block; font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; color: #3D6FA8; margin-bottom: 6px;}
div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #ECE4D9; border-radius: 16px; padding: 14px 18px;}
div[data-testid="stMetricLabel"] p {color: #566175;}
div[data-testid="stMetricValue"] {font-size: 1.75rem;}
button[data-baseweb="tab"] p {font-size: 1.02rem;}
section[data-testid="stSidebar"] {background: #F6F1FB;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return pu.load_model(verify=True)


@st.cache_data
def get_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(HERE / "data" / name)


@st.cache_data
def full_grid() -> pd.DataFrame:
    grid = pd.DataFrame(list(itertools.product(range(1, 7), pu.DOMAINS["agriblock"], pu.DOMAINS["soil_type"], pu.DOMAINS["nursery"])),
                        columns=pu.FEATURES)
    return grid.join(pu.predict(model, grid))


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


def chance_rule(x=1/3):
    return alt.Chart(pd.DataFrame({"x": [x]})).mark_rule(strokeDash=[5, 4], color="#B5493F").encode(x="x:Q")


try:
    model, card = get_model()
except Exception as e:  # integrity or version problem: never serve a model we cannot vouch for
    st.error(f"The model could not be loaded safely: {e}")
    st.stop()

ev = card["evaluation"]["test"]
explore = get_csv("explore.csv")
valid = explore[~explore["quarantined"]]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🌾 Paddy · CRISP-DM")
    st.markdown("**Liz Yurany Castiblanco Sierra**  \n**Yeimy Damarys Joaqui Joaqui**")
    st.caption("Data Intelligence · Universidad del Cauca  \nProf. Néstor Milciades Díaz Mariño · 2026")
    st.divider()
    st.markdown("**Project phases**")
    for ph in ["Business understanding", "Data understanding", "Data preparation", "Modeling", "Evaluation", "Deployment"]:
        st.markdown(f"✓ {ph}")
    st.divider()
    st.markdown("**Model**")
    st.caption(f"{card['model']['algorithm']} · v{card['model']['version']}  \nSHA-256 `{card['model']['sha256'][:12]}…` verified")
    st.download_button("Download model card (JSON)", (HERE / "model" / "model_card.json").read_bytes(),
                       "model_card.json", "application/json", use_container_width=True)
    st.link_button("Source code on GitHub", REPO, use_container_width=True)
    st.link_button("Dataset on UCI", UCI, use_container_width=True)

# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="hero">
  <h1>Rice (paddy) variety classifier</h1>
  <p>Can a plot's conditions tell which rice variety was sown? A proof of concept of the full CRISP-DM pipeline.</p>
  <div class="chips">
    <span class="chip">Phase 6 · Deployment</span>
    <span class="chip">Random Forest · 350 trees</span>
    <span class="chip">2,788 plots · Tamil Nadu</span>
    <span class="chip">Balanced accuracy {fmt3(ev['balanced_accuracy'])} vs. 0.333 chance</span>
  </div>
</div>
<div class="note">⚠️ <b>Not a planting recommender.</b> On unseen data the model scores {fmt3(ev['balanced_accuracy'])}
(95% CI {fmt3(ev['ci95'][0])}–{fmt3(ev['ci95'][1])}), chance is 0.333, permutation test p = {ev['permutation_p_value']:.3f}.
The four inputs explain only ~{card['evaluation']['mutual_information_pct']:.1f}% of the uncertainty about the variety.
The app shows that uncertainty openly.</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["Single prediction", "Prediction map", "Explore the data", "Batch scoring",
                "Model performance", "Monitoring", "About"])
tab_pred, tab_map, tab_data, tab_batch, tab_perf, tab_mon, tab_about = tabs

# ------------------------------------------------------------------ single prediction
with tab_pred:
    c1, c2 = st.columns([1, 1.7], gap="large")
    with c1:
        with st.form("plot", border=True):
            st.markdown("#### Plot conditions")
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
        top, pmax = out["predicted_variety"].iloc[0], out["max_probability"].iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Most likely", top)
        m2.metric("Its probability", f"{pmax:.0%}", f"{pmax - 1/3:+.0%} vs. chance", delta_color="off")
        m3.metric("No-model rule", card["block_rule"][agriblock], help="Variety most planted in this block (training data)")
        probs = pd.DataFrame({"variety": pu.LABELS, "probability": [out[f"p_{l}"].iloc[0] for l in pu.LABELS]})
        bars = alt.Chart(probs).mark_bar(cornerRadiusEnd=6, height=26).encode(
            x=alt.X("probability:Q", title="Model probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
            y=alt.Y("variety:N", sort=pu.LABELS, title=None),
            color=alt.Color("variety:N", scale=VAR_SCALE, legend=None),
            tooltip=["variety", alt.Tooltip("probability:Q", format=".1%")])
        st.altair_chart((bars + chance_rule()).properties(height=150), use_container_width=True)

        # What actually happened in the historical data for these exact conditions
        same = valid[(valid.hectares == hectares) & (valid.agriblock == agriblock) & (valid.soil_type == soil) & (valid.nursery == nursery)]
        st.markdown(f"#### What farmers actually sowed under these exact conditions · {len(same)} plots")
        if len(same):
            real = same["variety"].value_counts(normalize=True).reindex(pu.LABELS, fill_value=0).rename("share").reset_index()
            real.columns = ["variety", "share"]
            hist = alt.Chart(real).mark_bar(cornerRadiusEnd=6, height=26).encode(
                x=alt.X("share:Q", title="Share of historical plots", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
                y=alt.Y("variety:N", sort=pu.LABELS, title=None),
                color=alt.Color("variety:N", scale=VAR_SCALE, legend=None),
                tooltip=["variety", alt.Tooltip("share:Q", format=".0%")])
            st.altair_chart(hist.properties(height=150), use_container_width=True)
            n_var = int((real["share"] > 0).sum())
            st.caption(f"{n_var} different varieties were sown on plots with identical conditions. "
                       "That is why no model can do much better here.")
        else:
            st.caption("No historical plot has exactly these conditions.")

# ------------------------------------------------------------------ prediction map
with tab_map:
    g = full_grid()
    st.markdown("#### The model's answer for all 144 possible plots")
    st.caption("Colour = most likely variety · darker = more confident. Almost every cell sits between 34% and 40%.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Possible plots", len(g))
    k2.metric("Highest confidence", f"{g['max_probability'].max():.0%}")
    k3.metric("Median confidence", f"{g['max_probability'].median():.0%}")
    k4.metric("Most predicted", g["predicted_variety"].value_counts().idxmax())
    cols = st.columns(2)
    for i, (s, n) in enumerate(itertools.product(pu.DOMAINS["soil_type"], pu.DOMAINS["nursery"])):
        sub = g[(g.soil_type == s) & (g.nursery == n)]
        heat = alt.Chart(sub).mark_rect(cornerRadius=4, stroke="#FFF9F2", strokeWidth=2).encode(
            x=alt.X("hectares:O", title="Hectares", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("agriblock:N", title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color("predicted_variety:N", scale=VAR_SCALE, legend=alt.Legend(title="Most likely", orient="bottom")),
            opacity=alt.Opacity("max_probability:Q", scale=alt.Scale(domain=[0.33, 0.45], range=[0.35, 1]), legend=None),
            tooltip=["agriblock", "hectares", "predicted_variety", alt.Tooltip("max_probability:Q", format=".1%")])
        with cols[i % 2]:
            st.markdown(f"**{s.capitalize()} soil · {n} nursery**")
            st.altair_chart(heat.properties(height=290), use_container_width=True)

# ------------------------------------------------------------------ explore the data
with tab_data:
    st.markdown("#### What Phase 2 found in the data")
    d1, d2, d3, d4 = st.columns(4)
    combos = valid.groupby(["hectares", "agriblock", "soil_type", "nursery"])["variety"].nunique()
    d1.metric("Valid plots", f"{len(valid):,}")
    d2.metric("Distinct conditions", len(combos))
    d3.metric("Conditions with >1 variety", f"{(combos > 1).sum()} of {len(combos)}")
    d4.metric("Leakage rule accuracy", "99.96%", help="Trash per hectare → variety (measured after harvest, removed)")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Same variety mix in every block**")
        mix = valid.groupby(["agriblock", "variety"]).size().rename("plots").reset_index()
        st.altair_chart(alt.Chart(mix).mark_bar().encode(
            x=alt.X("plots:Q", stack="normalize", title="Share of plots", axis=alt.Axis(format="%")),
            y=alt.Y("agriblock:N", title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color("variety:N", scale=VAR_SCALE, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["agriblock", "variety", "plots"]).properties(height=260), use_container_width=True)
    with b:
        st.markdown("**…and in every plot size**")
        mixh = valid.groupby(["hectares", "variety"]).size().rename("plots").reset_index()
        st.altair_chart(alt.Chart(mixh).mark_bar().encode(
            x=alt.X("hectares:O", title="Hectares", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("plots:Q", stack="normalize", title="Share of plots", axis=alt.Axis(format="%")),
            color=alt.Color("variety:N", scale=VAR_SCALE, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["hectares", "variety", "plots"]).properties(height=260), use_container_width=True)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Leakage: trash per hectare encodes the variety**")
        leak = explore.groupby(["variety", "trash_per_ha"]).size().rename("plots").reset_index()
        st.altair_chart(alt.Chart(leak).mark_circle(opacity=.85).encode(
            x=alt.X("trash_per_ha:Q", title="Trash bundles per hectare (after harvest)", scale=alt.Scale(domain=[70, 110])),
            y=alt.Y("variety:N", title=None, sort=pu.LABELS),
            size=alt.Size("plots:Q", scale=alt.Scale(range=[80, 1600]), legend=None),
            color=alt.Color("variety:N", scale=VAR_SCALE, legend=None),
            tooltip=["variety", "trash_per_ha", "plots"]).properties(height=240), use_container_width=True)
        st.caption("Measured after harvest, so it cannot be used to decide what to sow. Removed in Phase 3.")
    with b:
        st.markdown("**Yield per hectare does not separate varieties either**")
        st.altair_chart(alt.Chart(valid).mark_boxplot(extent="min-max", size=40).encode(
            x=alt.X("variety:N", title=None, sort=pu.LABELS, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("yield_per_ha_kg:Q", title="Yield per hectare (kg)", scale=alt.Scale(zero=False)),
            color=alt.Color("variety:N", scale=VAR_SCALE, legend=None)).properties(height=240), use_container_width=True)
        st.caption("Also a post-harvest measure, removed from the inputs.")

# ------------------------------------------------------------------ batch scoring
with tab_batch:
    st.markdown("#### Score a CSV file")
    st.write("Columns required: `hectares` (integer 1–6), `agriblock`, `soil_type` (alluvial / clay), "
             "`nursery` (dry / wet). Rows outside that domain are rejected with a reason instead of breaking the run.")
    sample_path = HERE / "data" / "sample_batch.csv"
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

# ------------------------------------------------------------------ performance
with tab_perf:
    st.markdown("#### Test-set results (420 plots, used once)")
    test = get_csv("test_set.csv")
    pred = model.predict(test[pu.FEATURES])
    y = test["variety"].map({l: i for i, l in enumerate(pu.LABELS)}).to_numpy()
    live_ba = round(float(np.mean([(pred[y == k] == k).mean() for k in range(3)])), 4)
    a, b, c, d = st.columns(4)
    a.metric("Balanced accuracy (live)", fmt3(live_ba), f"{live_ba - 1/3:+.3f} vs. chance", delta_color="off")
    b.metric("95% CI", f"{fmt3(ev['ci95'][0])}–{fmt3(ev['ci95'][1])}")
    c.metric("ROC AUC (macro)", f"{ev['roc_auc_macro']:.3f}")
    d.metric("Permutation p-value", f"{ev['permutation_p_value']:.3f}")
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        models = pd.DataFrame(card["evaluation"]["all_models_test"]).rename(columns={"modelo": "model"})
        models["model"] = models["model"].replace({"Regresión logística": "Logistic regression", "Árbol de decisión": "Decision tree",
                                                   "Base: clase mayoritaria": "Baseline: majority", "Base: aleatoria estratificada": "Baseline: random",
                                                   "RNA_raw": "MLP raw", "RNA_smotenc": "MLP SMOTENC", "RNA_rus": "MLP RUS"})
        order = models.sort_values("balanced_accuracy", ascending=False)["model"].tolist()
        base = alt.Chart(models).encode(y=alt.Y("model:N", sort=order, title=None))
        ci = base.mark_rule(strokeWidth=3, color="#C9D3DF").encode(
            x=alt.X("bal_acc_IC95_inf:Q", title="Balanced accuracy with 95% CI", scale=alt.Scale(domain=[0.25, 0.45]), axis=alt.Axis(tickCount=5)),
            x2="bal_acc_IC95_sup:Q")
        pt = base.mark_point(filled=True, size=110).encode(
            x="balanced_accuracy:Q",
            color=alt.condition(alt.datum.model == "Random Forest", alt.value("#3D6FA8"), alt.value("#8A93A3")),
            tooltip=["model", alt.Tooltip("balanced_accuracy:Q", format=".3f")])
        st.altair_chart((ci + pt + chance_rule()).properties(height=300), use_container_width=True)
        st.caption("Every interval contains chance (red dashed line). The champion (blue) was chosen on validation.")
    with right:
        cm = pd.crosstab(pd.Series(np.array(pu.LABELS)[y], name="actual"), pd.Series(np.array(pu.LABELS)[pred], name="predicted"))
        cm = cm.reindex(index=pu.LABELS, columns=pu.LABELS, fill_value=0).stack().rename("plots").reset_index()
        cmb = alt.Chart(cm).encode(x=alt.X("predicted:N", sort=pu.LABELS, axis=alt.Axis(labelAngle=0)), y=alt.Y("actual:N", sort=pu.LABELS))
        st.altair_chart((cmb.mark_rect(cornerRadius=4).encode(color=alt.Color("plots:Q", scale=alt.Scale(scheme="purples"), legend=None))
                         + cmb.mark_text(fontSize=15).encode(text="plots:Q")).properties(height=300, title="Confusion matrix (test)"),
                        use_container_width=True)
    sim = pd.DataFrame(card["evaluation"]["recommendation_simulation"])
    sim.columns = ["strategy", "hit rate", "balanced accuracy"]
    sim["strategy"] = ["Champion model (Random Forest)", "Always the most planted variety (ponmani)", "Most planted in the block (no model)"]
    st.markdown("**If it were used as a recommender** (test set)")
    st.dataframe(sim.round(3), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ monitoring
with tab_mon:
    st.markdown("#### Monitoring of this deployment")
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

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown("#### The CRISP-DM journey")
    phases = [
        ("1 · Business", "Can plot conditions explain the variety sown? Success = beat chance consistently.", "#E3F4EA"),
        ("2 · Data", "2,789 plots, 45 columns, 0% missing. Only 144 distinct conditions; trash leaks the label.", "#E4EFFA"),
        ("3 · Preparation", "4 inputs, grouped stratified 70/15/15 split, SMOTENC/RUS, 50 checks, SHA-256.", "#FCE6D8"),
        ("4 · Modeling", "6 models × 50 Optuna trials. Champion: Random Forest.", "#EEE7F9"),
        ("5 · Evaluation", "0.370 vs 0.333, p = 0.061. Decision: no recommender; collect new variables.", "#FFF1C1"),
        ("6 · Deployment", "This app: integrity check, validation, batch scoring, drift monitoring.", "#E3F4EA"),
    ]
    cols = st.columns(3)
    for i, (t, txt, bg) in enumerate(phases):
        with cols[i % 3]:
            st.markdown(f'<div class="phase" style="background:{bg}"><b>{t}</b>{txt}</div>', unsafe_allow_html=True)
            st.write("")
    m = card["model"]
    st.markdown(f"""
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

**What would make it useful.** A new input that matches the variety in 30% of plots would lift balanced accuracy to ≈0.54,
and 50% to ≈0.67 (Phase 5 sensitivity analysis). Candidates: sowing date/season, seed price and availability,
commercial destination, anonymised plot/farmer ID, plot-level weather.
""")
