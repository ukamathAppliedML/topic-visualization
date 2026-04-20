"""
dashboard.py — BERTopic HR Compliance Dashboard
"""
from __future__ import annotations

import sys
from pathlib import Path

# Always add repo root to sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

st.set_page_config(
    page_title="HR Compliance Topic Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT     = Path(__file__).resolve().parent.parent
PROC     = ROOT / "data" / "processed"
SEEDS_P  = ROOT / "seeds" / "hr_topics.yaml"

# ── helpers ───────────────────────────────────────────────────────────────────

def _csv(mode: str) -> Path:
    mapping = {"seeded": "seeded", "unseeded": "unseeded", "merged": "seeded_merged"}
    return PROC / f"topics_{mapping.get(mode, mode)}.csv"


def load_df(mode: str) -> pd.DataFrame | None:
    p = _csv(mode)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # normalise column names so dashboard always finds them
    if "topic_prob" in df.columns and "confidence" not in df.columns:
        df["confidence"] = df["topic_prob"]
    if "channel_type" in df.columns and "channel" not in df.columns:
        df["channel"] = df["channel_type"]
    if "seed_topic" in df.columns and "seed_topic" not in df.columns:
        df["seed_topic"] = df["seed_topic"]
    # ensure topic_id exists
    if "topic_id" not in df.columns:
        df["topic_id"] = df["seed_topic"].apply(lambda x: -1 if x in ("outlier","general") else 0)
    return df


def load_seeds() -> dict:
    if not SEEDS_P.exists():
        return {}
    with open(SEEDS_P) as f:
        raw = yaml.safe_load(f) or {}
    raw.pop("model_options", None)
    return raw


def top_words(df: pd.DataFrame) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    result = {}
    col = "text_clean" if "text_clean" in df.columns else "text"
    for topic in df[df["topic_id"] != -1]["seed_topic"].unique():
        sub = df[df["seed_topic"] == topic][col].fillna("").tolist()
        if len(sub) < 2:
            result[topic] = []
            continue
        try:
            vec = TfidfVectorizer(max_features=15, stop_words="english", ngram_range=(1,2))
            X   = vec.fit_transform(sub)
            scores = np.asarray(X.mean(axis=0)).flatten()
            words  = vec.get_feature_names_out()
            result[topic] = sorted(zip(words, scores), key=lambda x: -x[1])[:12]
        except Exception:
            result[topic] = []
    return result


# ── sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("🔍 HR Compliance")
st.sidebar.markdown("---")
st.sidebar.subheader("Model mode")

mode = st.sidebar.radio(
    "Select model run",
    ["seeded", "unseeded", "merged"],
    captions=["Seed-guided (recommended)", "Pure discovery", "Seeded + merged"],
)

# DEBUG: show exactly where we are looking
st.sidebar.markdown("---")
st.sidebar.caption(f"Looking for: `{_csv(mode).relative_to(ROOT)}`")
st.sidebar.caption(f"Exists: `{_csv(mode).exists()}`")
st.sidebar.caption(f"ROOT: `{ROOT}`")

st.sidebar.markdown("---")
if st.sidebar.button("▶ Run full pipeline", use_container_width=True, type="primary"):
    import subprocess, os
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    with st.spinner("Running pipeline..."):
        for script in ["src/data_gen.py", "src/preprocess.py", "src/topic_model.py"]:
            r = subprocess.run(
                [sys.executable, script],
                cwd=str(ROOT), env=env,
                capture_output=True, text=True
            )
            if r.returncode != 0:
                st.error(f"{script} failed:\n{r.stderr[-1000:]}")
                st.stop()
    st.success("Done — reloading...")
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")

# ── load data ─────────────────────────────────────────────────────────────────

df = load_df(mode)

if df is None:
    st.title("HR Compliance Topic Intelligence")
    st.warning(f"No results found for mode **{mode}**.")
    st.info(
        f"Expected file: `data/processed/topics_{mode if mode != 'merged' else 'seeded_merged'}.csv`\n\n"
        "Run the pipeline first:\n"
        "```bash\nbash scripts/run_pipeline.sh\n```\n"
        "Or click **▶ Run full pipeline** in the sidebar."
    )
    # show what IS in the processed dir
    if PROC.exists():
        found = [f.name for f in sorted(PROC.iterdir()) if f.suffix == ".csv"]
        if found:
            st.success(f"Found in `data/processed/`: {', '.join(found)}")
        else:
            st.error("No CSV files found in `data/processed/` — pipeline has not run yet.")
    st.stop()

# ── filters ───────────────────────────────────────────────────────────────────

seeds_raw = load_seeds()

all_labels = sorted(df["seed_topic"].dropna().unique().tolist())
sel_topics = st.sidebar.multiselect("Topics", all_labels, default=all_labels)

chan_opts = sorted(df["channel"].dropna().unique().tolist()) if "channel" in df.columns else []
sel_chan  = st.sidebar.multiselect("Channels", chan_opts, default=chan_opts)

mask = pd.Series(True, index=df.index)
if sel_topics:
    mask &= df["seed_topic"].isin(sel_topics)
if sel_chan and "channel" in df.columns:
    mask &= df["channel"].isin(sel_chan)
fdf = df[mask].copy()

# ── KPIs ──────────────────────────────────────────────────────────────────────

st.title("HR Compliance Topic Intelligence")
st.caption(f"Mode: **{mode}** | {len(fdf):,} documents")

c1,c2,c3,c4,c5 = st.columns(5)
n_topics  = fdf[fdf["topic_id"] != -1]["seed_topic"].nunique()
n_out     = (fdf["topic_id"] == -1).sum()
coverage  = round((fdf["topic_id"] != -1).mean()*100, 1) if len(fdf) else 0
avg_conf  = round(fdf[fdf["topic_id"]!=-1]["confidence"].mean()*100,1)             if "confidence" in fdf.columns and (fdf["topic_id"]!=-1).any() else 0
c1.metric("Documents",    f"{len(fdf):,}")
c2.metric("Topics",       n_topics)
c3.metric("Coverage",     f"{coverage}%")
c4.metric("Avg conf",     f"{avg_conf}%")
c5.metric("Outliers",     n_out)

st.markdown("---")

# ── tabs ──────────────────────────────────────────────────────────────────────

tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs([
    "🗺 Topic Map","📊 Heatmap","📝 Top Words",
    "🔎 Documents","📈 Analytics","⚙ Seeds"
])

# TAB 1 — scatter
with tab1:
    st.subheader("Topic Map — 2D UMAP")
    xcol = "x" if "x" in fdf.columns else ("umap_x" if "umap_x" in fdf.columns else None)
    ycol = "y" if "y" in fdf.columns else ("umap_y" if "umap_y" in fdf.columns else None)
    if xcol and ycol:
        hover = [c for c in ["sender","org_unit","channel","date","text"] if c in fdf.columns]
        fig = px.scatter(fdf, x=xcol, y=ycol, color="seed_topic",
            hover_data=hover, template="plotly_white", opacity=0.72,
            title=f"Topic Map — {mode}")
        fig.update_traces(marker_size=6)
        fig.update_layout(height=520,
            xaxis=dict(showticklabels=False, showgrid=False),
            yaxis=dict(showticklabels=False, showgrid=False))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("2D UMAP coordinates not in results — re-run pipeline to generate them.")
        st.dataframe(fdf["seed_topic"].value_counts().rename("count"), use_container_width=True)

# TAB 2 — heatmap + channel
with tab2:
    st.subheader("Topic Prevalence Over Time")
    if "date" in fdf.columns:
        _h = fdf.copy()
        _h["month"] = _h["date"].dt.to_period("M").astype(str)
        _piv = _h.groupby(["seed_topic","month"]).size().unstack(fill_value=0)
        fig_heat = px.imshow(_piv, title="Docs per Topic per Month",
            color_continuous_scale="YlOrRd", template="plotly_white",
            labels=dict(color="Docs"))
        fig_heat.update_layout(height=420, xaxis=dict(tickangle=-45))
        st.plotly_chart(fig_heat, use_container_width=True)

    if "channel" in fdf.columns:
        st.subheader("Channel Breakdown")
        _cc = fdf.groupby(["seed_topic","channel"]).size().reset_index(name="n")
        fig_ch = px.bar(_cc, x="seed_topic", y="n", color="channel",
            title="Docs by Topic and Channel", template="plotly_white",
            labels={"n":"Docs","seed_topic":"Topic","channel":"Channel"})
        fig_ch.update_layout(height=380, xaxis=dict(tickangle=-30))
        st.plotly_chart(fig_ch, use_container_width=True)

# TAB 3 — top words
with tab3:
    st.subheader("Top Words per Topic")
    st.caption("Red = seed keyword matched. Blue = model-discovered term.")
    with st.spinner("Computing TF-IDF..."):
        tw = top_words(fdf)
    sw = {k: v.get("seeds",[]) for k,v in seeds_raw.items()}
    items = [(t,w) for t,w in tw.items() if w][:6]
    if items:
        cols = st.columns(min(3, len(items)))
        for i,(topic,words) in enumerate(items):
            seed_set = {s.lower() for s in sw.get(topic,[])}
            colors = ["#E24B4A" if w[0].lower() in seed_set else "#378ADD" for w in words]
            fig_w = px.bar(x=[w[1] for w in words], y=[w[0] for w in words],
                orientation="h", title=topic[:28], template="plotly_white",
                color=colors, color_discrete_map="identity")
            fig_w.update_layout(height=280, showlegend=False,
                margin=dict(l=5,r=5,t=35,b=5),
                yaxis=dict(autorange="reversed"))
            cols[i%3].plotly_chart(fig_w, use_container_width=True)

# TAB 4 — document explorer
with tab4:
    st.subheader("Document Explorer")
    col_l, col_r = st.columns([1,2])
    with col_l:
        tf = st.selectbox("Topic", ["All"]+sorted(fdf[fdf["topic_id"]!=-1]["seed_topic"].unique().tolist()))
        cf = st.selectbox("Channel", ["All"]+(sorted(fdf["channel"].unique().tolist()) if "channel" in fdf.columns else []))
        cm = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
    sub = fdf.copy()
    if tf != "All": sub = sub[sub["seed_topic"]==tf]
    if cf != "All" and "channel" in sub.columns: sub = sub[sub["channel"]==cf]
    if "confidence" in sub.columns: sub = sub[sub["confidence"]>=cm]
    with col_r:
        st.caption(f"{len(sub)} documents")
        disp_cols = [c for c in ["doc_id","seed_topic","channel","confidence","sender_role","date"] if c in sub.columns]
        if len(sub):
            sub_disp = sub[disp_cols].copy()
            if "confidence" in sub_disp.columns:
                sub_disp["confidence"] = sub_disp["confidence"].round(3)
            st.dataframe(sub_disp, use_container_width=True, height=220)
            idx = st.selectbox("Inspect", sub.index.tolist(),
                format_func=lambda i: f"{sub.loc[i,'doc_id']} — {sub.loc[i,'seed_topic']}")
            if idx is not None:
                row = sub.loc[idx]
                st.markdown(f"**Topic:** `{row['seed_topic']}` | **Conf:** `{row.get('confidence','N/A'):.3f}` | **Channel:** `{row.get('channel','N/A')}`")
                st.markdown(f"**Sender:** {row.get('sender','N/A')} | **Date:** {row.get('date','N/A')}")
                st.markdown("---")
                text_col = "text" if "text" in row.index else "text_clean"
                st.markdown(row.get(text_col,""))

# TAB 5 — analytics
with tab5:
    st.subheader("Compliance Analytics")
    col1,col2 = st.columns(2)

    with col1:
        _pct = round((fdf["topic_id"]!=-1).mean()*100,1) if len(fdf) else 0
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number", value=_pct,
            title={"text":"Seed Coverage (%)"},
            gauge={"axis":{"range":[0,100]},
                   "bar":{"color":"#378ADD"},
                   "steps":[{"range":[0,40],"color":"#F7C1C1"},
                             {"range":[40,70],"color":"#FAC775"},
                             {"range":[70,100],"color":"#C0DD97"}]},
            number={"suffix":"%"},
        ))
        fig_g.update_layout(height=280, template="plotly_white")
        st.plotly_chart(fig_g, use_container_width=True)

    with col2:
        tc = fdf[fdf["topic_id"]!=-1]["seed_topic"].value_counts().reset_index()
        tc.columns = ["topic","count"]
        fig_bar = px.bar(tc, x="count", y="topic", orientation="h",
            title="Documents per Topic", template="plotly_white",
            labels={"count":"Docs","topic":""})
        fig_bar.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    if "sender" in fdf.columns:
        st.subheader("Topic Co-occurrence (by sender)")
        try:
            tl = sorted(fdf[fdf["topic_id"]!=-1]["seed_topic"].unique())
            mat = pd.DataFrame(0, index=tl, columns=tl)
            for _, grp in fdf[fdf["topic_id"]!=-1].groupby("sender")["seed_topic"]:
                uniq = list(set(grp.tolist()))
                for i,t1 in enumerate(uniq):
                    for t2 in uniq[i+1:]:
                        if t1 in mat.index and t2 in mat.columns:
                            mat.loc[t1,t2] += 1
                            mat.loc[t2,t1] += 1
            fig_co = px.imshow(mat, title="Co-occurrence per Sender",
                color_continuous_scale="Blues", template="plotly_white")
            fig_co.update_layout(height=480)
            st.plotly_chart(fig_co, use_container_width=True)
        except Exception as e:
            st.info(f"Co-occurrence unavailable: {e}")

# TAB 6 — seed editor
with tab6:
    st.subheader("Live Seed Editor")
    st.caption("Edit seeds here, save, then re-run pipeline to apply.")
    seeds_edit = load_seeds()
    for tname, tinfo in seeds_edit.items():
        with st.expander(f"📌 {tname} — {tinfo.get('description','')}"):
            new_str = st.text_area(
                f"Seeds (comma-separated)", key=f"seed_{tname}",
                value=", ".join(tinfo.get("seeds",[])), height=70)
            tinfo["seeds"] = [s.strip() for s in new_str.split(",") if s.strip()]
    if st.button("💾 Save seeds", type="primary"):
        with open(SEEDS_P,"w") as f:
            yaml.dump(seeds_edit, f, default_flow_style=False, allow_unicode=True)
        st.success("Saved — re-run pipeline to apply.")
        st.cache_data.clear()
    st.markdown("---")
    st.subheader("Add new topic")
    nn = st.text_input("Name (snake_case)")
    nd = st.text_input("Description")
    ns = st.text_area("Seeds (comma-separated)", height=70)
    if st.button("➕ Add topic"):
        if nn and ns:
            seeds_edit[nn] = {"description":nd,"seeds":[s.strip() for s in ns.split(",") if s.strip()]}
            with open(SEEDS_P,"w") as f:
                yaml.dump(seeds_edit, f, default_flow_style=False, allow_unicode=True)
            st.success(f"Added {nn} — re-run pipeline.")
            st.cache_data.clear()
