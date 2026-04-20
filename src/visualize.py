"""
visualize.py  –  Standalone visualization functions for BERTopic HR results
Generates static HTML plots (Plotly) that can be embedded or saved.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

TOPIC_COLORS = px.colors.qualitative.Safe

def _topic_palette(topics: list[str]) -> dict[str, str]:
    unique = sorted(set(topics))
    return {t: TOPIC_COLORS[i % len(TOPIC_COLORS)] for i, t in enumerate(unique)}


# ── 1. UMAP scatter ───────────────────────────────────────────────────────────

def plot_topic_map(df: pd.DataFrame, title: str = "Topic Map") -> go.Figure:
    """2D UMAP scatter colored by topic. Outliers (-1) shown in gray."""
    plot_df = df.copy()
    plot_df["label"] = plot_df["topic_label"].astype(str)
    plot_df["is_outlier"] = plot_df["topic_id"] == -1
    plot_df["marker_size"] = np.clip(plot_df["confidence"] * 10, 3, 12)

    palette = _topic_palette(plot_df["label"].tolist())
    palette["-1"] = "#cccccc"

    fig = px.scatter(
        plot_df,
        x="umap_x",
        y="umap_y",
        color="label",
        color_discrete_map=palette,
        size="marker_size",
        size_max=12,
        hover_data={
            "text": True,
            "confidence": ":.2f",
            "channel": True,
            "sender_role": True,
            "umap_x": False,
            "umap_y": False,
            "marker_size": False,
        },
        title=title,
        labels={"label": "Topic"},
        template="plotly_white",
    )

    # Seed-anchored topics get diamond markers
    fig.update_traces(marker=dict(opacity=0.7, line=dict(width=0.5, color="white")))
    fig.update_layout(
        height=600,
        legend=dict(title="Topic", itemsizing="constant"),
        font=dict(family="Inter, sans-serif", size=12),
    )
    return fig


# ── 2. Topic-over-time heatmap ────────────────────────────────────────────────

def plot_topic_heatmap(df: pd.DataFrame, title: str = "Topic Prevalence Over Time") -> go.Figure:
    """Heatmap: topics (rows) × time period (cols), cell = doc count."""
    if "year_month" not in df.columns or df["year_month"].isna().all():
        return go.Figure().add_annotation(text="No temporal data available", showarrow=False)

    pivot = (
        df[df["topic_id"] != -1]
        .groupby(["year_month", "topic_label"])
        .size()
        .reset_index(name="count")
        .pivot(index="topic_label", columns="year_month", values="count")
        .fillna(0)
    )
    pivot = pivot.sort_index()

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale="Blues",
            hoverongaps=False,
            hovertemplate="<b>%{y}</b><br>%{x}: %{z:.0f} docs<extra></extra>",
            colorbar=dict(title="Docs"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Month",
        yaxis_title="Topic",
        height=500,
        font=dict(family="Inter, sans-serif", size=12),
        template="plotly_white",
    )
    return fig


# ── 3. Top words per topic bar chart ─────────────────────────────────────────

def plot_topic_words(
    topic_words: dict[str, list[tuple[str, float]]],
    seed_words: dict[str, list[str]] | None = None,
    n_words: int = 10,
) -> go.Figure:
    """
    Grouped bar chart: c-TF-IDF top words per topic.
    Seed words are highlighted in a different color.
    """
    topics = [t for t in topic_words if t != "-1"][:9]  # max 9 topics for readability
    n_cols = 3
    n_rows = (len(topics) + n_cols - 1) // n_cols

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=topics,
        shared_xaxes=False,
    )

    for idx, topic in enumerate(topics):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        words_scores = topic_words[topic][:n_words]
        words = [w for w, _ in words_scores]
        scores = [s for _, s in words_scores]
        seeds = set(seed_words.get(topic, [])) if seed_words else set()
        colors = ["#E07B54" if w in seeds else "#5B8DB8" for w in words]

        fig.add_trace(
            go.Bar(
                x=scores,
                y=words,
                orientation="h",
                marker_color=colors,
                name=topic,
                showlegend=False,
                hovertemplate=f"<b>{topic}</b><br>%{{y}}: %{{x:.3f}}<extra></extra>",
            ),
            row=row, col=col,
        )

    # Legend items
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color="#E07B54", name="Seed word", showlegend=True))
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color="#5B8DB8", name="Discovered", showlegend=True))

    fig.update_layout(
        title="Top Words per Topic (orange = seed words)",
        height=max(400, n_rows * 250),
        font=dict(family="Inter, sans-serif", size=11),
        template="plotly_white",
        barmode="overlay",
    )
    return fig


# ── 4. Seed coverage gauge ────────────────────────────────────────────────────

def plot_seed_coverage(df: pd.DataFrame) -> go.Figure:
    """Gauge showing % of docs assigned to a seeded (non-noise) topic."""
    total = len(df)
    assigned = (df["topic_id"] != -1).sum()
    pct = round(assigned / total * 100, 1) if total else 0

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            title={"text": "Seed Coverage (% docs assigned)"},
            delta={"reference": 80, "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#5B8DB8"},
                "steps": [
                    {"range": [0, 50], "color": "#fce8e6"},
                    {"range": [50, 75], "color": "#fef9e7"},
                    {"range": [75, 100], "color": "#e8f5e9"},
                ],
                "threshold": {"line": {"color": "green", "width": 2}, "value": 80},
            },
            number={"suffix": "%"},
        )
    )
    fig.update_layout(height=280, font=dict(family="Inter, sans-serif"))
    return fig


# ── 5. Channel breakdown ──────────────────────────────────────────────────────

def plot_channel_breakdown(df: pd.DataFrame) -> go.Figure:
    """Stacked bar of topic distribution split by email vs chat."""
    if "channel" not in df.columns:
        return go.Figure()
    grp = (
        df[df["topic_id"] != -1]
        .groupby(["channel", "topic_label"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        grp,
        x="channel",
        y="count",
        color="topic_label",
        title="Topic Distribution by Channel",
        labels={"count": "Documents", "channel": "Channel", "topic_label": "Topic"},
        template="plotly_white",
        barmode="stack",
        color_discrete_sequence=TOPIC_COLORS,
    )
    fig.update_layout(height=400, font=dict(family="Inter, sans-serif", size=12))
    return fig


# ── Save all plots to disk ────────────────────────────────────────────────────

def save_all(df: pd.DataFrame, topic_words: dict, seed_words: dict, out_dir: str = "outputs"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    figs = {
        "topic_map": plot_topic_map(df),
        "heatmap": plot_topic_heatmap(df),
        "words": plot_topic_words(topic_words, seed_words),
        "coverage": plot_seed_coverage(df),
        "channels": plot_channel_breakdown(df),
    }
    for name, fig in figs.items():
        path = out / f"{name}.html"
        fig.write_html(str(path))
        print(f"  Saved {path}")


if __name__ == "__main__":
    import sys
    results_path = sys.argv[1] if len(sys.argv) > 1 else "outputs/results_seeded.csv"
    df = pd.read_csv(results_path)
    save_all(df, {}, {})
