"""
visualization.py
----------------
All Plotly chart generation functions. Returns go.Figure objects
ready to be passed to st.plotly_chart().
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─── Color palette ────────────────────────────────────────────────────────────
CLUSTER_COLORS = px.colors.qualitative.Vivid
BG_COLOR  = "#0f1117"
GRID_COLOR = "#2a2d3e"
TEXT_COLOR = "#e0e0e0"
ACCENT    = "#00d4aa"

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=BG_COLOR,
    plot_bgcolor=BG_COLOR,
    font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=12),
    margin=dict(l=50, r=30, t=60, b=50),
)

AXIS_DEFAULTS = dict(
    gridcolor=GRID_COLOR,
    zerolinecolor=GRID_COLOR,
    tickcolor=TEXT_COLOR,
    linecolor=GRID_COLOR,
)


def _cluster_color(k: int, n_clusters: int) -> str:
    return CLUSTER_COLORS[k % len(CLUSTER_COLORS)]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Consumption Timeline
# ─────────────────────────────────────────────────────────────────────────────

def plot_consumption_timeline(
    df_raw: pd.DataFrame,
    n_samples: int = 8,
    seed: int = 0,
) -> go.Figure:
    """Daily aggregated consumption for a random sample of consumers."""
    rng = np.random.default_rng(seed)
    all_ids = df_raw["consumer_id"].unique()
    sample_ids = rng.choice(all_ids, size=min(n_samples, len(all_ids)), replace=False)

    df_daily = (
        df_raw[df_raw["consumer_id"].isin(sample_ids)]
        .assign(date=lambda d: d["timestamp"].dt.date)
        .groupby(["consumer_id", "archetype", "date"], as_index=False)["consumption_kw"]
        .sum()
    )

    fig = go.Figure()
    for cid in sample_ids:
        sub = df_daily[df_daily["consumer_id"] == cid]
        if sub.empty:
            continue
        archetype = sub["archetype"].iloc[0]
        fig.add_trace(go.Scatter(
            x=sub["date"],
            y=sub["consumption_kw"],
            mode="lines",
            name=f"C{cid} ({archetype})",
            line=dict(width=1.5),
            opacity=0.85,
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Daily Electricity Consumption — Sample Consumers",
        xaxis=dict(title="Date", **AXIS_DEFAULTS),
        yaxis=dict(title="kWh / day", **AXIS_DEFAULTS),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor=GRID_COLOR),
        hovermode="x unified",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Average Hourly Profile per Archetype
# ─────────────────────────────────────────────────────────────────────────────

def plot_hourly_profiles(df_raw: pd.DataFrame) -> go.Figure:
    """Average hourly consumption profile grouped by archetype."""
    df_h = (
        df_raw.groupby(["archetype", "hour"], as_index=False)["consumption_kw"]
        .mean()
    )
    archetypes = df_h["archetype"].unique()
    fig = go.Figure()
    for arch in archetypes:
        sub = df_h[df_h["archetype"] == arch].sort_values("hour")
        fig.add_trace(go.Scatter(
            x=sub["hour"],
            y=sub["consumption_kw"],
            mode="lines+markers",
            name=arch,
            line=dict(width=2.5),
            marker=dict(size=6),
        ))

    # Shade time segments
    seg_bands = [
        (7, 9,  "Early Morning", "rgba(255,220,100,0.06)"),
        (9, 13, "Morning",        "rgba(100,200,255,0.06)"),
        (13,17, "Early Afternoon","rgba(100,255,200,0.06)"),
        (17,21, "Late Afternoon", "rgba(255,150,100,0.06)"),
    ]
    for x0, x1, label, color in seg_bands:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color, line_width=0,
                      annotation_text=label, annotation_position="top left",
                      annotation=dict(font_size=9, font_color=TEXT_COLOR))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Average Hourly Consumption Profile by Archetype",
        xaxis=dict(title="Hour of Day", tickvals=list(range(24)), **AXIS_DEFAULTS),
        yaxis=dict(title="Avg kW", **AXIS_DEFAULTS),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor=GRID_COLOR),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Correlation Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df_features: pd.DataFrame, feature_labels: dict) -> go.Figure:
    corr = df_features.corr()
    labels = [feature_labels.get(c, c) for c in corr.columns]

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        colorscale="RdBu_r",
        zmid=0,
        zmin=-1, zmax=1,
        text=corr.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=9),
        colorbar=dict(title="Pearson r", tickcolor=TEXT_COLOR),
    ))
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Feature Correlation Matrix",
        height=550,
        xaxis=dict(tickfont=dict(size=10), tickangle=-45),
        yaxis=dict(tickfont=dict(size=10)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Elbow Curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_elbow(elbow_result, best_k: int = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=elbow_result.k_values,
        y=elbow_result.inertias,
        mode="lines+markers",
        name="Inertia",
        line=dict(color=ACCENT, width=3),
        marker=dict(size=9, color=ACCENT, symbol="circle"),
    ))

    if best_k and best_k in elbow_result.k_values:
        idx = elbow_result.k_values.index(best_k)
        fig.add_trace(go.Scatter(
            x=[best_k],
            y=[elbow_result.inertias[idx]],
            mode="markers",
            name=f"Suggested k={best_k}",
            marker=dict(size=16, color="#ff6b6b", symbol="star"),
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Elbow Method — Inertia vs Number of Clusters (k)",
        xaxis=dict(title="Number of Clusters (k)", tickvals=elbow_result.k_values, **AXIS_DEFAULTS),
        yaxis=dict(title="Inertia (WCSS)", **AXIS_DEFAULTS),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. PCA Scatter
# ─────────────────────────────────────────────────────────────────────────────

def plot_pca_scatter(
    pca_coords: np.ndarray,
    labels: np.ndarray,
    pca_variance: np.ndarray,
    consumer_ids: list,
    archetypes: list = None,
) -> go.Figure:
    n_clusters = len(np.unique(labels))
    fig = go.Figure()

    for k in range(n_clusters):
        mask = labels == k
        hover_text = [f"Consumer {cid}" for cid in np.array(consumer_ids)[mask]]
        if archetypes is not None:
            arch_arr = np.array(archetypes)
            hover_text = [
                f"Consumer {cid}<br>Archetype: {arch}"
                for cid, arch in zip(np.array(consumer_ids)[mask], arch_arr[mask])
            ]

        fig.add_trace(go.Scatter(
            x=pca_coords[mask, 0],
            y=pca_coords[mask, 1],
            mode="markers",
            name=f"Cluster {k}",
            marker=dict(size=8, color=CLUSTER_COLORS[k % len(CLUSTER_COLORS)],
                        opacity=0.8, line=dict(width=0.5, color="white")),
            text=hover_text,
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=f"PCA 2D Projection of Clusters (k={n_clusters})",
        xaxis=dict(
            title=f"PC1 ({pca_variance[0]*100:.1f}% variance)",
            **AXIS_DEFAULTS,
        ),
        yaxis=dict(
            title=f"PC2 ({pca_variance[1]*100:.1f}% variance)",
            **AXIS_DEFAULTS,
        ),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. Validation Indices
# ─────────────────────────────────────────────────────────────────────────────

def plot_validation_indices(validation_df: pd.DataFrame, recommendations: dict) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Silhouette Score ↑", "Davies-Bouldin Index ↓", "Dunn Index ↑"),
    )
    k_vals = validation_df.index.tolist()

    cols_info = [
        ("Silhouette ↑",      ACCENT,    "#ff6b6b", recommendations["best_silhouette_k"]),
        ("Davies-Bouldin ↓",  "#f0a500", "#ff6b6b", recommendations["best_db_k"]),
        ("Dunn ↑",            "#a78bfa", "#ff6b6b", recommendations["best_dunn_k"]),
    ]

    for col_idx, (col_name, line_col, star_col, best_k) in enumerate(cols_info, start=1):
        fig.add_trace(go.Scatter(
            x=k_vals,
            y=validation_df[col_name].tolist(),
            mode="lines+markers",
            name=col_name,
            line=dict(color=line_col, width=2.5),
            marker=dict(size=8, color=line_col),
            showlegend=False,
        ), row=1, col=col_idx)

        # Star on best k
        fig.add_trace(go.Scatter(
            x=[best_k],
            y=[validation_df.loc[best_k, col_name]],
            mode="markers",
            marker=dict(size=14, color=star_col, symbol="star"),
            showlegend=False,
            hovertemplate=f"Best k={best_k}<extra></extra>",
        ), row=1, col=col_idx)

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Cluster Validity Indices Across k Values",
        height=350,
    )
    for i in range(1, 4):
        fig.update_xaxes(
            title_text="k", tickvals=k_vals, **AXIS_DEFAULTS, row=1, col=i
        )
        fig.update_yaxes(**AXIS_DEFAULTS, row=1, col=i)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7. Radar Chart — Cluster Profiles (segment features)
# ─────────────────────────────────────────────────────────────────────────────

def plot_radar_profiles(df_features: pd.DataFrame, labels: np.ndarray) -> go.Figure:
    from feature_extraction import SEGMENT_COLS, FEATURE_LABELS

    df = df_features[SEGMENT_COLS].copy()
    df["cluster"] = labels
    profile = df.groupby("cluster").mean()

    radar_labels = [FEATURE_LABELS.get(c, c) for c in SEGMENT_COLS]
    radar_labels_closed = radar_labels + [radar_labels[0]]  # close the loop

    fig = go.Figure()
    for k in profile.index:
        values = profile.loc[k, SEGMENT_COLS].tolist()
        values_closed = values + [values[0]]
        fig.add_trace(go.Scatterpolar(
            r=values_closed,
            theta=radar_labels_closed,
            fill="toself",
            name=f"Cluster {k}",
            line=dict(color=CLUSTER_COLORS[k % len(CLUSTER_COLORS)], width=2),
            opacity=0.75,
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Cluster Profiles — Time Segment Consumption (%)",
        polar=dict(
            bgcolor=BG_COLOR,
            radialaxis=dict(
                visible=True,
                color=TEXT_COLOR,
                gridcolor=GRID_COLOR,
            ),
            angularaxis=dict(color=TEXT_COLOR, gridcolor=GRID_COLOR),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
        height=480,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 8. Cluster Size Bar Chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_cluster_sizes(labels: np.ndarray) -> go.Figure:
    unique, counts = np.unique(labels, return_counts=True)
    colors = [CLUSTER_COLORS[k % len(CLUSTER_COLORS)] for k in unique]

    fig = go.Figure(go.Bar(
        x=[f"Cluster {k}" for k in unique],
        y=counts,
        marker_color=colors,
        text=counts,
        textposition="outside",
        textfont=dict(color=TEXT_COLOR),
    ))
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Number of Consumers per Cluster",
        xaxis=dict(title="Cluster", **AXIS_DEFAULTS),
        yaxis=dict(title="Count", **AXIS_DEFAULTS),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 9. Feature Heatmap per Cluster
# ─────────────────────────────────────────────────────────────────────────────

def plot_cluster_feature_heatmap(
    df_features: pd.DataFrame,
    labels: np.ndarray,
    feature_labels: dict,
) -> go.Figure:
    df = df_features.copy()
    df["cluster"] = labels
    profile = df.groupby("cluster").mean()

    # Normalize each feature column to [0,1] for visual comparison
    norm_profile = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    col_labels = [feature_labels.get(c, c) for c in norm_profile.columns]

    fig = go.Figure(go.Heatmap(
        z=norm_profile.values,
        x=col_labels,
        y=[f"Cluster {k}" for k in norm_profile.index],
        colorscale="Turbo",
        colorbar=dict(title="Normalized\nValue"),
        text=profile.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=9),
    ))
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Cluster Feature Profile Heatmap (Normalized)",
        height=300 + 60 * len(np.unique(labels)),
        xaxis=dict(tickangle=-40, tickfont=dict(size=10)),
        yaxis=dict(tickfont=dict(size=11)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 10. Weekend vs Workday by Cluster
# ─────────────────────────────────────────────────────────────────────────────

def plot_weekend_workday(df_features: pd.DataFrame, labels: np.ndarray) -> go.Figure:
    df = df_features[["pct_weekend", "pct_workday"]].copy()
    df["cluster"] = labels
    profile = df.groupby("cluster").mean().reset_index()

    fig = go.Figure()
    for _, row in profile.iterrows():
        k = int(row["cluster"])
        color = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
        fig.add_trace(go.Bar(
            name=f"Cluster {k} — Workday",
            x=[f"Cluster {k}"],
            y=[row["pct_workday"]],
            marker_color=color,
            opacity=0.9,
        ))
        fig.add_trace(go.Bar(
            name=f"Cluster {k} — Weekend",
            x=[f"Cluster {k}"],
            y=[row["pct_weekend"]],
            marker_color=color,
            opacity=0.45,
            marker_pattern_shape="/",
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Weekend vs Workday Consumption (%) per Cluster",
        barmode="group",
        xaxis=dict(title="Cluster", **AXIS_DEFAULTS),
        yaxis=dict(title="Consumption (%)", **AXIS_DEFAULTS),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 11. Box plot — daily consumption per cluster
# ─────────────────────────────────────────────────────────────────────────────

def plot_consumption_boxplot(
    df_raw: pd.DataFrame,
    labels: np.ndarray,
    consumer_ids: np.ndarray,
) -> go.Figure:
    """Box plot of daily total consumption per cluster."""
    label_map = dict(zip(consumer_ids, labels))
    df_daily = (
        df_raw.assign(date=lambda d: d["timestamp"].dt.date)
              .groupby(["consumer_id", "date"], as_index=False)["consumption_kw"].sum()
    )
    df_daily["cluster"] = df_daily["consumer_id"].map(label_map)
    df_daily = df_daily.dropna(subset=["cluster"])
    df_daily["cluster"] = df_daily["cluster"].astype(int)

    fig = go.Figure()
    for k in sorted(df_daily["cluster"].unique()):
        sub = df_daily[df_daily["cluster"] == k]["consumption_kw"]
        fig.add_trace(go.Box(
            y=sub,
            name=f"Cluster {k}",
            marker_color=CLUSTER_COLORS[k % len(CLUSTER_COLORS)],
            boxmean="sd",
            line=dict(width=2),
        ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Daily Consumption Distribution per Cluster",
        xaxis=dict(title="Cluster", **AXIS_DEFAULTS),
        yaxis=dict(title="kWh / day", **AXIS_DEFAULTS),
    )
    return fig
