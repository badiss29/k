"""
app.py
------
K-means Electricity Consumer Clustering — Streamlit Dashboard
Uses REAL data from the Irish Smart Meter Trial (Residential & SME).

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ── Page config must be first ──────────────────────────────────────────────────
st.set_page_config(
    page_title="K-means Electricity Clustering",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0c14 0%, #0f1117 50%, #111827 100%); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0f1e 0%, #111827 100%);
    border-right: 1px solid #1e2130;
}
[data-testid="stSidebar"] * { color: #d0d8f0 !important; }
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1a1d2e, #1e2340);
    border: 1px solid #2a2d40; border-radius: 12px;
    padding: 16px 20px; transition: transform 0.2s;
}
[data-testid="stMetric"]:hover { transform: translateY(-2px); }
[data-testid="stMetricValue"]  { color: #00d4aa !important; font-size: 1.8rem !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"]  { color: #8892b0 !important; font-size: 0.85rem !important; }
[data-testid="stTabs"] button  { background: transparent; border-radius: 8px 8px 0 0; color: #8892b0; font-weight: 500; padding: 10px 20px; transition: all 0.2s; }
[data-testid="stTabs"] button:hover { color: #00d4aa; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #00d4aa !important; border-bottom: 2px solid #00d4aa !important; background: rgba(0,212,170,0.05) !important; }
.info-box    { background: linear-gradient(135deg,rgba(0,212,170,.08),rgba(0,212,170,.03)); border-left: 4px solid #00d4aa; border-radius: 0 8px 8px 0; padding: 12px 16px; margin: 8px 0; color: #c8d8e8; font-size: 0.9rem; }
.warn-box    { background: linear-gradient(135deg,rgba(255,200,50,.08),transparent);       border-left: 4px solid #f0a500; border-radius: 0 8px 8px 0; padding: 12px 16px; margin: 8px 0; color: #c8d8e8; font-size: 0.9rem; }
.success-box { background: linear-gradient(135deg,rgba(100,255,150,.08),transparent);      border-left: 4px solid #4ade80; border-radius: 0 8px 8px 0; padding: 12px 16px; margin: 8px 0; color: #c8d8e8; font-size: 0.9rem; }
.section-title { font-size: 1.1rem; font-weight: 600; color: #00d4aa; letter-spacing: .5px; margin: 16px 0 8px 0; padding-bottom: 6px; border-bottom: 1px solid #1e2130; }
[data-testid="stPlotlyChart"] { border: 1px solid #1e2130; border-radius: 12px; overflow: hidden; }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0f1117; }
::-webkit-scrollbar-thumb { background: #2a2d3e; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #00d4aa; }
</style>
""", unsafe_allow_html=True)

# ── Module imports ─────────────────────────────────────────────────────────────
from data_loader import (
    load_data, get_dataset_stats, get_category_distribution,
    list_available_consumers, _read_single_csv,
)
from data_generator import generate_consumers
from feature_extraction import (
    extract_features, scale_features, get_feature_summary,
    ALL_FEATURE_COLS, FEATURE_LABELS,
)
from clustering import run_elbow, get_cluster_result, get_cluster_profiles, suggest_best_k
from validation import validate_all_k, recommend_best_k
import visualization as viz

# ── Plot constants ─────────────────────────────────────────────────────────────
_BG     = "#0f1117"
_GRID   = "#2a2d3e"
_TEXT   = "#e0e0e0"
_ACCENT = "#00d4aa"
_LAY    = dict(paper_bgcolor=_BG, plot_bgcolor=_BG,
               font=dict(color=_TEXT, family="Inter, sans-serif", size=12),
               margin=dict(l=50, r=30, t=60, b=50))
_AX     = dict(gridcolor=_GRID, zerolinecolor=_GRID, tickcolor=_TEXT, linecolor=_GRID)
_COLORS = px.colors.qualitative.Vivid


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL CHART HELPERS  (use "category" column from real data)
# ─────────────────────────────────────────────────────────────────────────────

def _plot_real_timeline(df_raw: pd.DataFrame, n_samples: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    all_ids = df_raw["consumer_id"].unique()
    sample_ids = rng.choice(all_ids, size=min(n_samples, len(all_ids)), replace=False)
    df_daily = (
        df_raw[df_raw["consumer_id"].isin(sample_ids)]
        .groupby(["consumer_id", "category", "date"], as_index=False)["consumption_kw"].sum()
    )
    fig = go.Figure()
    for i, cid in enumerate(sample_ids):
        sub = df_daily[df_daily["consumer_id"] == cid]
        if sub.empty:
            continue
        cat = sub["category"].iloc[0]
        fig.add_trace(go.Scatter(
            x=sub["date"].astype(str), y=sub["consumption_kw"],
            mode="lines", name=f"#{cid} ({cat})",
            line=dict(width=1.4), opacity=0.85,
        ))
    fig.update_layout(**_LAY,
        title="Daily kWh — Sample Consumers",
        xaxis=dict(title="Date", **_AX),
        yaxis=dict(title="kWh / day", **_AX),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
        hovermode="x unified",
    )
    return fig


def _plot_real_hourly_profiles(df_raw: pd.DataFrame):
    df_h = df_raw.groupby(["category", "hour"], as_index=False)["consumption_kw"].mean()
    seg_bands = [
        (7,  9,  "Early Morning",   "rgba(255,220,100,0.06)"),
        (9,  13, "Morning",         "rgba(100,200,255,0.06)"),
        (13, 17, "Early Afternoon", "rgba(100,255,200,0.06)"),
        (17, 21, "Late Afternoon",  "rgba(255,150,100,0.06)"),
        (21, 24, "Evening",         "rgba(200,100,255,0.06)"),
    ]
    fig = go.Figure()
    for x0, x1, lbl, col in seg_bands:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=col, line_width=0,
                      annotation_text=lbl, annotation_position="top left",
                      annotation=dict(font_size=9, font_color=_TEXT))
    for i, cat in enumerate(df_h["category"].unique()):
        sub = df_h[df_h["category"] == cat].sort_values("hour")
        fig.add_trace(go.Scatter(
            x=sub["hour"], y=sub["consumption_kw"],
            mode="lines+markers", name=cat,
            line=dict(width=2.5, color=_COLORS[i % len(_COLORS)]),
            marker=dict(size=6),
        ))
    fig.update_layout(**_LAY,
        title="Average Hourly Consumption Profile by Category",
        xaxis=dict(title="Hour of Day", tickvals=list(range(24)), **_AX),
        yaxis=dict(title="Avg kW", **_AX),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
    )
    return fig


def _plot_consumption_distribution(df_raw: pd.DataFrame):
    df_daily = df_raw.groupby(
        ["consumer_id", "category", "date"], as_index=False
    )["consumption_kw"].sum()
    fig = go.Figure()
    for i, cat in enumerate(sorted(df_daily["category"].unique())):
        sub = df_daily[df_daily["category"] == cat]["consumption_kw"]
        fig.add_trace(go.Box(
            y=sub, name=cat,
            marker_color=_COLORS[i % len(_COLORS)],
            boxmean="sd", line=dict(width=2),
        ))
    fig.update_layout(**_LAY,
        title="Daily kWh Distribution by Category",
        xaxis=dict(title="Category", **_AX),
        yaxis=dict(title="kWh / day", **_AX),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# DATA AVAILABILITY CHECK
# ─────────────────────────────────────────────────────────────────────────────
available    = list_available_consumers()
n_residential = len(available["Residential"])
n_sme         = len(available["SME"])

if n_residential == 0 and n_sme == 0:
    st.error("❌ No data found. Ensure CSV files exist in `data/Residential/Residential/` and `data/SME/SME/`.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="background:linear-gradient(135deg,#0d1117 0%,#1a1d2e 100%);
            border:1px solid #1e2130; border-radius:16px;
            padding:28px 36px; margin-bottom:24px;">
    <div style="display:flex; align-items:center; gap:20px;">
        <div style="font-size:3rem;line-height:1;">⚡</div>
        <div>
            <h1 style="color:#00d4aa;font-size:2rem;font-weight:700;margin:0;letter-spacing:-0.5px;">
                K-means Electricity Consumer Clustering
            </h1>
            <p style="color:#8892b0;font-size:0.95rem;margin:4px 0 0 0;">
                Irish Smart Meter Trial &nbsp;|&nbsp;
                {n_residential:,} Residential · {n_sme:,} SME consumers &nbsp;|&nbsp;
                Feature Extraction · K-means · Silhouette · Davies-Bouldin · Dunn
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📁 Dataset Selection")
    st.markdown("---")

    cat_options = []
    if n_residential > 0: cat_options.append("Residential")
    if n_sme > 0:         cat_options.append("SME")

    selected_cats = st.multiselect(
        "Consumer Categories", options=cat_options, default=cat_options,
        help="Which categories to include in the analysis",
    )
    if not selected_cats:
        st.error("Select at least one category.")
        st.stop()

    st.markdown(f"**Available:** {n_residential:,} Residential · {n_sme:,} SME")
    st.markdown("---")

    st.markdown("## 🔢 Sampling")
    use_all = st.checkbox(
        "Use ALL consumers ⚠️ (very slow)",
        value=False,
        help="Loading all 2,700+ consumers may take several minutes.",
    )

    if use_all:
        max_res = n_residential if "Residential" in selected_cats else 0
        max_sme = n_sme         if "SME"         in selected_cats else 0
        st.warning(f"Will load {max_res + max_sme:,} consumers.")
    else:
        max_per_cat = st.slider(
            "Max consumers per category", 20, 300, 80, 10,
            help="Randomly sample this many consumers per category",
        )
        max_res = max_per_cat if "Residential" in selected_cats else 0
        max_sme = max_per_cat if "SME"         in selected_cats else 0

    sample_seed = st.number_input("Sampling Seed", 0, 9999, 42)

    st.markdown("---")
    st.markdown("## 📅 Date Range")
    date_start = st.date_input(
        "Start date", value=pd.Timestamp("2009-07-14"),
        min_value=pd.Timestamp("2009-07-14"),
        max_value=pd.Timestamp("2010-12-31"),
    )
    date_end = st.date_input(
        "End date", value=pd.Timestamp("2010-12-31"),
        min_value=pd.Timestamp("2009-07-14"),
        max_value=pd.Timestamp("2010-12-31"),
    )
    if date_end <= date_start:
        st.error("End date must be after start date.")
        st.stop()

    st.markdown("---")
    st.markdown("## ⚙️ Clustering Parameters")
    k_min = st.slider("k min", 2, 5, 2)
    k_max = st.slider("k max", 4, 12, 8)
    if k_max <= k_min:
        k_max = k_min + 1

    chosen_k = st.slider("Selected k (clusters)", k_min, k_max, 3,
                          help="Number of clusters for detailed analysis")

    st.markdown("---")
    run_btn = st.button("▶  Run Analysis", use_container_width=True, type="primary")


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_pipeline(
    selected_cats_tuple,
    max_res, max_sme,
    sample_seed,
    date_start_str, date_end_str,
    k_min, k_max,
):
    """Full pipeline: load → feature extract → cluster → validate."""
    avail   = list_available_consumers()
    rng     = np.random.default_rng(sample_seed)
    max_map = {"Residential": max_res, "SME": max_sme}
    cats    = list(selected_cats_tuple)

    all_dfs  = []
    all_meta = []

    for cat in cats:
        files = avail.get(cat, [])
        limit = max_map.get(cat, len(files))
        if limit and limit < len(files):
            chosen = rng.choice(files, size=limit, replace=False).tolist()
        else:
            chosen = files

        for fpath in chosen:
            try:
                df_c = _read_single_csv(fpath, cat)
                if date_start_str:
                    df_c = df_c[df_c["date"] >= pd.Timestamp(date_start_str)]
                if date_end_str:
                    df_c = df_c[df_c["date"] <= pd.Timestamp(date_end_str)]
                if df_c.empty:
                    continue
                cid = int(df_c["consumer_id"].iloc[0])
                all_dfs.append(df_c)
                all_meta.append({"consumer_id": cid, "category": cat})
            except Exception:
                continue

    if not all_dfs:
        raise ValueError("No data loaded. Check date range and category selection.")

    df_raw  = pd.concat(all_dfs, ignore_index=True)
    df_meta = pd.DataFrame(all_meta)

    df_features      = extract_features(df_raw)
    X_scaled, scaler = scale_features(df_features)
    elbow            = run_elbow(X_scaled, k_min=k_min, k_max=k_max, seed=42)
    suggested_k      = suggest_best_k(elbow.k_values, elbow.inertias)
    val_df           = validate_all_k(X_scaled, elbow)
    recommendations  = recommend_best_k(val_df)

    return df_raw, df_meta, df_features, X_scaled, scaler, elbow, suggested_k, val_df, recommendations


# ─────────────────────────────────────────────────────────────────────────────
# TRIGGER PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
if "pipeline_done" not in st.session_state:
    st.session_state.pipeline_done = False

if run_btn or not st.session_state.pipeline_done:
    with st.spinner("⚡ Loading real consumer data and running pipeline…"):
        try:
            (
                df_raw, df_meta, df_features, X_scaled, scaler,
                elbow, suggested_k, val_df, recommendations,
            ) = run_pipeline(
                selected_cats_tuple=tuple(selected_cats),
                max_res=max_res, max_sme=max_sme,
                sample_seed=int(sample_seed),
                date_start_str=str(date_start),
                date_end_str=str(date_end),
                k_min=k_min, k_max=k_max,
            )
            st.session_state.update(dict(
                df_raw=df_raw, df_meta=df_meta, df_features=df_features,
                X_scaled=X_scaled, scaler=scaler, elbow=elbow,
                suggested_k=suggested_k, val_df=val_df,
                recommendations=recommendations, pipeline_done=True,
            ))
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()
else:
    df_raw          = st.session_state.df_raw
    df_meta         = st.session_state.df_meta
    df_features     = st.session_state.df_features
    X_scaled        = st.session_state.X_scaled
    scaler          = st.session_state.scaler
    elbow           = st.session_state.elbow
    suggested_k     = st.session_state.suggested_k
    val_df          = st.session_state.val_df
    recommendations = st.session_state.recommendations

# Validate chosen_k
if chosen_k not in elbow.k_values:
    chosen_k = elbow.k_values[0]

cluster_result     = get_cluster_result(elbow, chosen_k, df_features, scaler)
labels             = cluster_result.labels
consumer_ids       = df_features.index.tolist()
cat_map            = df_meta.set_index("consumer_id")["category"]
categories_ordered = [str(cat_map.get(cid, "?")) for cid in consumer_ids]


# ─────────────────────────────────────────────────────────────────────────────
# TOP METRICS
# ─────────────────────────────────────────────────────────────────────────────
stats = get_dataset_stats(df_raw, df_meta)
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("👥 Consumers",   f"{stats['n_consumers']:,}")
col2.metric("🏠 Residential", f"{stats['category_counts'].get('Residential', 0):,}")
col3.metric("🏭 SME",         f"{stats['category_counts'].get('SME', 0):,}")
col4.metric("📅 Days",        f"{stats['n_days']}")
col5.metric("⚡ Total kWh",   f"{stats['total_kwh']:,.0f}")
col6.metric("🎯 Selected k",  f"{chosen_k}", delta=f"Suggested: {suggested_k}")

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data Overview",
    "🔬 Feature Extraction",
    "⚙️ Clustering",
    "✅ Validation",
    "📈 Cluster Profiles",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATA OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown("**Sample Raw Hourly Data**")
        disp = df_raw[["consumer_id", "category", "timestamp", "hour", "weekday", "consumption_kw"]].head(200).copy()
        disp["timestamp"]      = disp["timestamp"].astype(str)
        disp["consumption_kw"] = disp["consumption_kw"].round(4)
        st.dataframe(disp, use_container_width=True, height=280)

    with col_b:
        st.markdown("**Category Distribution**")
        dist_df = get_category_distribution(df_meta)
        st.dataframe(dist_df, use_container_width=True, hide_index=True, height=120)
        st.markdown(f"""
        <div class="info-box">
        <b>Source:</b> Irish Smart Meter Trial (CER)<br>
        <b>Period:</b> {stats['date_start']} → {stats['date_end']}<br>
        <b>Resolution:</b> Hourly · kW<br>
        <b>Records loaded:</b> {stats['total_rows']:,}
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        <b>Residential:</b> Domestic consumers — typically peak evening/night.<br>
        <b>SME:</b> Small & Medium Enterprises — business-hours dominated.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Daily Consumption Timeline — Sample Consumers</div>', unsafe_allow_html=True)
    fig_tl = _plot_real_timeline(df_raw, n_samples=10, seed=int(sample_seed))
    st.plotly_chart(fig_tl, use_container_width=True)

    st.markdown('<div class="section-title">Average Hourly Profile by Category</div>', unsafe_allow_html=True)
    fig_hp = _plot_real_hourly_profiles(df_raw)
    st.plotly_chart(fig_hp, use_container_width=True)

    st.markdown('<div class="section-title">Daily kWh Distribution by Category</div>', unsafe_allow_html=True)
    fig_dist = _plot_consumption_distribution(df_raw)
    st.plotly_chart(fig_dist, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Extracted Feature Matrix (14 Features per Consumer)</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    <b>1–6:</b> % consumption in each of 6 time segments &nbsp;|&nbsp;
    <b>7–12:</b> Total & average kWh (annual/monthly/weekly/daily/hourly) &nbsp;|&nbsp;
    <b>13–14:</b> % weekend vs workday.
    </div>
    """, unsafe_allow_html=True)

    disp_feat = df_features.copy()
    disp_feat.columns  = [FEATURE_LABELS.get(c, c) for c in disp_feat.columns]
    disp_feat.index.name = "Consumer ID"
    disp_feat["Category"] = [str(cat_map.get(cid, "?")) for cid in disp_feat.index]
    cols_order = ["Category"] + [c for c in disp_feat.columns if c != "Category"]
    st.dataframe(disp_feat[cols_order].round(3), use_container_width=True, height=320)

    col_fa, col_fb = st.columns(2)
    with col_fa:
        st.markdown('<div class="section-title">Feature Summary Statistics</div>', unsafe_allow_html=True)
        summary = get_feature_summary(df_features)
        st.dataframe(summary[["mean", "std", "min", "max"]], use_container_width=True)
    with col_fb:
        st.markdown('<div class="section-title">Time Segment Definitions</div>', unsafe_allow_html=True)
        seg_df = pd.DataFrame([
            {"Segment": "Early Morning",    "Hours": "07:00–08:59"},
            {"Segment": "Morning",          "Hours": "09:00–12:59"},
            {"Segment": "Early Afternoon",  "Hours": "13:00–16:59"},
            {"Segment": "Late Afternoon",   "Hours": "17:00–20:59"},
            {"Segment": "Evening",          "Hours": "21:00–00:59"},
            {"Segment": "Night",            "Hours": "01:00–06:59"},
        ])
        st.dataframe(seg_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Feature Correlation Matrix</div>', unsafe_allow_html=True)
    fig_corr = viz.plot_correlation_heatmap(df_features, FEATURE_LABELS)
    st.plotly_chart(fig_corr, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Elbow Method — Inertia vs k</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-box">
    WCSS (Within-Cluster Sum of Squares) plotted for k = {k_min} to {k_max}.
    Maximum curvature suggests <b>k = {suggested_k}</b> as the optimal number of clusters.
    </div>
    """, unsafe_allow_html=True)
    fig_elbow = viz.plot_elbow(elbow, best_k=suggested_k)
    st.plotly_chart(fig_elbow, use_container_width=True)

    st.markdown(f'<div class="section-title">K-means Results — k = {chosen_k} Clusters</div>', unsafe_allow_html=True)
    unique_labels, counts = np.unique(labels, return_counts=True)
    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("Clusters",         chosen_k)
    cm2.metric("Inertia",          f"{cluster_result.inertia:,.1f}")
    cm3.metric("Largest Cluster",  f"{counts.max()} consumers")
    cm4.metric("Smallest Cluster", f"{counts.min()} consumers")

    col_cl, col_cr = st.columns(2)
    with col_cl:
        fig_sz = viz.plot_cluster_sizes(labels)
        st.plotly_chart(fig_sz, use_container_width=True)
    with col_cr:
        st.markdown('<div class="section-title">Category × Cluster Cross-tab</div>', unsafe_allow_html=True)
        assign_df = pd.DataFrame({
            "Consumer ID": consumer_ids,
            "Category":    categories_ordered,
            "Cluster":     labels,
        })
        crosstab = pd.crosstab(
            assign_df["Category"], assign_df["Cluster"],
            margins=True, margins_name="Total",
        )
        crosstab.columns = [
            f"Cluster {c}" if c != "Total" else "Total" for c in crosstab.columns
        ]
        st.dataframe(crosstab, use_container_width=True)

        st.markdown('<div class="section-title">Sample Assignments</div>', unsafe_allow_html=True)
        st.dataframe(assign_df.head(80), use_container_width=True, height=200, hide_index=True)

    st.markdown('<div class="section-title">PCA 2D Projection of Clusters</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    PCA reduces the 14-feature space to 2D. Colors = cluster. Hover to see consumer ID and category.
    </div>
    """, unsafe_allow_html=True)
    fig_pca = viz.plot_pca_scatter(
        pca_coords=cluster_result.pca_coords,
        labels=labels,
        pca_variance=cluster_result.pca_variance,
        consumer_ids=consumer_ids,
        archetypes=categories_ordered,
    )
    st.plotly_chart(fig_pca, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">Cluster Validity Indices</div>', unsafe_allow_html=True)

    consensus = recommendations["consensus_k"]
    best_sil  = recommendations["best_silhouette_k"]
    best_db   = recommendations["best_db_k"]
    best_dunn = recommendations["best_dunn_k"]

    st.markdown(f"""
    <div class="success-box">
    <b>🎯 Recommended k = {consensus}</b> (consensus from all three indices)<br>
    &nbsp;&nbsp;• Best Silhouette: k = {best_sil} &nbsp;|&nbsp;
    Best Davies-Bouldin: k = {best_db} &nbsp;|&nbsp;
    Best Dunn: k = {best_dunn}
    </div>
    """, unsafe_allow_html=True)

    sil_val  = val_df.loc[chosen_k, "Silhouette ↑"]
    db_val   = val_df.loc[chosen_k, "Davies-Bouldin ↓"]
    dunn_val = val_df.loc[chosen_k, "Dunn ↑"]

    cv1, cv2, cv3 = st.columns(3)
    with cv1:
        st.markdown(f"""
        <div style="background:#1a1d2e;border:1px solid #2a2d40;border-radius:10px;padding:16px;">
        <div style="color:#00d4aa;font-weight:600;font-size:0.95rem;">📐 Silhouette Score — k={chosen_k}</div>
        <div style="color:#00d4aa;font-size:2rem;font-weight:700;margin:8px 0;">{sil_val:.4f}</div>
        <div style="color:#8892b0;font-size:0.82rem;">
        Similarity of each consumer to its cluster vs others.<br>
        <b>Range:</b> [-1, 1] &nbsp; <b style="color:#00d4aa;">Higher = Better</b>
        </div></div>
        """, unsafe_allow_html=True)
    with cv2:
        st.markdown(f"""
        <div style="background:#1a1d2e;border:1px solid #2a2d40;border-radius:10px;padding:16px;">
        <div style="color:#f0a500;font-weight:600;font-size:0.95rem;">📉 Davies-Bouldin — k={chosen_k}</div>
        <div style="color:#f0a500;font-size:2rem;font-weight:700;margin:8px 0;">{db_val:.4f}</div>
        <div style="color:#8892b0;font-size:0.82rem;">
        Within-cluster scatter / between-cluster separation.<br>
        <b>Range:</b> [0, +∞) &nbsp; <b style="color:#f0a500;">Lower = Better</b>
        </div></div>
        """, unsafe_allow_html=True)
    with cv3:
        st.markdown(f"""
        <div style="background:#1a1d2e;border:1px solid #2a2d40;border-radius:10px;padding:16px;">
        <div style="color:#a78bfa;font-weight:600;font-size:0.95rem;">📏 Dunn Index — k={chosen_k}</div>
        <div style="color:#a78bfa;font-size:2rem;font-weight:700;margin:8px 0;">{dunn_val:.4f}</div>
        <div style="color:#8892b0;font-size:0.82rem;">
        Min inter-cluster distance / max cluster diameter.<br>
        <b>Range:</b> (0, +∞) &nbsp; <b style="color:#a78bfa;">Higher = Better</b>
        </div></div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    fig_val = viz.plot_validation_indices(val_df, recommendations)
    st.plotly_chart(fig_val, use_container_width=True)

    st.markdown('<div class="section-title">Validity Index Table</div>', unsafe_allow_html=True)
    styled_val = (
        val_df.style
        .highlight_max(subset=["Silhouette ↑", "Dunn ↑"], color="#1a3a2a")
        .highlight_min(subset=["Davies-Bouldin ↓"],        color="#1a3a2a")
        .format("{:.4f}")
    )
    st.dataframe(styled_val, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — CLUSTER PROFILES
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown(f'<div class="section-title">Cluster Profiles — k = {chosen_k}</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Each cluster represents a typical electricity load profile.
    The radar chart shows the share of energy in each of the 6 time segments.
    </div>
    """, unsafe_allow_html=True)

    cp1, cp2 = st.columns([3, 2])
    with cp1:
        fig_radar = viz.plot_radar_profiles(df_features, labels)
        st.plotly_chart(fig_radar, use_container_width=True)
    with cp2:
        fig_we = viz.plot_weekend_workday(df_features, labels)
        st.plotly_chart(fig_we, use_container_width=True)

    st.markdown('<div class="section-title">Daily Consumption Distribution per Cluster</div>', unsafe_allow_html=True)
    fig_box = viz.plot_consumption_boxplot(df_raw, labels, np.array(consumer_ids))
    st.plotly_chart(fig_box, use_container_width=True)

    st.markdown('<div class="section-title">Feature Profile Heatmap (All 14 Features, Normalized)</div>', unsafe_allow_html=True)
    fig_heat = viz.plot_cluster_feature_heatmap(df_features, labels, FEATURE_LABELS)
    st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown('<div class="section-title">Cluster Mean Feature Values</div>', unsafe_allow_html=True)
    profile_df = get_cluster_profiles(df_features, labels, FEATURE_LABELS)
    st.dataframe(profile_df.round(3), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#4a5568;font-size:0.8rem;padding:8px;">
    ⚡ K-means Electricity Consumer Clustering &nbsp;|&nbsp;
    Irish Smart Meter Trial (CER) &nbsp;|&nbsp;
    Validation: Silhouette · Davies-Bouldin · Dunn
</div>
""", unsafe_allow_html=True)
