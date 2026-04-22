import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sqlite3
import time
import json
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SRC_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.symbols import TICKER_TO_NAME, TICKER_TO_SECTOR, SECTORS, SP500_TICKERS

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH      = PROJECT_ROOT / "data" / "sp500_pipeline.db"
HEALTH_PATH  = PROJECT_ROOT / "logs" / "health.json"

NUMERIC_COLS = [
    "close", "returns", "volatility_15", "volume_zscore",
    "trend_direction", "anomaly_score", "predicted_close", "pred_horizon",
]

# ── Color palette ─────────────────────────────────────────────────────────────
BULL_COLOR   = "#00d4a0"
BEAR_COLOR   = "#ff4560"
NEUTRAL_COLOR = "#a0aec0"
ACCENT_COLOR = "#7c3aed"
CHART_BG     = "rgba(0,0,0,0)"
GRID_COLOR   = "rgba(255,255,255,0.06)"

SECTOR_COLORS = px.colors.qualitative.Bold


# ── Custom CSS ────────────────────────────────────────────────────────────────

def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* Dark professional background */
    .stApp {
        background: #0a0e17;
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0d1220 !important;
        border-right: 1px solid rgba(124,58,237,0.25);
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #111827 0%, #1a2035 100%);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 16px !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    [data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(124,58,237,0.2);
    }

    [data-testid="stMetricLabel"] {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.72rem !important;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #64748b !important;
    }

    [data-testid="stMetricValue"] {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 1.6rem !important;
        color: #f1f5f9 !important;
    }

    /* Headings */
    h1, h2, h3 {
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    h1 { font-size: 1.8rem !important; color: #f8fafc !important; }
    h2 { font-size: 1.35rem !important; color: #e2e8f0 !important; }
    h3 { font-size: 1.1rem !important; color: #cbd5e1 !important; }

    /* Section dividers */
    .section-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 28px 0 16px 0;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(124,58,237,0.3);
    }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.06);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #4f46e5);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
        letter-spacing: 0.05em;
        padding: 8px 20px;
        transition: opacity 0.2s;
    }

    .stButton > button:hover { opacity: 0.85; }

    /* Status badge */
    .status-healthy {
        display: inline-block;
        background: rgba(0,212,160,0.15);
        color: #00d4a0;
        border: 1px solid rgba(0,212,160,0.3);
        border-radius: 20px;
        padding: 3px 12px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.05em;
    }

    /* Chart containers */
    .chart-card {
        background: linear-gradient(135deg, #111827 0%, #1a2035 100%);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 4px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }

    /* Market ticker tape strip */
    .ticker-strip {
        background: linear-gradient(90deg, #0d1220, #1a2035, #0d1220);
        border-top: 1px solid rgba(124,58,237,0.3);
        border-bottom: 1px solid rgba(124,58,237,0.3);
        padding: 8px 0;
        overflow: hidden;
        white-space: nowrap;
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)


# ── Chart theme helper ────────────────────────────────────────────────────────

def dark_layout(fig, title="", height=380):
    fig.update_layout(
        title=dict(text=title, font=dict(family="IBM Plex Sans", size=14, color="#e2e8f0"), x=0.02),
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font=dict(family="IBM Plex Sans", color="#94a3b8", size=11),
        height=height,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(255,255,255,0.08)",
            borderwidth=1,
            font=dict(size=10),
        ),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            zeroline=False,
            showline=False,
            tickfont=dict(family="IBM Plex Mono", size=9),
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            zeroline=False,
            showline=False,
            tickfont=dict(family="IBM Plex Mono", size=9),
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1e293b",
            bordercolor="rgba(255,255,255,0.1)",
            font=dict(family="IBM Plex Mono", size=10),
        ),
    )
    return fig


# ── Data helpers ──────────────────────────────────────────────────────────────

def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


@st.cache_data(ttl=5)
def fetch_latest_per_symbol() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(str(DB_PATH)) as conn:
            df = pd.read_sql_query("""
                SELECT g.*
                FROM gold_ml g
                INNER JOIN (
                    SELECT symbol, MAX(timestamp_utc) AS max_ts
                    FROM gold_ml GROUP BY symbol
                ) latest ON g.symbol = latest.symbol
                        AND g.timestamp_utc = latest.max_ts
                ORDER BY g.symbol ASC
            """, conn)
        if df.empty:
            return df
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return _coerce(df)
    except Exception as e:
        st.error(f"⚠️ DB read failed (latest): {e}")
        return pd.DataFrame()


@st.cache_data(ttl=5)
def fetch_gold_data(limit: int = 500) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(str(DB_PATH)) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM gold_ml ORDER BY timestamp_utc DESC LIMIT ?",
                conn, params=[limit]
            )
        if df.empty:
            return df
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return _coerce(df).sort_values("timestamp_utc").reset_index(drop=True)
    except Exception as e:
        st.error(f"⚠️ DB read failed (all): {e}")
        return pd.DataFrame()


@st.cache_data(ttl=5)
def fetch_symbol_history(symbol: str, limit: int = 200) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(str(DB_PATH)) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM gold_ml WHERE symbol=? ORDER BY timestamp_utc ASC LIMIT ?",
                conn, params=[symbol, limit]
            )
        if df.empty:
            return df
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return _coerce(df)
    except Exception as e:
        st.error(f"⚠️ DB read failed ({symbol}): {e}")
        return pd.DataFrame()


def load_health() -> dict:
    if HEALTH_PATH.exists():
        try:
            return json.loads(HEALTH_PATH.read_text())
        except Exception:
            pass
    return {}


# ── Chart builders ────────────────────────────────────────────────────────────

def chart_sector_returns(df_snap: pd.DataFrame):
    """Horizontal bar — avg return by sector."""
    df_snap["sector"] = df_snap["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    sector_avg = (
        df_snap.groupby("sector")["returns"]
        .mean().reset_index()
        .rename(columns={"returns": "avg_return"})
        .sort_values("avg_return")
    )
    sector_avg["pct"] = sector_avg["avg_return"] * 100
    colors = [BULL_COLOR if v >= 0 else BEAR_COLOR for v in sector_avg["pct"]]
    fig = go.Figure(go.Bar(
        x=sector_avg["pct"], y=sector_avg["sector"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.3f}%" for v in sector_avg["pct"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=10),
        hovertemplate="<b>%{y}</b><br>Avg Return: %{x:.4f}%<extra></extra>",
    ))
    fig = dark_layout(fig, "Sector Average Returns", height=360)
    fig.add_vline(x=0, line_width=1, line_color="rgba(255,255,255,0.2)")
    fig.update_xaxes(title_text="Avg Return (%)")
    fig.update_yaxes(tickfont=dict(size=10))
    return fig


def chart_sector_volatility(df_snap: pd.DataFrame):
    """Box plot of volatility distribution per sector."""
    df_snap = df_snap.copy()
    df_snap["sector"] = df_snap["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    df_snap["vol_pct"] = df_snap["volatility_15"] * 100

    sectors_sorted = (
        df_snap.groupby("sector")["vol_pct"].median()
        .sort_values(ascending=False).index.tolist()
    )

    fig = go.Figure()
    for i, sec in enumerate(sectors_sorted):
        vals = df_snap[df_snap["sector"] == sec]["vol_pct"]
        color = SECTOR_COLORS[i % len(SECTOR_COLORS)]
        fig.add_trace(go.Box(
            x=vals, name=sec,
            orientation="h",
            marker_color=color,
            line_width=1.5,
            boxmean=True,
            hovertemplate=f"<b>{sec}</b><br>Volatility: %{{x:.4f}}%<extra></extra>",
        ))
    fig = dark_layout(fig, "Volatility Distribution by Sector (15m)", height=400)
    fig.update_xaxes(title_text="15m Volatility (%)")
    return fig


def chart_return_distribution(df_snap: pd.DataFrame):
    """Histogram of cross-sectional returns."""
    returns_pct = df_snap["returns"] * 100
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=returns_pct,
        nbinsx=60,
        marker=dict(
            color=returns_pct.apply(lambda x: BULL_COLOR if x >= 0 else BEAR_COLOR),
            line=dict(width=0),
        ),
        opacity=0.85,
        name="Return",
        hovertemplate="Range: %{x:.3f}%<br>Count: %{y}<extra></extra>",
    ))
    fig = dark_layout(fig, "Cross-Sectional Return Distribution", height=300)
    fig.add_vline(x=0, line_width=1.5, line_color="rgba(255,255,255,0.35)", line_dash="dot")
    fig.add_vline(
        x=float(returns_pct.mean()), line_width=1.5,
        line_color=ACCENT_COLOR, line_dash="dash",
        annotation_text=f"μ={returns_pct.mean():+.3f}%",
        annotation_font=dict(family="IBM Plex Mono", size=10, color=ACCENT_COLOR),
        annotation_position="top right",
    )
    fig.update_xaxes(title_text="Return (%)")
    fig.update_yaxes(title_text="# Symbols")
    return fig


def chart_anomaly_scatter(df_snap: pd.DataFrame):
    """Scatter: anomaly score vs return, sized by volume z-score."""
    df = df_snap.copy()
    df["sector"] = df["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    df["name"]   = df["symbol"].map(TICKER_TO_NAME).fillna(df["symbol"])
    df["ret_pct"] = df["returns"] * 100
    df["bubble"]  = df["volume_zscore"].abs().clip(0.5, 8) * 5

    fig = px.scatter(
        df, x="ret_pct", y="anomaly_score",
        size="bubble", color="sector",
        hover_name="symbol",
        hover_data={"name": True, "ret_pct": ":.3f", "anomaly_score": ":.3f",
                    "volume_zscore": ":.2f", "bubble": False, "sector": False},
        color_discrete_sequence=SECTOR_COLORS,
        opacity=0.75,
    )
    fig = dark_layout(fig, "Anomaly Score vs. Return  (bubble = |Vol Z-Score|)", height=380)
    fig.update_xaxes(title_text="Return (%)", zeroline=True, zerolinecolor="rgba(255,255,255,0.15)")
    fig.update_yaxes(title_text="Anomaly Score")
    fig.update_traces(marker=dict(line=dict(width=0.5, color="rgba(255,255,255,0.15)")))
    return fig


def chart_treemap(df_snap: pd.DataFrame):
    """Treemap sized by close price, colored by return."""
    df = df_snap.copy()
    df["sector"] = df["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    df["name"]   = df["symbol"].map(TICKER_TO_NAME).fillna(df["symbol"])
    df["ret_pct"] = df["returns"] * 100
    df["size"]    = df["close"].clip(lower=1)

    fig = px.treemap(
        df, path=["sector", "symbol"],
        values="size",
        color="ret_pct",
        color_continuous_scale=[[0, BEAR_COLOR], [0.5, "#1e293b"], [1, BULL_COLOR]],
        color_continuous_midpoint=0,
        custom_data=["name", "ret_pct", "close"],
    )
    fig.update_traces(
        hovertemplate="<b>%{label}</b><br>%{customdata[0]}<br>Close: $%{customdata[2]:.2f}<br>Return: %{customdata[1]:+.3f}%<extra></extra>",
        textfont=dict(family="IBM Plex Mono", size=10),
        marker=dict(pad=dict(t=20, l=3, r=3, b=3)),
    )
    fig = dark_layout(fig, "S&P 500 Market Map — Return Heatmap", height=480)
    fig.update_layout(
        coloraxis_colorbar=dict(
            title="Return %",
            tickfont=dict(family="IBM Plex Mono", size=9),
            thickness=12, len=0.7,
        ),
        margin=dict(l=0, r=0, t=45, b=0),
    )
    return fig


def chart_top_volume_spikes(df_snap: pd.DataFrame):
    """Bar chart of top 20 volume Z-score spikes."""
    df = df_snap.copy()
    df["name"] = df["symbol"].map(TICKER_TO_NAME).fillna(df["symbol"])
    top = df.reindex(df["volume_zscore"].abs().sort_values(ascending=False).index).head(20)
    colors = [BULL_COLOR if v >= 0 else BEAR_COLOR for v in top["returns"]]

    fig = go.Figure(go.Bar(
        x=top["symbol"], y=top["volume_zscore"],
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.1f}σ" for v in top["volume_zscore"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=9),
        customdata=list(zip(top["name"], top["returns"] * 100)),
        hovertemplate="<b>%{x}</b> — %{customdata[0]}<br>Volume Z: %{y:.2f}σ<br>Return: %{customdata[1]:+.3f}%<extra></extra>",
    ))
    fig = dark_layout(fig, "Top 20 Volume Spikes (|Z-Score|)", height=320)
    fig.update_xaxes(tickfont=dict(family="IBM Plex Mono", size=9))
    fig.update_yaxes(title_text="Volume Z-Score (σ)")
    fig.add_hline(y=2, line_dash="dot", line_color="rgba(255,255,255,0.25)",
                  annotation_text="2σ threshold", annotation_font=dict(size=9))
    fig.add_hline(y=-2, line_dash="dot", line_color="rgba(255,255,255,0.25)")
    return fig


def chart_sector_bubble(df_snap: pd.DataFrame):
    """Sector bubble: x=avg_return, y=avg_vol, size=count, color=sector."""
    df = df_snap.copy()
    df["sector"] = df["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    agg = df.groupby("sector").agg(
        avg_return=("returns", "mean"),
        avg_vol=("volatility_15", "mean"),
        count=("symbol", "count"),
        anomalies=("is_anomaly", "sum"),
    ).reset_index()
    agg["avg_return_pct"] = agg["avg_return"] * 100
    agg["avg_vol_pct"]    = agg["avg_vol"] * 100

    fig = px.scatter(
        agg, x="avg_return_pct", y="avg_vol_pct",
        size="count", color="sector",
        text="sector",
        color_discrete_sequence=SECTOR_COLORS,
        size_max=55,
        hover_data={"anomalies": True, "count": True,
                    "avg_return_pct": ":.3f", "avg_vol_pct": ":.4f", "sector": False},
    )
    fig.update_traces(
        textposition="top center",
        textfont=dict(family="IBM Plex Mono", size=9),
        marker=dict(opacity=0.7, line=dict(width=1, color="rgba(255,255,255,0.2)")),
    )
    fig = dark_layout(fig, "Sector Risk-Return Profile  (bubble = # symbols)", height=380)
    fig.update_xaxes(title_text="Avg Return (%)", zeroline=True, zerolinecolor="rgba(255,255,255,0.15)")
    fig.update_yaxes(title_text="Avg Volatility 15m (%)")
    return fig


def chart_anomaly_heatmap(df_snap: pd.DataFrame):
    """Heatmap: anomaly count & avg score per sector vs trend direction."""
    df = df_snap.copy()
    df["sector"] = df["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    df["trend_label"] = df["trend_direction"].map({1: "Bull", -1: "Bear", 0: "Neutral"}).fillna("Neutral")

    pivot = df.groupby(["sector", "trend_label"])["anomaly_score"].mean().unstack(fill_value=0)
    for col in ["Bull", "Neutral", "Bear"]:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot[["Bull", "Neutral", "Bear"]]

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale=[[0, "#1e293b"], [0.5, "#7c3aed"], [1, "#ff4560"]],
        text=np.round(pivot.values, 3),
        texttemplate="%{text}",
        textfont=dict(family="IBM Plex Mono", size=10),
        hovertemplate="<b>%{y}</b> — %{x}<br>Avg Anomaly Score: %{z:.3f}<extra></extra>",
    ))
    fig = dark_layout(fig, "Avg Anomaly Score by Sector & Trend Direction", height=360)
    fig.update_xaxes(side="top")
    return fig


def chart_forecast_delta(df_snap: pd.DataFrame):
    """Bar chart: predicted_close vs close delta, top 30 by magnitude."""
    df = df_snap.copy()
    df["delta"] = df["predicted_close"] - df["close"]
    df["delta_pct"] = (df["delta"] / df["close"].replace(0, np.nan)) * 100
    top = df.reindex(df["delta_pct"].abs().sort_values(ascending=False).index).head(30)
    colors = [BULL_COLOR if v >= 0 else BEAR_COLOR for v in top["delta_pct"]]

    fig = go.Figure(go.Bar(
        x=top["symbol"], y=top["delta_pct"],
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.2f}%" for v in top["delta_pct"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=9),
        hovertemplate="<b>%{x}</b><br>ML Edge: %{y:+.3f}%<extra></extra>",
    ))
    fig = dark_layout(fig, "Top 30 ML Forecast Edge  (Predicted − Current %)", height=320)
    fig.update_xaxes(tickfont=dict(family="IBM Plex Mono", size=9))
    fig.update_yaxes(title_text="Forecast Delta (%)")
    fig.add_hline(y=0, line_width=1, line_color="rgba(255,255,255,0.2)")
    return fig


# ── Page: Market Overview ─────────────────────────────────────────────────────

def page_overview(n_points: int):
    df_snap = fetch_latest_per_symbol()
    health  = load_health()

    if df_snap.empty:
        st.warning("⏳ Waiting for pipeline data… No records in `gold_ml` yet.")
        st.info("Run `python -m src.main` during NYSE market hours (09:30–16:00 ET).")
        return

    df_snap["sector"] = df_snap["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")

    # ── KPI row ───────────────────────────────────────────────────────────────
    st.markdown("### 📊 Live Market Snapshot")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    up   = (df_snap["returns"] > 0).sum()
    down = (df_snap["returns"] < 0).sum()
    flat = len(df_snap) - up - down
    k1.metric("Symbols Tracked",    len(df_snap))
    k2.metric("Advancing",          f"{up} ▲", delta=f"{up/len(df_snap)*100:.1f}%")
    k3.metric("Declining",          f"{down} ▼", delta=f"-{down/len(df_snap)*100:.1f}%")
    k4.metric("Anomalies",          int(df_snap["is_anomaly"].sum()),
              delta=f"of {len(df_snap)}")
    k5.metric("Avg Close",          f"${df_snap['close'].mean():.2f}")
    k6.metric("Avg 15m Volatility", f"{df_snap['volatility_15'].mean()*100:.3f}%")

    # ── Pipeline health ───────────────────────────────────────────────────────
    if health:
        st.markdown("### 🔍 Pipeline Health")
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Uptime (hrs)",  f"{health.get('uptime_hours', 0):.1f}")
        h2.metric("Batches",       health.get("batches_processed", 0))
        h3.metric("Max Latency",   f"{health.get('max_latency_ms', 0):.0f}ms")
        h4.metric("Status",        health.get("status", "unknown"))
        h5.metric("Alerts Fired",  health.get("alerts_fired", 0))
        if health.get("last_alert"):
            la = health["last_alert"]
            st.warning(f"📢 Last Alert: [{la['level']}] {la['msg']}")

    st.divider()

    # ── Row 1: Treemap (full width) ───────────────────────────────────────────
    st.markdown("### 🗺️ Market Map")
    st.plotly_chart(chart_treemap(df_snap), use_container_width=True)

    # ── Row 2: Sector returns + Sector bubble ─────────────────────────────────
    st.markdown("### 📈 Sector Analysis")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_sector_returns(df_snap), use_container_width=True)
    with c2:
        st.plotly_chart(chart_sector_bubble(df_snap), use_container_width=True)

    # ── Row 3: Volatility distribution + Return distribution ──────────────────
    st.markdown("### 📉 Distribution Analysis")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(chart_return_distribution(df_snap), use_container_width=True)
    with c4:
        st.plotly_chart(chart_top_volume_spikes(df_snap), use_container_width=True)

    # ── Row 4: Anomaly scatter + Anomaly heatmap ──────────────────────────────
    st.markdown("### 🚨 Anomaly Intelligence")
    c5, c6 = st.columns([3, 2])
    with c5:
        st.plotly_chart(chart_anomaly_scatter(df_snap), use_container_width=True)
    with c6:
        st.plotly_chart(chart_anomaly_heatmap(df_snap), use_container_width=True)

    # ── Row 5: ML forecast delta ──────────────────────────────────────────────
    st.markdown("### 🤖 ML Forecast Edge")
    st.plotly_chart(chart_forecast_delta(df_snap), use_container_width=True)

    # ── Row 6: Sector volatility box ──────────────────────────────────────────
    st.markdown("### 📊 Volatility Profile")
    st.plotly_chart(chart_sector_volatility(df_snap), use_container_width=True)

    # ── Row 7: Top movers tables ──────────────────────────────────────────────
    st.markdown("### 🏆 Top Movers")
    col_up, col_down = st.columns(2)
    with col_up:
        st.markdown("#### 🟢 Top 10 Gainers")
        g = df_snap.nlargest(10, "returns")[["symbol","close","returns","volume_zscore","anomaly_score","is_anomaly"]].copy()
        g["name"]    = g["symbol"].map(TICKER_TO_NAME)
        g["sector"]  = g["symbol"].map(TICKER_TO_SECTOR)
        g["returns"] = (g["returns"] * 100).map("{:+.3f}%".format)
        g["close"]   = g["close"].map("${:.2f}".format)
        g["anomaly_score"] = g["anomaly_score"].map("{:.3f}".format)
        g["is_anomaly"] = g["is_anomaly"].map(lambda x: "⚠️" if x == 1 else "—")
        st.dataframe(
            g[["symbol","name","sector","close","returns","volume_zscore","anomaly_score","is_anomaly"]],
            use_container_width=True, hide_index=True
        )
    with col_down:
        st.markdown("#### 🔴 Top 10 Decliners")
        l = df_snap.nsmallest(10, "returns")[["symbol","close","returns","volume_zscore","anomaly_score","is_anomaly"]].copy()
        l["name"]    = l["symbol"].map(TICKER_TO_NAME)
        l["sector"]  = l["symbol"].map(TICKER_TO_SECTOR)
        l["returns"] = (l["returns"] * 100).map("{:+.3f}%".format)
        l["close"]   = l["close"].map("${:.2f}".format)
        l["anomaly_score"] = l["anomaly_score"].map("{:.3f}".format)
        l["is_anomaly"] = l["is_anomaly"].map(lambda x: "⚠️" if x == 1 else "—")
        st.dataframe(
            l[["symbol","name","sector","close","returns","volume_zscore","anomaly_score","is_anomaly"]],
            use_container_width=True, hide_index=True
        )

    # ── Row 8: Highest anomaly scores ─────────────────────────────────────────
    c7, c8 = st.columns(2)
    with c7:
        st.markdown("#### ⚠️ Highest Anomaly Scores")
        anom = df_snap.nlargest(10, "anomaly_score")[["symbol","sector","close","returns","anomaly_score","volume_zscore"]].copy()
        anom["name"]    = anom["symbol"].map(TICKER_TO_NAME)
        anom["returns"] = (anom["returns"] * 100).map("{:+.3f}%".format)
        anom["close"]   = anom["close"].map("${:.2f}".format)
        anom["anomaly_score"] = anom["anomaly_score"].map("{:.4f}".format)
        st.dataframe(anom[["symbol","name","sector","close","returns","anomaly_score","volume_zscore"]],
                     use_container_width=True, hide_index=True)
    with c8:
        st.markdown("#### 🤖 Best ML Forecast Upside")
        df_snap_copy = df_snap.copy()
        df_snap_copy["delta_pct"] = (df_snap_copy["predicted_close"] - df_snap_copy["close"]) / df_snap_copy["close"].replace(0, np.nan) * 100
        best_ml = df_snap_copy.nlargest(10, "delta_pct")[["symbol","sector","close","predicted_close","delta_pct"]].copy()
        best_ml["name"]           = best_ml["symbol"].map(TICKER_TO_NAME)
        best_ml["close"]          = best_ml["close"].map("${:.2f}".format)
        best_ml["predicted_close"]= best_ml["predicted_close"].map("${:.2f}".format)
        best_ml["delta_pct"]      = best_ml["delta_pct"].map("{:+.3f}%".format)
        st.dataframe(best_ml[["symbol","name","sector","close","predicted_close","delta_pct"]],
                     use_container_width=True, hide_index=True)


# ── Page: Full S&P 500 Table ──────────────────────────────────────────────────

def page_full_table():
    st.subheader("📋 All S&P 500 Constituents — Latest Snapshot")

    df_snap = fetch_latest_per_symbol()
    if df_snap.empty:
        st.warning("No data yet. Pipeline hasn't run.")
        return

    df_snap["name"]   = df_snap["symbol"].map(TICKER_TO_NAME).fillna("—")
    df_snap["sector"] = df_snap["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")

    # ── Sector summary bar ────────────────────────────────────────────────────
    sector_counts = df_snap.groupby("sector").agg(
        symbols=("symbol", "count"),
        anomalies=("is_anomaly", "sum"),
        avg_return=("returns", "mean"),
    ).reset_index()
    sector_counts["avg_return_pct"] = sector_counts["avg_return"] * 100

    fig_sum = go.Figure()
    fig_sum.add_trace(go.Bar(
        x=sector_counts["sector"], y=sector_counts["symbols"],
        name="Symbols", marker_color=ACCENT_COLOR, opacity=0.6,
        hovertemplate="%{x}<br>Symbols: %{y}<extra></extra>",
    ))
    fig_sum.add_trace(go.Bar(
        x=sector_counts["sector"], y=sector_counts["anomalies"],
        name="Anomalies", marker_color=BEAR_COLOR,
        hovertemplate="%{x}<br>Anomalies: %{y}<extra></extra>",
    ))
    fig_sum = dark_layout(fig_sum, "Symbols & Anomalies per Sector", height=260)
    fig_sum.update_layout(barmode="overlay")
    st.plotly_chart(fig_sum, use_container_width=True)

    # ── Filters ───────────────────────────────────────────────────────────────
    f1, f2, f3, f4 = st.columns([2, 2, 1, 1])
    with f1:
        search = st.text_input("🔍 Search ticker / company", "").strip().upper()
    with f2:
        sector_filter = st.multiselect("Filter by sector", ["All"] + SECTORS, default=["All"])
    with f3:
        anomaly_only = st.checkbox("⚠️ Anomalies only", value=False)
    with f4:
        trend_filter = st.selectbox("Trend", ["All", "🟢 Bull", "🔴 Bear", "⚪ Neutral"])

    view = df_snap.copy()
    if search:
        view = view[
            view["symbol"].str.contains(search, na=False) |
            view["name"].str.contains(search, case=False, na=False)
        ]
    if sector_filter and "All" not in sector_filter:
        view = view[view["sector"].isin(sector_filter)]
    if anomaly_only:
        view = view[view["is_anomaly"] == 1]
    if trend_filter != "All":
        t_map = {"🟢 Bull": 1, "🔴 Bear": -1, "⚪ Neutral": 0}
        view = view[view["trend_direction"] == t_map.get(trend_filter, 0)]

    disp = view[[
        "symbol", "name", "sector", "close", "returns",
        "volatility_15", "volume_zscore", "trend_direction",
        "anomaly_score", "is_anomaly", "predicted_close", "timestamp_utc",
    ]].copy()

    disp["returns"]         = (disp["returns"] * 100).map("{:+.3f}%".format)
    disp["volatility_15"]   = (disp["volatility_15"] * 100).map("{:.4f}%".format)
    disp["volume_zscore"]   = disp["volume_zscore"].map("{:.2f}".format)
    disp["anomaly_score"]   = disp["anomaly_score"].map("{:.3f}".format)
    disp["close"]           = disp["close"].map("${:.2f}".format)
    disp["predicted_close"] = disp["predicted_close"].map("${:.2f}".format)
    disp["trend_direction"] = disp["trend_direction"].map(
        lambda x: "🟢 Bull" if x == 1 else ("🔴 Bear" if x == -1 else "⚪ Neutral")
    )
    disp["is_anomaly"]    = disp["is_anomaly"].map(lambda x: "⚠️ Yes" if x == 1 else "—")
    disp["timestamp_utc"] = disp["timestamp_utc"].dt.strftime("%H:%M:%S")
    disp.columns = [
        "Ticker", "Company", "Sector", "Close", "Return",
        "Volatility 15m", "Vol Z-Score", "Trend",
        "Anomaly Score", "Anomaly", "ML Forecast", "Last Update",
    ]

    st.caption(f"Showing **{len(disp)}** of {len(df_snap)} symbols")
    st.dataframe(disp, use_container_width=True, hide_index=True, height=620)

    csv = disp.to_csv(index=False).encode()
    st.download_button("⬇️ Download CSV", data=csv,
                       file_name="sp500_snapshot.csv", mime="text/csv")


# ── Page: Symbol Deep-Dive ────────────────────────────────────────────────────

def page_symbol_drill():
    c1, c2 = st.columns([2, 1])
    with c1:
        symbol = st.selectbox(
            "Select ticker",
            options=SP500_TICKERS,
            format_func=lambda s: f"{s}  —  {TICKER_TO_NAME.get(s, '')}",
        )
    with c2:
        n_rows = st.slider("History rows", 50, 500, 150, 50)

    df = fetch_symbol_history(symbol, n_rows)
    if df.empty:
        st.info(f"No data for **{symbol}** yet.")
        return

    latest = df.iloc[-1]
    sector = TICKER_TO_SECTOR.get(symbol, "—")

    # ── KPI strip ─────────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Close",          f"${latest['close']:.2f}",
              delta=f"{latest['returns']*100:+.3f}%")
    m2.metric("15m Volatility", f"{latest['volatility_15']*100:.4f}%")
    m3.metric("Vol Z-Score",    f"{latest['volume_zscore']:.2f}",
              delta="⚠️ Spike" if abs(latest["volume_zscore"]) > 2 else "Normal")
    m4.metric("ML Forecast",    f"${latest['predicted_close']:.2f}",
              delta=f"{(latest['predicted_close']-latest['close'])/max(latest['close'],0.01)*100:+.2f}%")
    m5.metric("Anomaly Score",  f"{latest['anomaly_score']:.4f}",
              delta="⚠️ Alert" if latest["is_anomaly"] == 1 else "OK")
    m6.metric("Sector",         sector)

    # ── Price + forecast + Bollinger ──────────────────────────────────────────
    st.markdown("#### 📈 Price & ML Forecast")
    roll_mean = df["close"].rolling(20).mean()
    roll_std  = df["close"].rolling(20).std()
    bb_upper  = roll_mean + 2 * roll_std
    bb_lower  = roll_mean - 2 * roll_std

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp_utc"], y=bb_upper,
        mode="lines", line=dict(color="rgba(124,58,237,0.25)", width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp_utc"], y=bb_lower,
        mode="lines", fill="tonexty",
        fillcolor="rgba(124,58,237,0.08)",
        line=dict(color="rgba(124,58,237,0.25)", width=0),
        name="Bollinger Band (20)",
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp_utc"], y=roll_mean,
        mode="lines", name="MA(20)",
        line=dict(color=ACCENT_COLOR, dash="dot", width=1.2),
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp_utc"], y=df["close"],
        mode="lines+markers", name="Close",
        line=dict(color="#38bdf8", width=2),
        marker=dict(size=3),
    ))
    if df["predicted_close"].any():
        fig.add_trace(go.Scatter(
            x=df["timestamp_utc"], y=df["predicted_close"],
            mode="lines", name=f"ML Forecast ({int(latest['pred_horizon'])}m)",
            line=dict(color="#fb923c", dash="dash", width=2),
        ))
    anomalies = df[df["is_anomaly"] == 1]
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies["timestamp_utc"], y=anomalies["close"],
            mode="markers", name="⚠️ Anomaly",
            marker=dict(color=BEAR_COLOR, size=14, symbol="x", line=dict(width=2)),
        ))
    fig = dark_layout(fig, f"{symbol} — {TICKER_TO_NAME.get(symbol, '')}", height=400)
    fig.update_yaxes(title_text="Price ($)")
    fig.update_layout(legend=dict(orientation="h", y=1.05, x=0))
    st.plotly_chart(fig, use_container_width=True)

    # ── Returns bar + anomaly score ────────────────────────────────────────────
    st.markdown("#### 📊 Returns & Anomaly Score")
    fig_ret = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.6, 0.4], vertical_spacing=0.06)
    ret_colors = [BULL_COLOR if v >= 0 else BEAR_COLOR for v in df["returns"]]
    fig_ret.add_trace(go.Bar(
        x=df["timestamp_utc"], y=df["returns"] * 100,
        marker_color=ret_colors, name="Return (%)",
        hovertemplate="%{x}<br>Return: %{y:+.4f}%<extra></extra>",
    ), row=1, col=1)
    fig_ret.add_trace(go.Scatter(
        x=df["timestamp_utc"], y=df["anomaly_score"],
        mode="lines+markers", name="Anomaly Score",
        line=dict(color="#f472b6", width=1.5),
        marker=dict(
            size=[8 if v == 1 else 3 for v in df["is_anomaly"]],
            color=[BEAR_COLOR if v == 1 else "#f472b6" for v in df["is_anomaly"]],
            symbol=["x" if v == 1 else "circle" for v in df["is_anomaly"]],
        ),
        hovertemplate="%{x}<br>Score: %{y:.4f}<extra></extra>",
    ), row=2, col=1)
    fig_ret = dark_layout(fig_ret, "", height=360)
    fig_ret.update_yaxes(title_text="Return (%)", row=1, col=1)
    fig_ret.update_yaxes(title_text="Anomaly Score", row=2, col=1)
    fig_ret.update_layout(showlegend=True)
    st.plotly_chart(fig_ret, use_container_width=True)

    # ── Volume + volatility ────────────────────────────────────────────────────
    st.markdown("#### 📦 Volume Regime & Rolling Volatility")
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Bar(
        x=df["timestamp_utc"], y=df["volume_zscore"],
        name="Volume Z-Score",
        marker_color=[BEAR_COLOR if abs(v) > 2 else "#636efa" for v in df["volume_zscore"]],
        opacity=0.75,
        hovertemplate="%{x}<br>Vol Z: %{y:.2f}σ<extra></extra>",
    ), secondary_y=False)
    fig2.add_trace(go.Scatter(
        x=df["timestamp_utc"], y=df["volatility_15"] * 100,
        mode="lines", name="15m Volatility (%)",
        line=dict(color=BULL_COLOR, width=2),
        hovertemplate="%{x}<br>Vol: %{y:.4f}%<extra></extra>",
    ), secondary_y=True)
    fig2 = dark_layout(fig2, "", height=300)
    fig2.update_yaxes(title_text="Volume Z-Score", secondary_y=False, range=[-4, 6])
    fig2.update_yaxes(title_text="Volatility (%)", secondary_y=True, showgrid=False)
    fig2.update_layout(legend=dict(orientation="h", y=1.05, x=0))
    fig2.add_hline(y=2, line_dash="dot", line_color="rgba(255,69,96,0.4)",
                   annotation_text="2σ", annotation_font=dict(size=9))
    fig2.add_hline(y=-2, line_dash="dot", line_color="rgba(255,69,96,0.4)")
    st.plotly_chart(fig2, use_container_width=True)

    # ── Trend direction ────────────────────────────────────────────────────────
    st.markdown("#### 🧭 Trend Direction Timeline")
    trend_colors = {1: BULL_COLOR, -1: BEAR_COLOR, 0: NEUTRAL_COLOR}
    fig3 = go.Figure(go.Bar(
        x=df["timestamp_utc"],
        y=df["trend_direction"],
        marker_color=[trend_colors.get(v, NEUTRAL_COLOR) for v in df["trend_direction"]],
        name="Trend",
        hovertemplate="%{x}<br>Trend: %{y}<extra></extra>",
    ))
    fig3 = dark_layout(fig3, "", height=200)
    fig3.update_yaxes(tickvals=[-1, 0, 1], ticktext=["🔴 Bear", "⚪ Neutral", "🟢 Bull"])
    st.plotly_chart(fig3, use_container_width=True)

    # ── Raw data ───────────────────────────────────────────────────────────────
    with st.expander(f"📄 Raw data — {symbol} ({len(df)} rows)"):
        disp = df[[
            "timestamp_utc", "close", "returns", "volatility_15",
            "volume_zscore", "trend_direction", "anomaly_score",
            "is_anomaly", "predicted_close",
        ]].copy()
        disp["timestamp_utc"]   = disp["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
        disp["returns"]         = (disp["returns"] * 100).map("{:+.4f}%".format)
        disp["volatility_15"]   = (disp["volatility_15"] * 100).map("{:.5f}%".format)
        disp["volume_zscore"]   = disp["volume_zscore"].map("{:.3f}".format)
        disp["anomaly_score"]   = disp["anomaly_score"].map("{:.4f}".format)
        disp["close"]           = disp["close"].map("${:.2f}".format)
        disp["predicted_close"] = disp["predicted_close"].map("${:.2f}".format)
        disp["trend_direction"] = disp["trend_direction"].map(
            lambda x: "🟢" if x == 1 else ("🔴" if x == -1 else "⚪")
        )
        disp["is_anomaly"] = disp["is_anomaly"].map(lambda x: "⚠️" if x == 1 else "—")
        disp.columns = [
            "Timestamp", "Close", "Return", "Volatility 15m",
            "Vol Z-Score", "Trend", "Anomaly Score", "Anomaly", "ML Forecast",
        ]
        st.dataframe(disp, use_container_width=True, hide_index=True)
        csv = disp.to_csv(index=False).encode()
        st.download_button(f"⬇️ Download {symbol} CSV", data=csv,
                           file_name=f"{symbol}_history.csv", mime="text/csv")


# ── Page: Anomaly Monitor ─────────────────────────────────────────────────────

def page_anomaly_monitor():
    df_snap = fetch_latest_per_symbol()
    if df_snap.empty:
        st.warning("No data yet.")
        return

    df_snap["sector"] = df_snap["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    df_snap["name"]   = df_snap["symbol"].map(TICKER_TO_NAME).fillna("—")
    df_snap["ret_pct"] = df_snap["returns"] * 100

    # ── KPIs ──────────────────────────────────────────────────────────────────
    total_anomalies  = int(df_snap["is_anomaly"].sum())
    pct_anomalies    = total_anomalies / len(df_snap) * 100
    avg_score        = df_snap["anomaly_score"].mean()
    max_score_row    = df_snap.loc[df_snap["anomaly_score"].idxmax()]
    vol_spikes       = int((df_snap["volume_zscore"].abs() > 2).sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Anomalies",     total_anomalies, delta=f"{pct_anomalies:.1f}% of index")
    k2.metric("Avg Anomaly Score",   f"{avg_score:.4f}")
    k3.metric("Highest Score",       f"{max_score_row['anomaly_score']:.4f}",
              delta=max_score_row["symbol"])
    k4.metric("Volume Spikes (>2σ)", vol_spikes)
    k5.metric("Clean Symbols",       len(df_snap) - total_anomalies)

    st.divider()

    # ── Live anomaly feed table ───────────────────────────────────────────────
    st.markdown("### ⚡ Live Anomaly Feed")
    anomalies_df = df_snap[df_snap["is_anomaly"] == 1].sort_values("anomaly_score", ascending=False)
    if anomalies_df.empty:
        st.success("✅ No anomalies detected in the current snapshot.")
    else:
        disp = anomalies_df[["symbol","name","sector","close","ret_pct","volume_zscore","anomaly_score","predicted_close"]].copy()
        disp["close"]          = disp["close"].map("${:.2f}".format)
        disp["predicted_close"]= disp["predicted_close"].map("${:.2f}".format)
        disp["ret_pct"]        = disp["ret_pct"].map("{:+.3f}%".format)
        disp["volume_zscore"]  = disp["volume_zscore"].map("{:.2f}σ".format)
        disp["anomaly_score"]  = disp["anomaly_score"].map("{:.4f}".format)
        disp.columns = ["Ticker","Company","Sector","Close","Return","Vol Z-Score","Anomaly Score","ML Forecast"]
        st.dataframe(disp, use_container_width=True, hide_index=True, height=300)

    # ── Anomaly score distribution ────────────────────────────────────────────
    st.markdown("### 📊 Score Distribution")
    c1, c2 = st.columns(2)
    with c1:
        fig_hist = go.Figure(go.Histogram(
            x=df_snap["anomaly_score"], nbinsx=50,
            marker=dict(color=ACCENT_COLOR, line=dict(width=0)),
            opacity=0.85,
            hovertemplate="Score: %{x:.3f}<br>Count: %{y}<extra></extra>",
        ))
        threshold = df_snap[df_snap["is_anomaly"] == 1]["anomaly_score"].min() if total_anomalies else None
        if threshold:
            fig_hist.add_vline(x=threshold, line_dash="dash", line_color=BEAR_COLOR,
                               annotation_text="Anomaly threshold",
                               annotation_font=dict(size=9, color=BEAR_COLOR))
        fig_hist = dark_layout(fig_hist, "Anomaly Score Distribution (All Symbols)", height=320)
        fig_hist.update_xaxes(title_text="Anomaly Score")
        fig_hist.update_yaxes(title_text="# Symbols")
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        # Anomaly count per sector
        sec_anom = df_snap.groupby("sector").agg(
            total=("symbol", "count"),
            anomalies=("is_anomaly", "sum"),
        ).reset_index()
        sec_anom["rate"] = sec_anom["anomalies"] / sec_anom["total"] * 100
        sec_anom = sec_anom.sort_values("rate", ascending=True)
        fig_sec = go.Figure(go.Bar(
            x=sec_anom["rate"], y=sec_anom["sector"],
            orientation="h",
            marker=dict(
                color=sec_anom["rate"],
                colorscale=[[0, "#1e293b"], [0.5, ACCENT_COLOR], [1, BEAR_COLOR]],
                line=dict(width=0),
            ),
            text=[f"{v:.1f}%" for v in sec_anom["rate"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono", size=9),
            hovertemplate="<b>%{y}</b><br>Anomaly Rate: %{x:.1f}%<extra></extra>",
        ))
        fig_sec = dark_layout(fig_sec, "Anomaly Rate by Sector (%)", height=320)
        st.plotly_chart(fig_sec, use_container_width=True)

    # ── Anomaly score vs volume Z heatmap-style scatter ───────────────────────
    st.markdown("### 🔬 Anomaly vs Volume Regime")
    fig_av = go.Figure()
    for is_anom, label, color, size in [(0, "Normal", NEUTRAL_COLOR, 5), (1, "⚠️ Anomaly", BEAR_COLOR, 12)]:
        sub = df_snap[df_snap["is_anomaly"] == is_anom]
        fig_av.add_trace(go.Scatter(
            x=sub["volume_zscore"], y=sub["anomaly_score"],
            mode="markers", name=label,
            marker=dict(color=color, size=size, opacity=0.7,
                        line=dict(width=0.5, color="rgba(255,255,255,0.1)")),
            text=sub["symbol"],
            customdata=list(zip(sub["name"], sub["ret_pct"])),
            hovertemplate="<b>%{text}</b> — %{customdata[0]}<br>Vol Z: %{x:.2f}σ<br>Score: %{y:.4f}<br>Return: %{customdata[1]:+.3f}%<extra></extra>",
        ))
    fig_av = dark_layout(fig_av, "Anomaly Score vs Volume Z-Score", height=380)
    fig_av.update_xaxes(title_text="Volume Z-Score (σ)")
    fig_av.update_yaxes(title_text="Anomaly Score")
    fig_av.add_vline(x=2,  line_dash="dot", line_color="rgba(255,255,255,0.2)")
    fig_av.add_vline(x=-2, line_dash="dot", line_color="rgba(255,255,255,0.2)")
    st.plotly_chart(fig_av, use_container_width=True)

    # ── Top 20 by anomaly score ────────────────────────────────────────────────
    st.markdown("### 🏴 Top 20 Highest Anomaly Scores")
    top20 = df_snap.nlargest(20, "anomaly_score")
    fig_top = go.Figure(go.Bar(
        x=top20["symbol"], y=top20["anomaly_score"],
        marker=dict(
            color=top20["anomaly_score"],
            colorscale=[[0, ACCENT_COLOR], [1, BEAR_COLOR]],
            line=dict(width=0),
        ),
        text=[f"{v:.3f}" for v in top20["anomaly_score"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=9),
        customdata=list(zip(top20["name"], top20["ret_pct"])),
        hovertemplate="<b>%{x}</b> — %{customdata[0]}<br>Score: %{y:.4f}<br>Return: %{customdata[1]:+.3f}%<extra></extra>",
    ))
    fig_top = dark_layout(fig_top, "", height=300)
    fig_top.update_xaxes(tickfont=dict(family="IBM Plex Mono", size=9))
    fig_top.update_yaxes(title_text="Anomaly Score")
    st.plotly_chart(fig_top, use_container_width=True)


# ── Page: Sector Deep-Dive ────────────────────────────────────────────────────

def page_sector_deepdive():
    df_snap = fetch_latest_per_symbol()
    if df_snap.empty:
        st.warning("No data yet.")
        return

    df_snap["sector"] = df_snap["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    df_snap["name"]   = df_snap["symbol"].map(TICKER_TO_NAME).fillna("—")
    df_snap["ret_pct"] = df_snap["returns"] * 100

    selected_sector = st.selectbox("Select Sector", sorted(df_snap["sector"].unique()))
    sector_df = df_snap[df_snap["sector"] == selected_sector].copy()

    # ── Sector KPIs ───────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Symbols",         len(sector_df))
    k2.metric("Advancing",       int((sector_df["returns"] > 0).sum()))
    k3.metric("Declining",       int((sector_df["returns"] < 0).sum()))
    k4.metric("Avg Return",      f"{sector_df['ret_pct'].mean():+.3f}%")
    k5.metric("Avg Volatility",  f"{sector_df['volatility_15'].mean()*100:.4f}%")
    k6.metric("Anomalies",       int(sector_df["is_anomaly"].sum()))

    st.divider()

    # ── Return bars for all symbols in sector ─────────────────────────────────
    st.markdown("### 📊 Symbol Returns")
    sector_sorted = sector_df.sort_values("ret_pct")
    colors = [BULL_COLOR if v >= 0 else BEAR_COLOR for v in sector_sorted["ret_pct"]]
    fig_sym = go.Figure(go.Bar(
        x=sector_sorted["symbol"], y=sector_sorted["ret_pct"],
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.3f}%" for v in sector_sorted["ret_pct"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono", size=9),
        customdata=sector_sorted["name"].tolist(),
        hovertemplate="<b>%{x}</b> — %{customdata}<br>Return: %{y:+.3f}%<extra></extra>",
    ))
    fig_sym = dark_layout(fig_sym, f"{selected_sector} — Individual Symbol Returns", height=340)
    fig_sym.update_xaxes(tickfont=dict(family="IBM Plex Mono", size=9), tickangle=-45)
    fig_sym.update_yaxes(title_text="Return (%)")
    fig_sym.add_hline(y=0, line_width=1, line_color="rgba(255,255,255,0.2)")
    st.plotly_chart(fig_sym, use_container_width=True)

    # ── Volatility vs Return scatter ──────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🌐 Risk vs Return")
        fig_rv = go.Figure()
        for is_anom, label, color, size in [(0, "Normal", BULL_COLOR, 8), (1, "⚠️ Anomaly", BEAR_COLOR, 14)]:
            sub = sector_df[sector_df["is_anomaly"] == is_anom]
            fig_rv.add_trace(go.Scatter(
                x=sub["ret_pct"], y=sub["volatility_15"] * 100,
                mode="markers+text", name=label,
                text=sub["symbol"],
                textposition="top center",
                textfont=dict(family="IBM Plex Mono", size=8),
                marker=dict(color=color, size=size, opacity=0.8,
                            line=dict(width=1, color="rgba(255,255,255,0.15)")),
                hovertemplate="<b>%{text}</b><br>Return: %{x:+.3f}%<br>Volatility: %{y:.4f}%<extra></extra>",
            ))
        fig_rv = dark_layout(fig_rv, "Risk-Return Scatter (bubble=anomaly)", height=380)
        fig_rv.update_xaxes(title_text="Return (%)", zeroline=True, zerolinecolor="rgba(255,255,255,0.15)")
        fig_rv.update_yaxes(title_text="15m Volatility (%)")
        st.plotly_chart(fig_rv, use_container_width=True)

    with c2:
        st.markdown("### 📦 Volume Z-Score Distribution")
        fig_vd = go.Figure(go.Histogram(
            x=sector_df["volume_zscore"], nbinsx=30,
            marker=dict(
                color=sector_df["volume_zscore"].apply(lambda x: BEAR_COLOR if abs(x) > 2 else ACCENT_COLOR),
                line=dict(width=0),
            ),
            opacity=0.85,
            hovertemplate="Z: %{x:.2f}σ<br>Count: %{y}<extra></extra>",
        ))
        fig_vd = dark_layout(fig_vd, "Volume Z-Score Distribution", height=380)
        fig_vd.update_xaxes(title_text="Volume Z-Score")
        fig_vd.update_yaxes(title_text="# Symbols")
        fig_vd.add_vline(x=2, line_dash="dot", line_color="rgba(255,69,96,0.5)")
        fig_vd.add_vline(x=-2, line_dash="dot", line_color="rgba(255,69,96,0.5)")
        st.plotly_chart(fig_vd, use_container_width=True)

    # ── ML forecast vs close ──────────────────────────────────────────────────
    st.markdown("### 🤖 ML Forecast vs Current Price")
    sector_sorted2 = sector_df.sort_values("symbol")
    fig_ml = go.Figure()
    fig_ml.add_trace(go.Bar(
        x=sector_sorted2["symbol"], y=sector_sorted2["close"],
        name="Current Close", marker_color="#334155",
        hovertemplate="<b>%{x}</b><br>Close: $%{y:.2f}<extra></extra>",
    ))
    fig_ml.add_trace(go.Scatter(
        x=sector_sorted2["symbol"], y=sector_sorted2["predicted_close"],
        mode="markers", name="ML Forecast",
        marker=dict(color="#fb923c", size=8, symbol="diamond",
                    line=dict(width=1, color="rgba(255,255,255,0.2)")),
        hovertemplate="<b>%{x}</b><br>Forecast: $%{y:.2f}<extra></extra>",
    ))
    fig_ml = dark_layout(fig_ml, "Current Close vs ML Forecast", height=320)
    fig_ml.update_xaxes(tickfont=dict(family="IBM Plex Mono", size=9), tickangle=-45)
    fig_ml.update_yaxes(title_text="Price ($)")
    fig_ml.update_layout(barmode="overlay")
    st.plotly_chart(fig_ml, use_container_width=True)

    # ── Sector symbol table ────────────────────────────────────────────────────
    st.markdown(f"### 📋 {selected_sector} — All Symbols")
    tbl = sector_df[["symbol","name","close","ret_pct","volatility_15","volume_zscore",
                      "anomaly_score","is_anomaly","predicted_close","trend_direction"]].copy()
    tbl["close"]           = tbl["close"].map("${:.2f}".format)
    tbl["predicted_close"] = tbl["predicted_close"].map("${:.2f}".format)
    tbl["ret_pct"]         = tbl["ret_pct"].map("{:+.3f}%".format)
    tbl["volatility_15"]   = (tbl["volatility_15"] * 100).map("{:.4f}%".format)
    tbl["volume_zscore"]   = tbl["volume_zscore"].map("{:.2f}σ".format)
    tbl["anomaly_score"]   = tbl["anomaly_score"].map("{:.4f}".format)
    tbl["is_anomaly"]      = tbl["is_anomaly"].map(lambda x: "⚠️" if x == 1 else "—")
    tbl["trend_direction"] = tbl["trend_direction"].map(lambda x: "🟢" if x == 1 else ("🔴" if x == -1 else "⚪"))
    tbl.columns = ["Ticker","Company","Close","Return","Volatility 15m","Vol Z-Score",
                   "Anomaly Score","Anomaly","ML Forecast","Trend"]
    tbl = tbl.sort_values("Return", ascending=False)
    st.dataframe(tbl, use_container_width=True, hide_index=True)


# ── Page: ML Intelligence ─────────────────────────────────────────────────────

def page_ml_intelligence():
    df_snap = fetch_latest_per_symbol()
    if df_snap.empty:
        st.warning("No data yet.")
        return

    df_snap["sector"]    = df_snap["symbol"].map(TICKER_TO_SECTOR).fillna("Unknown")
    df_snap["name"]      = df_snap["symbol"].map(TICKER_TO_NAME).fillna("—")
    df_snap["ret_pct"]   = df_snap["returns"] * 100
    df_snap["delta"]     = df_snap["predicted_close"] - df_snap["close"]
    df_snap["delta_pct"] = (df_snap["delta"] / df_snap["close"].replace(0, np.nan)) * 100

    # ── KPIs ──────────────────────────────────────────────────────────────────
    bullish_forecast = (df_snap["delta_pct"] > 0).sum()
    bearish_forecast = (df_snap["delta_pct"] < 0).sum()
    avg_edge         = df_snap["delta_pct"].mean()
    best_row         = df_snap.loc[df_snap["delta_pct"].idxmax()]
    worst_row        = df_snap.loc[df_snap["delta_pct"].idxmin()]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Bullish Forecasts",  f"{bullish_forecast} ▲",
              delta=f"{bullish_forecast/len(df_snap)*100:.1f}%")
    k2.metric("Bearish Forecasts",  f"{bearish_forecast} ▼")
    k3.metric("Avg ML Edge",        f"{avg_edge:+.3f}%")
    k4.metric("Best Upside",        f"{best_row['delta_pct']:+.3f}%",
              delta=best_row["symbol"])
    k5.metric("Worst Downside",     f"{worst_row['delta_pct']:+.3f}%",
              delta=worst_row["symbol"])

    st.divider()

    # ── Forecast edge distribution ────────────────────────────────────────────
    st.markdown("### 📊 Forecast Edge Distribution")
    c1, c2 = st.columns(2)
    with c1:
        fig_dist = go.Figure(go.Histogram(
            x=df_snap["delta_pct"], nbinsx=50,
            marker=dict(
                color=df_snap["delta_pct"].apply(lambda x: BULL_COLOR if x >= 0 else BEAR_COLOR),
                line=dict(width=0),
            ),
            opacity=0.85,
            hovertemplate="Edge: %{x:+.3f}%<br>Count: %{y}<extra></extra>",
        ))
        fig_dist = dark_layout(fig_dist, "ML Forecast Edge Distribution (Predicted − Current %)", height=320)
        fig_dist.update_xaxes(title_text="Forecast Edge (%)")
        fig_dist.update_yaxes(title_text="# Symbols")
        fig_dist.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
        fig_dist.add_vline(x=avg_edge, line_dash="dash", line_color=ACCENT_COLOR,
                           annotation_text=f"μ={avg_edge:+.3f}%",
                           annotation_font=dict(size=9, color=ACCENT_COLOR))
        st.plotly_chart(fig_dist, use_container_width=True)

    with c2:
        # Avg ML edge by sector
        sec_ml = df_snap.groupby("sector")["delta_pct"].mean().reset_index().sort_values("delta_pct")
        colors = [BULL_COLOR if v >= 0 else BEAR_COLOR for v in sec_ml["delta_pct"]]
        fig_sec = go.Figure(go.Bar(
            x=sec_ml["delta_pct"], y=sec_ml["sector"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.3f}%" for v in sec_ml["delta_pct"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono", size=9),
            hovertemplate="<b>%{y}</b><br>Avg Edge: %{x:+.3f}%<extra></extra>",
        ))
        fig_sec = dark_layout(fig_sec, "Avg ML Edge by Sector", height=320)
        fig_sec.add_vline(x=0, line_width=1, line_color="rgba(255,255,255,0.2)")
        st.plotly_chart(fig_sec, use_container_width=True)

    # ── Scatter: actual return vs forecast edge ────────────────────────────────
    st.markdown("### 🎯 Actual Return vs ML Forecast Edge")
    fig_scatter = px.scatter(
        df_snap, x="ret_pct", y="delta_pct",
        color="sector", size=df_snap["volume_zscore"].abs().clip(0.5, 8) * 5,
        hover_name="symbol",
        hover_data={"name": True, "ret_pct": ":.3f", "delta_pct": ":.3f",
                    "sector": False},
        color_discrete_sequence=SECTOR_COLORS,
        opacity=0.7,
    )
    fig_scatter = dark_layout(fig_scatter, "Actual Return vs ML Forecast Edge  (bubble = |Vol Z-Score|)", height=420)
    fig_scatter.update_xaxes(title_text="Actual Return (%)", zeroline=True, zerolinecolor="rgba(255,255,255,0.15)")
    fig_scatter.update_yaxes(title_text="Forecast Edge (%)", zeroline=True, zerolinecolor="rgba(255,255,255,0.15)")
    # Quadrant labels
    fig_scatter.add_annotation(x=0.98, y=0.98, xref="paper", yref="paper",
        text="Outperform ↗", showarrow=False,
        font=dict(size=10, color=BULL_COLOR, family="IBM Plex Mono"),
        xanchor="right", yanchor="top")
    fig_scatter.add_annotation(x=0.02, y=0.02, xref="paper", yref="paper",
        text="Underperform ↙", showarrow=False,
        font=dict(size=10, color=BEAR_COLOR, family="IBM Plex Mono"),
        xanchor="left", yanchor="bottom")
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Top 15 upside + downside ───────────────────────────────────────────────
    st.markdown("### 🏆 Biggest ML Predicted Moves")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### 🟢 Top 15 Upside Forecasts")
        top_up = df_snap.nlargest(15, "delta_pct")[["symbol","name","sector","close","predicted_close","delta_pct","ret_pct"]].copy()
        top_up["close"]           = top_up["close"].map("${:.2f}".format)
        top_up["predicted_close"] = top_up["predicted_close"].map("${:.2f}".format)
        top_up["delta_pct"]       = top_up["delta_pct"].map("{:+.3f}%".format)
        top_up["ret_pct"]         = top_up["ret_pct"].map("{:+.3f}%".format)
        top_up.columns = ["Ticker","Company","Sector","Close","ML Target","ML Edge","Return"]
        st.dataframe(top_up, use_container_width=True, hide_index=True)

    with c4:
        st.markdown("#### 🔴 Top 15 Downside Forecasts")
        top_dn = df_snap.nsmallest(15, "delta_pct")[["symbol","name","sector","close","predicted_close","delta_pct","ret_pct"]].copy()
        top_dn["close"]           = top_dn["close"].map("${:.2f}".format)
        top_dn["predicted_close"] = top_dn["predicted_close"].map("${:.2f}".format)
        top_dn["delta_pct"]       = top_dn["delta_pct"].map("{:+.3f}%".format)
        top_dn["ret_pct"]         = top_dn["ret_pct"].map("{:+.3f}%".format)
        top_dn.columns = ["Ticker","Company","Sector","Close","ML Target","ML Edge","Return"]
        st.dataframe(top_dn, use_container_width=True, hide_index=True)

    # ── Forecast horizon breakdown ─────────────────────────────────────────────
    if "pred_horizon" in df_snap.columns:
        st.markdown("### ⏱ Forecast Horizon Breakdown")
        horizon_counts = df_snap["pred_horizon"].value_counts().reset_index()
        horizon_counts.columns = ["Horizon (min)", "Count"]
        fig_h = go.Figure(go.Bar(
            x=horizon_counts["Horizon (min)"].astype(str),
            y=horizon_counts["Count"],
            marker=dict(color=ACCENT_COLOR, line=dict(width=0)),
            hovertemplate="Horizon: %{x}m<br>Symbols: %{y}<extra></extra>",
        ))
        fig_h = dark_layout(fig_h, "Symbols per Prediction Horizon (minutes)", height=260)
        fig_h.update_xaxes(title_text="Horizon (minutes)")
        fig_h.update_yaxes(title_text="# Symbols")
        st.plotly_chart(fig_h, use_container_width=True)


# ── Page: Pipeline Health ─────────────────────────────────────────────────────

def page_pipeline_health():
    health  = load_health()
    df_snap = fetch_latest_per_symbol()

    # ── Health KPIs ───────────────────────────────────────────────────────────
    status = health.get("status", "unknown")
    color_map = {"healthy": BULL_COLOR, "degraded": "#f59e0b", "error": BEAR_COLOR}
    status_color = color_map.get(status, NEUTRAL_COLOR)

    st.markdown(
        f"<div style='display:inline-block; background:rgba(0,0,0,0.3); border:1px solid {status_color}; "
        f"border-radius:10px; padding:12px 28px; font-family:IBM Plex Mono,monospace; "
        f"font-size:1.1rem; color:{status_color}; letter-spacing:0.08em; margin-bottom:20px;'>"
        f"● PIPELINE STATUS: {status.upper()}</div>",
        unsafe_allow_html=True,
    )

    if health:
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Uptime (hrs)",       f"{health.get('uptime_hours', 0):.2f}")
        k2.metric("Batches Processed",  health.get("batches_processed", 0))
        k3.metric("Max Latency (ms)",   f"{health.get('max_latency_ms', 0):.0f}")
        k4.metric("Avg Latency (ms)",   f"{health.get('avg_latency_ms', 0):.1f}")
        k5.metric("Alerts Fired",       health.get("alerts_fired", 0))
        k6.metric("Symbols Tracked",    len(df_snap) if not df_snap.empty else 0)

        if health.get("last_alert"):
            la = health["last_alert"]
            st.warning(f"📢 Last Alert — [{la['level']}] {la['msg']}")
    else:
        st.info("No health data found. Make sure `logs/health.json` is being written by the pipeline.")

    st.divider()

    # ── DB stats ──────────────────────────────────────────────────────────────
    st.markdown("### 🗄️ Database Stats")
    if DB_PATH.exists():
        db_size_mb = DB_PATH.stat().st_size / 1024 / 1024
        try:
            with sqlite3.connect(str(DB_PATH)) as conn:
                total_rows = pd.read_sql_query("SELECT COUNT(*) AS n FROM gold_ml", conn).iloc[0]["n"]
                symbols_in_db = pd.read_sql_query("SELECT COUNT(DISTINCT symbol) AS n FROM gold_ml", conn).iloc[0]["n"]
                latest_ts = pd.read_sql_query("SELECT MAX(timestamp_utc) AS ts FROM gold_ml", conn).iloc[0]["ts"]
                oldest_ts = pd.read_sql_query("SELECT MIN(timestamp_utc) AS ts FROM gold_ml", conn).iloc[0]["ts"]
        except Exception:
            total_rows = symbols_in_db = latest_ts = oldest_ts = "N/A"

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("DB Size",         f"{db_size_mb:.2f} MB")
        d2.metric("Total Rows",      f"{total_rows:,}" if isinstance(total_rows, int) else total_rows)
        d3.metric("Symbols in DB",   symbols_in_db)
        d4.metric("Latest Record",   str(latest_ts)[:19] if latest_ts else "—")
        d5.metric("Oldest Record",   str(oldest_ts)[:19] if oldest_ts else "—")
    else:
        st.error(f"Database not found at `{DB_PATH}`")

    st.divider()

    # ── Per-symbol freshness table ─────────────────────────────────────────────
    st.markdown("### 🕐 Symbol Freshness")
    if not df_snap.empty:
        now = pd.Timestamp.utcnow().tz_localize(None)
        fresh = df_snap[["symbol","timestamp_utc","close","returns"]].copy()
        fresh["timestamp_naive"] = fresh["timestamp_utc"].dt.tz_localize(None)
        fresh["age_sec"] = (now - fresh["timestamp_naive"]).dt.total_seconds().round(0)
        fresh["status"]  = fresh["age_sec"].apply(
            lambda s: "🟢 Fresh" if s < 60 else ("🟡 Stale" if s < 300 else "🔴 Old")
        )
        fresh["close"]   = fresh["close"].map("${:.2f}".format)
        fresh["returns"] = (fresh["returns"] * 100).map("{:+.3f}%".format)
        fresh["timestamp_utc"] = fresh["timestamp_utc"].dt.strftime("%H:%M:%S")
        fresh = fresh[["symbol","timestamp_utc","age_sec","status","close","returns"]]
        fresh.columns = ["Ticker","Last Update","Age (sec)","Freshness","Close","Return"]

        c1, c2 = st.columns([3, 1])
        with c2:
            freshness_filter = st.selectbox("Filter freshness", ["All","🟢 Fresh","🟡 Stale","🔴 Old"])
        with c1:
            st.caption(f"{len(fresh)} symbols · filtered by: {freshness_filter}")

        if freshness_filter != "All":
            fresh = fresh[fresh["Freshness"] == freshness_filter]

        st.dataframe(fresh.sort_values("Age (sec)", ascending=True),
                     use_container_width=True, hide_index=True, height=480)

        # Freshness donut
        fresh_counts = df_snap.copy()
        fresh_counts["timestamp_naive"] = df_snap["timestamp_utc"].dt.tz_localize(None)
        fresh_counts["age_sec"] = (now - fresh_counts["timestamp_naive"]).dt.total_seconds()
        counts = {
            "🟢 Fresh (<1min)": int((fresh_counts["age_sec"] < 60).sum()),
            "🟡 Stale (1–5min)": int(((fresh_counts["age_sec"] >= 60) & (fresh_counts["age_sec"] < 300)).sum()),
            "🔴 Old (>5min)": int((fresh_counts["age_sec"] >= 300).sum()),
        }
        fig_donut = go.Figure(go.Pie(
            labels=list(counts.keys()),
            values=list(counts.values()),
            hole=0.6,
            marker=dict(colors=[BULL_COLOR, "#f59e0b", BEAR_COLOR],
                        line=dict(color="#0a0e17", width=3)),
            textfont=dict(family="IBM Plex Mono", size=11),
            hovertemplate="%{label}<br>%{value} symbols (%{percent})<extra></extra>",
        ))
        fig_donut = dark_layout(fig_donut, "Data Freshness", height=300)
        fig_donut.update_layout(
            annotations=[dict(text="Symbols", x=0.5, y=0.5, font=dict(size=12, family="IBM Plex Mono"), showarrow=False)],
            showlegend=True,
            legend=dict(orientation="h", y=-0.05),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # ── Raw health JSON viewer ─────────────────────────────────────────────────
    if health:
        with st.expander("🔍 Raw health.json"):
            st.json(health)


# ── App entry point ────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="S&P 500 Real-Time Analytics",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_css()

    with st.sidebar:
        st.markdown("""
        <div style='padding: 8px 0 16px 0;'>
            <div style='font-family: IBM Plex Mono, monospace; font-size: 1.1rem; font-weight: 600; color: #f8fafc; letter-spacing: -0.01em;'>
                📈 S&P 500 Pipeline
            </div>
            <div style='font-family: IBM Plex Mono, monospace; font-size: 0.7rem; color: #64748b; margin-top: 4px; letter-spacing: 0.06em;'>
                REAL-TIME ANALYTICS
            </div>
        </div>
        """, unsafe_allow_html=True)

        page = st.radio(
            "Navigate",
            [
                "🏠 Market Overview",
                "📋 All 500 Symbols",
                "🔎 Symbol Deep-Dive",
                "🚨 Anomaly Monitor",
                "🏭 Sector Deep-Dive",
                "🤖 ML Intelligence",
                "🔧 Pipeline Health",
            ],
        )
        st.divider()
        n_points = st.slider("Data points", 50, 500, 150, 50)
        auto_refresh = st.toggle("Auto-refresh (5s)", value=False)
        if st.button("🔄 Force Refresh"):
            st.cache_data.clear()
            time.sleep(0.5)
            st.rerun()
        st.divider()
        health = load_health()
        status = health.get("status", "booting")
        if status == "healthy":
            st.markdown('<span class="status-healthy">● HEALTHY</span>', unsafe_allow_html=True)
        else:
            st.markdown(f"🟡 **{status.upper()}**")
        if health:
            st.caption(
                f"Batches: {health.get('batches_processed', 0)} | "
                f"Uptime: {health.get('uptime_hours', 0):.1f}h"
            )

    if page == "🏠 Market Overview":
        st.title("🏠 Market Overview")
        page_overview(n_points)

    elif page == "📋 All 500 Symbols":
        st.title("📋 All S&P 500 Symbols")
        page_full_table()

    elif page == "🔎 Symbol Deep-Dive":
        st.title("🔎 Symbol Deep-Dive")
        page_symbol_drill()

    elif page == "🚨 Anomaly Monitor":
        st.title("🚨 Anomaly Monitor")
        page_anomaly_monitor()

    elif page == "🏭 Sector Deep-Dive":
        st.title("🏭 Sector Deep-Dive")
        page_sector_deepdive()

    elif page == "🤖 ML Intelligence":
        st.title("🤖 ML Intelligence")
        page_ml_intelligence()

    elif page == "🔧 Pipeline Health":
        st.title("🔧 Pipeline Health")
        page_pipeline_health()

    if auto_refresh:
        time.sleep(5)
        st.rerun()


if __name__ == "__main__":
    main()
