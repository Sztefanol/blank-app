import time
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Load Balancer Dashboard",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 4px;
    }
    .alert-critical {
        background-color: #450a0a;
        border-left: 4px solid #ef4444;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
        font-size: 0.875rem;
    }
    .alert-warning {
        background-color: #431407;
        border-left: 4px solid #f97316;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
        font-size: 0.875rem;
    }
    .alert-info {
        background-color: #0c1a2e;
        border-left: 4px solid #3b82f6;
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
        font-size: 0.875rem;
    }
    .status-healthy { color: #22c55e; font-weight: 600; }
    .status-degraded { color: #f97316; font-weight: 600; }
    .status-down { color: #ef4444; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Seed & constants ──────────────────────────────────────────────────────────
SERVERS = [f"srv-{i:02d}" for i in range(1, 9)]
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1"]
POOLS = ["web-pool", "api-pool", "grpc-pool"]
REFRESH_INTERVAL = 3  # seconds


# ── Mockup data generators ────────────────────────────────────────────────────
def _rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_time_series(minutes: int = 60, interval_s: int = 10) -> pd.DataFrame:
    """Generate a realistic traffic time-series for the last `minutes` minutes."""
    rng = _rng(int(time.time() // interval_s))
    n = minutes * 60 // interval_s
    ts = pd.date_range(end=datetime.now(), periods=n, freq=f"{interval_s}s")

    # Simulate a sinusoidal base load with random spikes
    base = 4000 + 1500 * np.sin(np.linspace(0, 4 * np.pi, n))
    noise = rng.normal(0, 200, n)
    spikes = np.zeros(n)
    spike_idx = rng.choice(n, size=6, replace=False)
    spikes[spike_idx] = rng.uniform(800, 2500, 6)

    rps = np.clip(base + noise + spikes, 100, 12000).astype(int)
    latency_p50 = np.clip(18 + rps / 800 + rng.normal(0, 2, n), 5, 200).round(1)
    latency_p99 = np.clip(latency_p50 * 3.5 + rng.normal(0, 10, n), 20, 800).round(1)
    error_rate = np.clip(0.3 + (rps > 7000) * 1.2 + rng.normal(0, 0.15, n), 0, 10).round(2)

    return pd.DataFrame(
        {"timestamp": ts, "rps": rps, "latency_p50": latency_p50,
         "latency_p99": latency_p99, "error_rate": error_rate}
    )


def generate_server_stats() -> pd.DataFrame:
    """Snapshot of per-server metrics."""
    rng = _rng()
    statuses = rng.choice(
        ["healthy", "healthy", "healthy", "healthy", "degraded", "down"],
        size=len(SERVERS), replace=True,
    )
    cpu = np.where(statuses == "down", 0, rng.uniform(20, 95, len(SERVERS))).round(1)
    conn = np.where(statuses == "down", 0, rng.integers(50, 3000, len(SERVERS)))
    latency = np.where(statuses == "down", 0, rng.uniform(5, 120, len(SERVERS))).round(1)
    error_pct = np.where(statuses == "down", 0, rng.uniform(0, 5, len(SERVERS))).round(2)
    pool = rng.choice(POOLS, size=len(SERVERS))
    region = rng.choice(REGIONS, size=len(SERVERS))

    return pd.DataFrame({
        "server": SERVERS,
        "region": region,
        "pool": pool,
        "status": statuses,
        "cpu_pct": cpu,
        "active_connections": conn,
        "latency_ms": latency,
        "error_pct": error_pct,
    })


def generate_heatmap_data() -> pd.DataFrame:
    """Hourly request-rate matrix (server × hour-of-day)."""
    rng = _rng(42)
    hours = list(range(24))
    data = []
    for srv in SERVERS:
        base = rng.uniform(500, 5000)
        for h in hours:
            # Business-hours bump
            factor = 1.8 if 8 <= h <= 18 else 0.6
            val = base * factor * rng.uniform(0.85, 1.15)
            data.append({"server": srv, "hour": h, "rps": int(val)})
    return pd.DataFrame(data)


def generate_active_alerts(server_df: pd.DataFrame) -> list[dict]:
    alerts = []
    rng = _rng()
    now = datetime.now()

    for _, row in server_df.iterrows():
        if row["status"] == "down":
            alerts.append({
                "level": "critical",
                "time": now - timedelta(minutes=int(rng.integers(1, 15))),
                "message": f"[{row['server']}] Server unreachable — health-check failed (pool: {row['pool']})",
            })
        elif row["cpu_pct"] > 85:
            alerts.append({
                "level": "warning",
                "time": now - timedelta(minutes=int(rng.integers(1, 30))),
                "message": f"[{row['server']}] CPU usage critical: {row['cpu_pct']}%",
            })
        elif row["error_pct"] > 3:
            alerts.append({
                "level": "warning",
                "time": now - timedelta(minutes=int(rng.integers(2, 45))),
                "message": f"[{row['server']}] Elevated error rate: {row['error_pct']}% (threshold 3%)",
            })

    # Always add at least one info alert
    alerts.append({
        "level": "info",
        "time": now - timedelta(minutes=2),
        "message": "SSL certificate renewal completed for *.example.com",
    })
    alerts.append({
        "level": "info",
        "time": now - timedelta(minutes=8),
        "message": "Auto-scaling triggered: +2 instances added to api-pool",
    })

    alerts.sort(key=lambda x: x["time"], reverse=True)
    return alerts


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚖️ Load Balancer")
    st.caption("Live Operations Dashboard")
    st.divider()

    auto_refresh = st.toggle("Auto-refresh", value=True)
    refresh_rate = st.slider("Refresh interval (s)", 2, 30, REFRESH_INTERVAL)
    st.divider()

    selected_pools = st.multiselect(
        "Filter by pool", POOLS, default=POOLS, key="pool_filter"
    )
    selected_regions = st.multiselect(
        "Filter by region", REGIONS, default=REGIONS, key="region_filter"
    )
    st.divider()

    time_window = st.selectbox(
        "Time window", ["Last 15 min", "Last 30 min", "Last 1 hour", "Last 3 hours"],
        index=2,
    )
    window_minutes = {"Last 15 min": 15, "Last 30 min": 30,
                      "Last 1 hour": 60, "Last 3 hours": 180}[time_window]

    st.divider()
    st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")
    if st.button("🔄 Refresh now", use_container_width=True):
        st.rerun()


# ── Load data ─────────────────────────────────────────────────────────────────
ts_df = generate_time_series(minutes=window_minutes)
srv_df = generate_server_stats()
hm_df = generate_heatmap_data()

# Apply sidebar filters
srv_df_filtered = srv_df[
    srv_df["pool"].isin(selected_pools) & srv_df["region"].isin(selected_regions)
]
alerts = generate_active_alerts(srv_df_filtered)


# ── Header ────────────────────────────────────────────────────────────────────
st.title("⚖️ Load Balancer Dashboard")
st.caption(f"Monitoring {len(srv_df_filtered)} servers across "
           f"{srv_df_filtered['region'].nunique()} regions | "
           f"Refreshes every {refresh_rate}s")

# ── KPI row ───────────────────────────────────────────────────────────────────
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

current_rps = int(ts_df["rps"].iloc[-1])
prev_rps = int(ts_df["rps"].iloc[-6])
avg_latency = float(ts_df["latency_p50"].iloc[-10:].mean())
p99_latency = float(ts_df["latency_p99"].iloc[-10:].mean())
current_error = float(ts_df["error_rate"].iloc[-1])
healthy_count = (srv_df_filtered["status"] == "healthy").sum()
total_count = len(srv_df_filtered)
down_count = (srv_df_filtered["status"] == "down").sum()
critical_alert_count = sum(1 for a in alerts if a["level"] == "critical")

kpi1.metric("Requests / sec", f"{current_rps:,}", delta=f"{current_rps - prev_rps:+,}")
kpi2.metric("Avg Latency (p50)", f"{avg_latency:.1f} ms",
            delta=f"{avg_latency - 20:.1f} ms", delta_color="inverse")
kpi3.metric("Latency p99", f"{p99_latency:.0f} ms",
            delta=f"{p99_latency - 70:.0f} ms", delta_color="inverse")
kpi4.metric("Error Rate", f"{current_error:.2f}%",
            delta=f"{current_error - 0.5:.2f}%", delta_color="inverse")
kpi5.metric("Healthy Servers",
            f"{healthy_count}/{total_count}",
            delta=f"-{down_count} down" if down_count else "All up",
            delta_color="inverse" if down_count else "normal")

st.divider()

# ── Row 1: Traffic + Error Rate ───────────────────────────────────────────────
col_traffic, col_error = st.columns([3, 2])

with col_traffic:
    st.subheader("📈 Live Traffic")
    fig_traffic = make_subplots(specs=[[{"secondary_y": True}]])

    fig_traffic.add_trace(
        go.Scatter(
            x=ts_df["timestamp"], y=ts_df["rps"],
            name="Requests/sec", fill="tozeroy",
            line=dict(color="#3b82f6", width=2),
            fillcolor="rgba(59,130,246,0.15)",
        ),
        secondary_y=False,
    )
    fig_traffic.add_trace(
        go.Scatter(
            x=ts_df["timestamp"], y=ts_df["latency_p50"],
            name="p50 latency (ms)", line=dict(color="#22c55e", width=1.5, dash="dot"),
        ),
        secondary_y=True,
    )
    fig_traffic.add_trace(
        go.Scatter(
            x=ts_df["timestamp"], y=ts_df["latency_p99"],
            name="p99 latency (ms)", line=dict(color="#f97316", width=1.5, dash="dot"),
        ),
        secondary_y=True,
    )
    fig_traffic.update_layout(
        height=300, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(gridcolor="#1e293b", showgrid=True),
        yaxis=dict(title="RPS", gridcolor="#1e293b"),
        yaxis2=dict(title="Latency (ms)"),
        font=dict(color="#cbd5e1"),
        hovermode="x unified",
    )
    st.plotly_chart(fig_traffic, use_container_width=True)

with col_error:
    st.subheader("🚨 Error Rate")
    fig_err = go.Figure()
    fig_err.add_trace(
        go.Scatter(
            x=ts_df["timestamp"], y=ts_df["error_rate"],
            name="Error %", fill="tozeroy",
            line=dict(color="#ef4444", width=2),
            fillcolor="rgba(239,68,68,0.2)",
        )
    )
    # Add threshold line at 2%
    fig_err.add_hline(
        y=2.0, line_dash="dash", line_color="#f97316",
        annotation_text="Warning 2%", annotation_position="top right",
    )
    fig_err.add_hline(
        y=5.0, line_dash="dash", line_color="#ef4444",
        annotation_text="Critical 5%", annotation_position="top right",
    )
    fig_err.update_layout(
        height=300, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)",
        yaxis=dict(title="Error %", gridcolor="#1e293b", range=[0, max(6, ts_df["error_rate"].max() + 1)]),
        xaxis=dict(gridcolor="#1e293b"),
        font=dict(color="#cbd5e1"),
        showlegend=False,
        hovermode="x unified",
    )
    st.plotly_chart(fig_err, use_container_width=True)

# ── Row 2: Server heatmap + Alerts ───────────────────────────────────────────
col_hm, col_alerts = st.columns([3, 2])

with col_hm:
    st.subheader("🌡️ Server Traffic Heatmap (RPS by hour of day)")
    pivot = hm_df.pivot(index="server", columns="hour", values="rps")
    fig_hm = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[f"{h:02d}:00" for h in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="Blues",
            colorbar=dict(title="RPS", tickfont=dict(color="#cbd5e1")),
            hovertemplate="Server: %{y}<br>Hour: %{x}<br>RPS: %{z:,}<extra></extra>",
        )
    )
    fig_hm.update_layout(
        height=320, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)",
        xaxis=dict(title="Hour of day", tickfont=dict(color="#94a3b8")),
        yaxis=dict(title="", tickfont=dict(color="#94a3b8")),
        font=dict(color="#cbd5e1"),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

with col_alerts:
    st.subheader(f"🔔 Active Alerts ({len(alerts)})")
    critical_count = sum(1 for a in alerts if a["level"] == "critical")
    warning_count = sum(1 for a in alerts if a["level"] == "warning")
    info_count = sum(1 for a in alerts if a["level"] == "info")

    ac1, ac2, ac3 = st.columns(3)
    ac1.metric("Critical", critical_count)
    ac2.metric("Warning", warning_count)
    ac3.metric("Info", info_count)

    alert_container = st.container(height=230)
    with alert_container:
        for alert in alerts:
            icon = {"critical": "🔴", "warning": "🟠", "info": "🔵"}[alert["level"]]
            css_class = f"alert-{alert['level']}"
            time_str = alert["time"].strftime("%H:%M:%S")
            st.markdown(
                f'<div class="{css_class}">'
                f'<strong>{icon} {alert["level"].upper()}</strong> '
                f'<span style="color:#64748b;font-size:0.8rem">· {time_str}</span><br>'
                f'{alert["message"]}'
                f'</div>',
                unsafe_allow_html=True,
            )

# ── Row 3: Connection distribution + CPU heatmap ─────────────────────────────
col_conn, col_cpu = st.columns(2)

with col_conn:
    st.subheader("🔗 Active Connections by Server")
    df_conn = srv_df_filtered.sort_values("active_connections", ascending=True)
    colors = df_conn["status"].map(
        {"healthy": "#22c55e", "degraded": "#f97316", "down": "#ef4444"}
    )
    fig_conn = go.Figure(
        go.Bar(
            x=df_conn["active_connections"],
            y=df_conn["server"],
            orientation="h",
            marker_color=colors,
            text=df_conn["active_connections"].apply(lambda v: f"{v:,}"),
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Connections: %{x:,}<br>"
                "<extra></extra>"
            ),
        )
    )
    fig_conn.update_layout(
        height=300, margin=dict(l=0, r=20, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)",
        xaxis=dict(title="Active Connections", gridcolor="#1e293b"),
        yaxis=dict(title=""),
        font=dict(color="#cbd5e1"),
    )
    st.plotly_chart(fig_conn, use_container_width=True)

with col_cpu:
    st.subheader("🖥️ CPU & Latency per Server")
    fig_cpu = go.Figure()
    fig_cpu.add_trace(
        go.Bar(
            name="CPU %",
            x=srv_df_filtered["server"],
            y=srv_df_filtered["cpu_pct"],
            marker_color=[
                "#ef4444" if v > 85 else "#f97316" if v > 70 else "#3b82f6"
                for v in srv_df_filtered["cpu_pct"]
            ],
            yaxis="y",
        )
    )
    fig_cpu.add_trace(
        go.Scatter(
            name="Latency (ms)",
            x=srv_df_filtered["server"],
            y=srv_df_filtered["latency_ms"],
            mode="markers+lines",
            marker=dict(size=8, color="#22c55e"),
            line=dict(color="#22c55e", dash="dot"),
            yaxis="y2",
        )
    )
    fig_cpu.update_layout(
        height=300, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)",
        yaxis=dict(title="CPU %", gridcolor="#1e293b", range=[0, 110]),
        yaxis2=dict(title="Latency (ms)", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(color="#cbd5e1"),
        barmode="group",
    )
    st.plotly_chart(fig_cpu, use_container_width=True)

# ── Row 4: Server status table ────────────────────────────────────────────────
st.subheader("📋 Server Status Table")

def _status_badge(s: str) -> str:
    colors = {"healthy": "#22c55e", "degraded": "#f97316", "down": "#ef4444"}
    icons = {"healthy": "✅", "degraded": "⚠️", "down": "❌"}
    return f"{icons.get(s, '')} {s.capitalize()}"

display_df = srv_df_filtered.copy()
display_df["Status"] = display_df["status"].apply(_status_badge)
display_df = display_df.rename(columns={
    "server": "Server", "region": "Region", "pool": "Pool",
    "cpu_pct": "CPU %", "active_connections": "Active Conns",
    "latency_ms": "Latency (ms)", "error_pct": "Error %",
})
display_df = display_df[["Server", "Region", "Pool", "Status",
                          "CPU %", "Active Conns", "Latency (ms)", "Error %"]]

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "CPU %": st.column_config.ProgressColumn(
            "CPU %", min_value=0, max_value=100, format="%.1f%%"
        ),
        "Error %": st.column_config.NumberColumn("Error %", format="%.2f%%"),
        "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%.1f ms"),
        "Active Conns": st.column_config.NumberColumn("Active Conns", format="%d"),
    },
)

# ── Row 5: Pool distribution donut + Region traffic ───────────────────────────
col_donut, col_region = st.columns(2)

with col_donut:
    st.subheader("🍩 Traffic by Pool")
    pool_rps = (
        srv_df_filtered.groupby("pool")["active_connections"]
        .sum()
        .reset_index()
        .rename(columns={"active_connections": "connections"})
    )
    fig_donut = px.pie(
        pool_rps, names="pool", values="connections",
        hole=0.55,
        color_discrete_sequence=["#3b82f6", "#22c55e", "#a855f7"],
    )
    fig_donut.update_traces(textposition="outside", textinfo="label+percent")
    fig_donut.update_layout(
        height=280, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5e1"),
        showlegend=False,
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with col_region:
    st.subheader("🌍 Traffic by Region")
    region_stats = (
        srv_df_filtered.groupby("region")
        .agg(servers=("server", "count"),
             avg_cpu=("cpu_pct", "mean"),
             total_conns=("active_connections", "sum"))
        .reset_index()
    )
    fig_region = go.Figure()
    fig_region.add_trace(
        go.Bar(
            name="Active Connections",
            x=region_stats["region"],
            y=region_stats["total_conns"],
            marker_color="#3b82f6",
            text=region_stats["total_conns"].apply(lambda v: f"{v:,}"),
            textposition="outside",
        )
    )
    fig_region.add_trace(
        go.Scatter(
            name="Avg CPU %",
            x=region_stats["region"],
            y=region_stats["avg_cpu"],
            mode="markers+lines",
            marker=dict(size=10, color="#f97316"),
            line=dict(color="#f97316", dash="dot"),
            yaxis="y2",
        )
    )
    fig_region.update_layout(
        height=280, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)",
        yaxis=dict(title="Total Connections", gridcolor="#1e293b"),
        yaxis2=dict(title="Avg CPU %", overlaying="y", side="right", range=[0, 110]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(color="#cbd5e1"),
    )
    st.plotly_chart(fig_region, use_container_width=True)

# ── Footer / auto-refresh ─────────────────────────────────────────────────────
st.divider()
st.caption(
    "Data is simulated for demonstration purposes. "
    f"Dashboard last rendered at {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}."
)

if auto_refresh:
    time.sleep(refresh_rate)
    st.rerun()
