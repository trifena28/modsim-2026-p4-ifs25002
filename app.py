# ============================================================
# SIMULASI SISTEM PAM AIR (WATER TANK)
# Modul Praktikum 4 — Continuous Simulation
# Pemodelan dan Simulasi (MODSIM) 2026
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Optional
import math

# ============================================================
# 1. KONFIGURASI & SETUP
# ============================================================

st.set_page_config(
    page_title="Simulasi Pam Air — MODSIM 2026",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── SOFT BLUE MAIN BACKGROUND ── */
    .stApp {
        background: linear-gradient(135deg, #f0f4ff 0%, #e3f2fd 40%, #d6e8ff 70%, #e4f0ff 100%);
        background-attachment: fixed;
    }

    /* Main content area */
    .main .block-container {
        background: transparent;
    }

    /* Streamlit default white areas override */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f0f4ff 0%, #e3f2fd 40%, #d6e8ff 70%, #e4f0ff 100%);
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: rgba(240, 248, 255, 0.9) !important;
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(144, 202, 249, 0.4);
    }

    /* ── SOFT BLUE SIDEBAR ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d2b6b 0%, #1565c0 40%, #1976d2 70%, #1e88e5 100%);
        color: white;
    }
    section[data-testid="stSidebar"] * { color: white !important; }
    section[data-testid="stSidebar"] .stSlider > div > div { background: #90caf9; }
    section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.25); }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
        color: #e3f2fd !important;
        font-weight: 700;
    }

    /* ── HERO HEADER — blue gradient ── */
    .hero-box {
        background: linear-gradient(135deg, #42a5f5 0%, #1e88e5 40%, #1565c0 80%, #1976d2 100%);
        padding: 2rem 2.5rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 40px rgba(21, 101, 192, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .hero-box h1 { color: white; font-size: 2rem; margin: 0 0 .4rem; }
    .hero-box p  { color: rgba(255,255,255,0.88); margin: 0; font-size: 1rem; }

    /* ── KPI METRIC CARDS — soft blue glass ── */
    .metric-card {
        background: rgba(255, 255, 255, 0.75);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 4px 24px rgba(21, 101, 192, 0.12);
        border-left: 4px solid #1e88e5;
        margin-bottom: .6rem;
        backdrop-filter: blur(8px);
        border-top: 1px solid rgba(255, 255, 255, 0.6);
    }
    .metric-card .label { font-size: .78rem; color: #0d47a1; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #0a1929; line-height: 1.2; }
    .metric-card .unit  { font-size: .9rem; color: #1565c0; font-weight: 400; }
    .metric-card.green  { border-left-color: #1e88e5; }
    .metric-card.orange { border-left-color: #90caf9; }
    .metric-card.red    { border-left-color: #1565c0; }

    /* ── SECTION HEADERS ── */
    .section-header {
        display: flex; align-items: center; gap: .6rem;
        font-size: 1.15rem; font-weight: 600; color: #0d47a1;
        margin: 1.5rem 0 .8rem;
        padding-bottom: .5rem;
        border-bottom: 2px solid rgba(21, 101, 192, 0.25);
    }

    /* ── INFO / WARNING BOXES ── */
    .info-box {
        background: rgba(227, 242, 253, 0.7);
        border: 1px solid rgba(66, 165, 245, 0.4);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #0d47a1;
        font-size: .9rem;
        margin: .6rem 0;
        backdrop-filter: blur(4px);
    }
    .warn-box {
        background: rgba(255, 248, 225, 0.8);
        border: 1px solid #bbdefb;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #1a237e;
        font-size: .9rem;
        margin: .6rem 0;
    }
    .formula-box {
        background: rgba(255, 255, 255, 0.65);
        border: 1px solid rgba(66, 165, 245, 0.3);
        border-radius: 12px;
        padding: 1rem 1.4rem;
        font-family: 'Courier New', monospace;
        color: #0a1929;
        font-size: .92rem;
        margin: .8rem 0;
        backdrop-filter: blur(6px);
        box-shadow: 0 2px 12px rgba(21, 101, 192, 0.08);
    }

    /* ── TABS ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.5);
        border-radius: 12px;
        padding: 4px;
        backdrop-filter: blur(8px);
    }
    .stTabs [data-baseweb="tab"] {
        background: rgba(227, 242, 253, 0.7);
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        font-weight: 500;
        color: #0d47a1 !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1e88e5, #1565c0) !important;
        color: white !important;
        box-shadow: 0 4px 12px rgba(21, 101, 192, 0.3);
    }

    /* ── STREAMLIT METRICS ── */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.7);
        border-radius: 14px;
        padding: .8rem 1rem;
        box-shadow: 0 2px 12px rgba(21, 101, 192, 0.1);
        border: 1px solid rgba(66, 165, 245, 0.2);
        backdrop-filter: blur(8px);
    }
    div[data-testid="stMetric"] label {
        color: #1565c0 !important;
        font-weight: 600 !important;
    }

    /* ── DATAFRAME ── */
    .stDataFrame {
        background: rgba(255, 255, 255, 0.7);
        border-radius: 12px;
        border: 1px solid rgba(66, 165, 245, 0.2);
    }

    /* ── EXPANDER ── */
    .streamlit-expanderHeader {
        background: rgba(227, 242, 253, 0.6) !important;
        border-radius: 10px !important;
        color: #0d47a1 !important;
        font-weight: 600 !important;
        border: 1px solid rgba(66, 165, 245, 0.3) !important;
    }
    .streamlit-expanderContent {
        background: rgba(255, 255, 255, 0.6) !important;
        border: 1px solid rgba(66, 165, 245, 0.2) !important;
        border-top: none !important;
        border-radius: 0 0 10px 10px !important;
        backdrop-filter: blur(6px);
    }

    /* ── BUTTONS ── */
    .stButton button, .stDownloadButton button {
        background: linear-gradient(135deg, #1e88e5, #1565c0) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(21, 101, 192, 0.3) !important;
        transition: all 0.2s ease !important;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(21, 101, 192, 0.4) !important;
    }

    /* ── SLIDERS & TOGGLES ── */
    .stSlider [data-baseweb="slider"] [role="slider"] {
        background: #1e88e5 !important;
        border-color: #1565c0 !important;
    }
    .stSlider [data-baseweb="slider"] [data-testid="stThumbValue"] {
        color: #0d47a1 !important;
    }

    /* ── MULTISELECT ── */
    .stMultiSelect [data-baseweb="select"] {
        background: rgba(255, 255, 255, 0.7) !important;
        border-color: rgba(66, 165, 245, 0.4) !important;
        border-radius: 10px !important;
    }

    /* ── FOOTER ── */
    .footer-box {
        text-align: center;
        color: #1565c0;
        font-size: .85rem;
        padding: 1.2rem;
        background: rgba(255, 255, 255, 0.5);
        border-radius: 14px;
        border: 1px solid rgba(66, 165, 245, 0.25);
        backdrop-filter: blur(8px);
        margin-top: 1rem;
    }

    /* Scrollbar styling */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #e3f2fd; border-radius: 3px; }
    ::-webkit-scrollbar-thumb { background: #90caf9; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #1e88e5; }

    /* ── HORIZONTAL RULE ── */
    hr { border-color: rgba(66, 165, 245, 0.25) !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. DATA CLASSES
# ============================================================

@dataclass
class TankConfig:
    """Konfigurasi parameter pam air silinder"""
    # Dimensi tangki
    radius: float = 1.0
    height: float = 3.0
    initial_level: float = 0.0

    # Pipa inlet
    inlet_diameter: float = 0.05
    inlet_flow_rate: float = 0.002
    inlet_active: bool = True

    # Pipa outlet (hukum Torricelli)
    outlet_diameter: float = 0.03
    outlet_cd: float = 0.62
    outlet_active: bool = True

    # Kebutuhan air
    daily_demand_m3: float = 50.0
    residents: int = 200

    # Simulasi
    simulation_time: float = 120.0
    dt: float = 0.5

    # Fisika
    g: float = 9.81

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2

    @property
    def max_volume(self) -> float:
        return self.area * self.height

    @property
    def inlet_area(self) -> float:
        return math.pi * (self.inlet_diameter / 2) ** 2

    @property
    def outlet_area(self) -> float:
        return math.pi * (self.outlet_diameter / 2) ** 2


# ============================================================
# 3. MODEL MATEMATIKA & SIMULASI
# ============================================================

class WaterTankSimulator:
    """
    Model ODE kontinyu untuk tangki air silinder.

    Persamaan diferensial utama:
        dh/dt = (Q_in - Q_out) / A_tank

    di mana:
        Q_in  = laju aliran masuk (m³/s)
        Q_out = Cd * A_out * sqrt(2 * g * h)   [Hukum Torricelli]
        A_tank = π * r²
    """

    def __init__(self, config: TankConfig):
        self.cfg = config

    def _ode(self, t: float, y: list,
             inlet_on: bool, outlet_on: bool,
             q_in_override: Optional[float] = None) -> list:
        h = float(y[0])
        cfg = self.cfg
        h = max(0.0, min(h, cfg.height))

        if inlet_on:
            q_in = q_in_override if q_in_override else cfg.inlet_flow_rate
        else:
            q_in = 0.0

        if outlet_on and h > 1e-6:
            q_out = cfg.outlet_cd * cfg.outlet_area * math.sqrt(2 * cfg.g * h)
        else:
            q_out = 0.0

        if h <= 0.0 and q_out > q_in:
            q_out = 0.0
        if h >= cfg.height and q_in > q_out:
            q_in = 0.0

        dh_dt = (q_in - q_out) / cfg.area
        return [dh_dt]

    def run(self, inlet_on: bool = True, outlet_on: bool = True,
            q_in_override: Optional[float] = None) -> pd.DataFrame:
        cfg = self.cfg
        t_span = (0, cfg.simulation_time * 60)
        t_eval = np.linspace(0, t_span[1], int(cfg.simulation_time / cfg.dt) + 1)

        sol = solve_ivp(
            fun=lambda t, y: self._ode(t, y, inlet_on, outlet_on, q_in_override),
            t_span=t_span,
            y0=[cfg.initial_level],
            t_eval=t_eval,
            method='RK45',
            max_step=30,
            rtol=1e-6, atol=1e-8
        )

        t = sol.t / 60
        h = np.clip(sol.y[0], 0, cfg.height)
        V = h * cfg.area

        q_ins, q_outs = [], []
        for hi in h:
            qi = (q_in_override or cfg.inlet_flow_rate) if inlet_on else 0.0
            qo = cfg.outlet_cd * cfg.outlet_area * math.sqrt(2 * cfg.g * max(hi, 0)) if (outlet_on and hi > 1e-6) else 0.0
            q_ins.append(qi * 1000)
            q_outs.append(qo * 1000)

        df = pd.DataFrame({
            "Waktu (menit)": t,
            "Ketinggian Air (m)": h,
            "Volume Air (m³)": V,
            "Volume Air (L)": V * 1000,
            "Tingkat Pengisian (%)": h / cfg.height * 100,
            "Q_in (L/s)": q_ins,
            "Q_out (L/s)": q_outs,
        })
        return df

    def time_to_full(self) -> Optional[float]:
        df = self.run(inlet_on=True, outlet_on=False)
        full = df[df["Ketinggian Air (m)"] >= self.cfg.height * 0.999]
        if not full.empty:
            return float(full["Waktu (menit)"].iloc[0])
        return None

    def time_to_empty(self) -> Optional[float]:
        cfg = self.cfg
        cfg_copy = TankConfig(
            radius=cfg.radius, height=cfg.height, initial_level=cfg.height,
            outlet_diameter=cfg.outlet_diameter, outlet_cd=cfg.outlet_cd,
            inlet_flow_rate=cfg.inlet_flow_rate, simulation_time=cfg.simulation_time,
        )
        sim = WaterTankSimulator(cfg_copy)
        df = sim.run(inlet_on=False, outlet_on=True)
        empty = df[df["Ketinggian Air (m)"] <= cfg.height * 0.001]
        if not empty.empty:
            return float(empty["Waktu (menit)"].iloc[0])
        return None


# ============================================================
# 4. VISUALISASI — SOFT PINK THEME
# ============================================================

# Pink-themed color palette
COLORS = {
    "blue":   "#1e88e5",
    "cyan":   "#42a5f5",
    "green":  "#1e88e5",
    "red":    "#1565c0",
    "orange": "#90caf9",
    "purple": "#1976d2",
    "gray":   "#f8bbd0",
}

# Chart background colors (blue-tinted)
PLOT_BG  = "rgba(240, 248, 255, 0.85)"
PAPER_BG = "rgba(255, 255, 255, 0.0)"
GRID_COLOR = "rgba(66, 165, 245, 0.15)"


def plot_height_profile(df: pd.DataFrame, title: str, h_max: float,
                        show_qio: bool = True) -> go.Figure:
    if show_qio:
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            subplot_titles=["Ketinggian Air vs Waktu", "Laju Aliran Q_in & Q_out"],
            vertical_spacing=0.12,
            row_heights=[0.65, 0.35],
        )
    else:
        fig = make_subplots(rows=1, cols=1)

    fig.add_trace(go.Scatter(
        x=df["Waktu (menit)"],
        y=df["Ketinggian Air (m)"],
        fill='tozeroy',
        fillcolor='rgba(30, 136, 229, 0.15)',
        line=dict(color="#1e88e5", width=2.5),
        name="Ketinggian Air",
        hovertemplate="<b>t = %{x:.1f} menit</b><br>h = %{y:.3f} m<extra></extra>",
    ), row=1, col=1)

    fig.add_hline(
        y=h_max, line_dash="dot",
        line_color="#1565c0", line_width=1.5,
        annotation_text=f"H_max = {h_max:.1f} m",
        annotation_font_color="#1565c0",
        row=1, col=1
    )

    if show_qio:
        fig.add_trace(go.Scatter(
            x=df["Waktu (menit)"],
            y=df["Q_in (L/s)"],
            line=dict(color="#4caf50", width=2),
            name="Q_in",
            hovertemplate="Q_in = %{y:.4f} L/s<extra></extra>",
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df["Waktu (menit)"],
            y=df["Q_out (L/s)"],
            line=dict(color="#1565c0", width=2, dash="dash"),
            name="Q_out",
            hovertemplate="Q_out = %{y:.4f} L/s<extra></extra>",
        ), row=2, col=1)

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0d47a1"), x=0.01),
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
        legend=dict(orientation="h", y=1.04, x=0.5, xanchor="center",
                    bgcolor="rgba(255,255,255,0.6)", bordercolor="rgba(66,165,245,0.3)"),
        hovermode="x unified",
        height=480 if show_qio else 360,
        margin=dict(l=50, r=20, t=60, b=40),
        font=dict(color="#0d47a1"),
    )
    fig.update_xaxes(title_text="Waktu (menit)", gridcolor=GRID_COLOR,
                     row=2 if show_qio else 1, col=1,
                     linecolor="rgba(66,165,245,0.3)")
    fig.update_yaxes(title_text="Ketinggian (m)", gridcolor=GRID_COLOR,
                     row=1, col=1, linecolor="rgba(66,165,245,0.3)")
    if show_qio:
        fig.update_yaxes(title_text="Laju (L/s)", gridcolor=GRID_COLOR,
                         row=2, col=1, linecolor="rgba(66,165,245,0.3)")
    return fig


def plot_fill_percentage(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    pct = df["Tingkat Pengisian (%)"]
    colors = ["#1565c0" if p < 20 else "#90caf9" if p < 60 else "#1e88e5" for p in pct]
    fig.add_trace(go.Bar(
        x=df["Waktu (menit)"][::max(1, len(df)//60)],
        y=pct[::max(1, len(df)//60)],
        marker_color=colors[::max(1, len(df)//60)],
        marker_line=dict(color="rgba(255,255,255,0.3)", width=0.3),
        name="Tingkat Pengisian",
        hovertemplate="t=%{x:.1f} menit<br>%{y:.1f}% penuh<extra></extra>",
    ))
    fig.add_hline(y=20, line_dash="dot", line_color="#1565c0",
                  annotation_text="⚠️ Batas Kritis (20%)",
                  annotation_font_color="#1565c0")
    fig.add_hline(y=80, line_dash="dot", line_color="#4caf50",
                  annotation_text="✅ Target (80%)",
                  annotation_font_color="#4caf50")
    fig.update_layout(
        title=dict(text="Tingkat Pengisian Tangki (%)", font=dict(color="#0d47a1")),
        xaxis_title="Waktu (menit)", yaxis_title="Pengisian (%)",
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        height=320, margin=dict(l=50, r=20, t=50, b=40),
        yaxis_range=[0, 105],
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
        font=dict(color="#0d47a1"),
    )
    return fig


def plot_comparison(results: dict, h_max: float) -> go.Figure:
    fig = go.Figure()
    palette = ["#1e88e5", "#42a5f5", "#1565c0", "#1976d2", "#90caf9"]
    for i, (label, df) in enumerate(results.items()):
        fig.add_trace(go.Scatter(
            x=df["Waktu (menit)"],
            y=df["Ketinggian Air (m)"],
            line=dict(color=palette[i % len(palette)], width=2.2),
            name=label,
            hovertemplate=f"<b>{label}</b><br>t=%{{x:.1f}} mnt<br>h=%{{y:.3f}} m<extra></extra>",
        ))
    fig.add_hline(y=h_max, line_dash="dot", line_color="rgba(194,24,91,0.4)",
                  annotation_text=f"H_max={h_max:.1f} m",
                  annotation_font_color="#0d47a1")
    fig.update_layout(
        title=dict(text="Perbandingan Skenario Simulasi", font=dict(color="#0d47a1")),
        xaxis_title="Waktu (menit)", yaxis_title="Ketinggian (m)",
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        hovermode="x unified", height=400,
        legend=dict(orientation="h", y=1.06, x=0.5, xanchor="center",
                    bgcolor="rgba(255,255,255,0.6)", bordercolor="rgba(66,165,245,0.3)"),
        margin=dict(l=50, r=20, t=70, b=40),
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
        font=dict(color="#0d47a1"),
    )
    return fig


def plot_tank_3d(h_current: float, h_max: float, radius: float) -> go.Figure:
    """Visualisasi cross-section tangki"""
    pct = h_current / h_max * 100
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=["Tangki"], y=[h_max],
        marker_color="rgba(227, 242, 253, 0.6)",
        marker_line=dict(color="rgba(66, 165, 245, 0.5)", width=2),
        name="Kapasitas",
        width=0.5, showlegend=True,
        hovertemplate=f"Kapasitas: {h_max:.1f} m<extra></extra>",
    ))
    water_color = "#1565c0" if pct < 20 else "#90caf9" if pct < 60 else "#1e88e5"
    fig.add_trace(go.Bar(
        x=["Tangki"], y=[h_current],
        marker_color=water_color,
        marker_line=dict(color="rgba(0,0,0,0)", width=0),
        name=f"Air Saat Ini ({pct:.1f}%)",
        width=0.5,
        hovertemplate=f"Ketinggian: {h_current:.2f} m ({pct:.1f}%)<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"Status Tangki — {pct:.1f}% Penuh", font=dict(color="#0d47a1")),
        barmode="overlay",
        xaxis=dict(visible=False),
        yaxis=dict(title="Ketinggian (m)", range=[0, h_max * 1.1],
                   gridcolor=GRID_COLOR, color="#0d47a1"),
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        showlegend=True, height=320,
        margin=dict(l=50, r=20, t=50, b=30),
        font=dict(color="#0d47a1"),
        legend=dict(bgcolor="rgba(255,255,255,0.6)", bordercolor="rgba(66,165,245,0.3)"),
    )
    return fig


def plot_optimal_sizing(demand_m3: float, residents: int) -> go.Figure:
    radii = np.arange(0.5, 3.1, 0.25)
    heights = np.arange(1.0, 6.1, 0.5)
    R, H = np.meshgrid(radii, heights)
    V = np.pi * R**2 * H
    days_supply = V / demand_m3 * 24

    fig = go.Figure(data=go.Heatmap(
        x=radii,
        y=heights,
        z=days_supply,
        colorscale=[
            [0.0,  "#0d47a1"],
            [0.25, "#1565c0"],
            [0.5,  "#42a5f5"],
            [0.75, "#90caf9"],
            [1.0,  "#e3f2fd"],
        ],
        colorbar=dict(
            title="Jam Pasokan",
            title_font=dict(color="#0d47a1"),   # ✅ DIPERBAIKI: titlefont → title_font
            tickfont=dict(color="#0d47a1"),
        ),
        hovertemplate="Radius: %{x:.2f} m<br>Tinggi: %{y:.2f} m<br>Pasokan: %{z:.1f} jam<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text=f"Peta Volume Tangki vs Pasokan Air<br><sub>Kebutuhan: {demand_m3:.0f} m³/hari | {residents} penghuni</sub>",
            font=dict(color="#0d47a1")
        ),
        xaxis_title="Radius Tangki (m)",
        yaxis_title="Tinggi Tangki (m)",
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
        height=420, margin=dict(l=50, r=50, t=80, b=50),
        font=dict(color="#0d47a1"),
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR),
    )
    return fig


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def metric_card(label: str, value: str, unit: str = "",
                color: str = "blue") -> str:
    return f"""
    <div class="metric-card {color}">
        <div class="label">{label}</div>
        <div class="value">{value} <span class="unit">{unit}</span></div>
    </div>"""


def build_config_from_sidebar() -> TankConfig:
    st.sidebar.markdown("## ⚙️ Parameter Tangki")

    st.sidebar.markdown("**📐 Dimensi Tangki**")
    radius = st.sidebar.slider("Radius (m)", 0.3, 3.0, 1.0, 0.1)
    height = st.sidebar.slider("Tinggi Maksimum (m)", 1.0, 6.0, 3.0, 0.1)
    initial_level = st.sidebar.slider("Ketinggian Awal (m)", 0.0, height, 0.0, 0.1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🔵 Pipa Inlet**")
    inlet_active = st.sidebar.toggle("Aktifkan Inlet", True)
    inlet_diam = st.sidebar.slider("Diameter Pipa Inlet (cm)", 1.0, 15.0, 5.0, 0.5) / 100
    q_in_lps = st.sidebar.slider("Laju Aliran Masuk (L/s)", 0.1, 10.0, 2.0, 0.1)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🔴 Pipa Outlet**")
    outlet_active = st.sidebar.toggle("Aktifkan Outlet", True)
    outlet_diam = st.sidebar.slider("Diameter Pipa Outlet (cm)", 0.5, 10.0, 3.0, 0.5) / 100
    outlet_cd = st.sidebar.slider("Koefisien Debit (Cd)", 0.4, 0.9, 0.62, 0.01)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**🏠 Kebutuhan Air**")
    residents = st.sidebar.number_input("Jumlah Penghuni", 50, 1000, 200, 50)
    daily_demand = st.sidebar.number_input("Kebutuhan Air/Hari (m³)", 5.0, 500.0, 50.0, 5.0)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**⏱️ Parameter Simulasi**")
    sim_time = st.sidebar.slider("Durasi Simulasi (menit)", 10, 300, 120, 10)

    return TankConfig(
        radius=radius,
        height=height,
        initial_level=initial_level,
        inlet_diameter=inlet_diam,
        inlet_flow_rate=q_in_lps / 1000,
        inlet_active=inlet_active,
        outlet_diameter=outlet_diam,
        outlet_cd=outlet_cd,
        outlet_active=outlet_active,
        daily_demand_m3=float(daily_demand),
        residents=int(residents),
        simulation_time=float(sim_time),
    )


# ============================================================
# 6. MAIN APP
# ============================================================

def main():
    # ── Header ──────────────────────────────────────────────
    st.markdown("""
    <div class="hero-box">
        <h1>💧 Simulasi Sistem Pam Air (Water Tank)</h1>
        <p>Pemodelan Kontinyu — Distribusi Air Asrama &nbsp;|&nbsp;
           Modul Praktikum 4 &nbsp;|&nbsp; MODSIM 2026</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar config ───────────────────────────────────────
    config = build_config_from_sidebar()
    sim = WaterTankSimulator(config)

    # ── Tabs utama ───────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🏠 Ringkasan",
        "⬆️ Pengisian",
        "⬇️ Pengosongan",
        "↕️ Simultan",
        "📊 Perbandingan",
        "📐 Ukuran Optimal",
    ])

    # ════════════════════════════════════════════════════════
    # TAB 1 — RINGKASAN
    # ════════════════════════════════════════════════════════
    with tab1:
        st.markdown('<div class="section-header">📋 Spesifikasi Sistem</div>',
                    unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            volume = config.max_volume
            st.markdown(metric_card("Volume Maksimum", f"{volume:.2f}", "m³"), unsafe_allow_html=True)
        with c2:
            st.markdown(metric_card("Luas Penampang", f"{config.area:.3f}", "m²", "green"), unsafe_allow_html=True)
        with c3:
            q_out_full = config.outlet_cd * config.outlet_area * math.sqrt(2 * config.g * config.height) * 1000
            st.markdown(metric_card("Q_out Maks (h penuh)", f"{q_out_full:.3f}", "L/s", "orange"), unsafe_allow_html=True)
        with c4:
            q_in_lps = config.inlet_flow_rate * 1000
            st.markdown(metric_card("Q_in (konstan)", f"{q_in_lps:.3f}", "L/s"), unsafe_allow_html=True)

        st.markdown("---")
        col_l, col_r = st.columns([1, 1.4])

        with col_l:
            st.markdown('<div class="section-header">📐 Model Matematika</div>',
                        unsafe_allow_html=True)
            st.markdown("""
            <div class="formula-box">
            <b>Persamaan Diferensial Utama:</b><br><br>
            &nbsp;&nbsp;dh/dt = (Q_in − Q_out) / A_tank<br><br>
            <b>Hukum Torricelli (Outlet):</b><br><br>
            &nbsp;&nbsp;Q_out = Cd · A_out · √(2·g·h)<br><br>
            <b>Konstrain:</b><br><br>
            &nbsp;&nbsp;0 ≤ h(t) ≤ H_max<br>
            &nbsp;&nbsp;h(0) = h_awal
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="section-header">🔢 Parameter Aktif</div>',
                        unsafe_allow_html=True)
            params = {
                "Radius (r)": f"{config.radius} m",
                "Tinggi Maks (H)": f"{config.height} m",
                "Ketinggian Awal (h₀)": f"{config.initial_level} m",
                "Diameter Inlet": f"{config.inlet_diameter*100:.1f} cm",
                "Diameter Outlet": f"{config.outlet_diameter*100:.1f} cm",
                "Koefisien Cd": f"{config.outlet_cd}",
                "Q_in": f"{config.inlet_flow_rate*1000:.3f} L/s",
                "Akselerasi Gravitasi": "9.81 m/s²",
            }
            for k, v in params.items():
                st.markdown(f"- **{k}:** `{v}`")

        with col_r:
            st.markdown('<div class="section-header">🪣 Status Tangki Saat Ini</div>',
                        unsafe_allow_html=True)
            h_init = config.initial_level
            fig_tank = plot_tank_3d(h_init, config.height, config.radius)
            st.plotly_chart(fig_tank, use_container_width=True)

            pct_init = h_init / config.height * 100
            if pct_init < 20:
                st.markdown('<div class="warn-box">⚠️ <b>Peringatan:</b> Level air di bawah 20% — segera aktifkan inlet!</div>', unsafe_allow_html=True)
            elif pct_init > 90:
                st.markdown('<div class="info-box">💡 <b>Info:</b> Tangki hampir penuh (>90%). Pertimbangkan membatasi inlet.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="info-box">✅ <b>Status Normal:</b> Level air {pct_init:.1f}% dari kapasitas.</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-header">🏠 Analisis Kebutuhan</div>',
                        unsafe_allow_html=True)
            liters_per_person = config.daily_demand_m3 * 1000 / max(config.residents, 1)
            coverage_hours = config.max_volume / max(config.daily_demand_m3, 0.001) * 24
            co1, co2 = st.columns(2)
            with co1:
                st.metric("Kebutuhan/Orang", f"{liters_per_person:.0f} L/hari")
                st.metric("Kapasitas Total", f"{config.max_volume*1000:.0f} L")
            with co2:
                st.metric("Durasi Pasokan", f"{coverage_hours:.1f} jam")
                st.metric("Penghuni", f"{config.residents} orang")


    # ════════════════════════════════════════════════════════
    # TAB 2 — PENGISIAN
    # ════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="section-header">⬆️ Simulasi Pengisian Tangki (Inlet Only)</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        📌 Pada skenario ini, <b>hanya inlet yang aktif</b> (outlet ditutup).
        Air masuk dengan laju konstan Q_in. Tangki terisi dari h₀ hingga H_max.
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Menjalankan simulasi pengisian..."):
            df_fill = sim.run(inlet_on=True, outlet_on=False)

        full_rows = df_fill[df_fill["Ketinggian Air (m)"] >= config.height * 0.999]
        t_full = float(full_rows["Waktu (menit)"].iloc[0]) if not full_rows.empty else None

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            val = f"{t_full:.1f}" if t_full else ">"+ str(config.simulation_time)
            st.markdown(metric_card("⏱️ Waktu Penuh", val, "menit"), unsafe_allow_html=True)
        with c2:
            total_vol = config.inlet_flow_rate * (t_full or config.simulation_time) * 60 * 1000
            st.markdown(metric_card("💧 Volume Diisi", f"{total_vol:.0f}", "Liter", "green"), unsafe_allow_html=True)
        with c3:
            q_in_lps = config.inlet_flow_rate * 1000
            st.markdown(metric_card("🚿 Laju Q_in", f"{q_in_lps:.3f}", "L/s", "orange"), unsafe_allow_html=True)
        with c4:
            h_final = float(df_fill["Ketinggian Air (m)"].iloc[-1])
            st.markdown(metric_card("📏 Ketinggian Akhir", f"{h_final:.2f}", "m"), unsafe_allow_html=True)

        st.plotly_chart(
            plot_height_profile(df_fill, "Profil Pengisian Tangki", config.height, show_qio=False),
            use_container_width=True
        )
        st.plotly_chart(plot_fill_percentage(df_fill), use_container_width=True)

        with st.expander("📐 Detail Model Matematika Pengisian"):
            st.markdown(f"""
            **Persamaan untuk Pengisian (outlet tertutup):**

            $$\\frac{{dh}}{{dt}} = \\frac{{Q_{{in}}}}{{A_{{tank}}}}$$

            **Solusi Analitik:**

            $$h(t) = h_0 + \\frac{{Q_{{in}}}}{{A_{{tank}}}} \\cdot t$$

            **Nilai parameter:**
            - $Q_{{in}}$ = {config.inlet_flow_rate*1000:.4f} L/s = {config.inlet_flow_rate:.6f} m³/s
            - $A_{{tank}} = \\pi r^2$ = {config.area:.4f} m²
            - $\\frac{{dh}}{{dt}}$ = {config.inlet_flow_rate/config.area*100:.4f} cm/s
            - Waktu teoritis penuh = $\\frac{{H_{{max}} - h_0}}{{dh/dt}}$ = {(config.height - config.initial_level) / (config.inlet_flow_rate / config.area) / 60:.2f} menit
            """)

        with st.expander("📋 Tampilkan Data Simulasi"):
            st.dataframe(df_fill.style.format({
                "Waktu (menit)": "{:.1f}",
                "Ketinggian Air (m)": "{:.4f}",
                "Volume Air (m³)": "{:.4f}",
                "Volume Air (L)": "{:.1f}",
                "Tingkat Pengisian (%)": "{:.2f}",
                "Q_in (L/s)": "{:.4f}",
            }), use_container_width=True, height=300)
            csv = df_fill.to_csv(index=False)
            st.download_button("📥 Download CSV", csv, "simulasi_pengisian.csv", "text/csv")


    # ════════════════════════════════════════════════════════
    # TAB 3 — PENGOSONGAN
    # ════════════════════════════════════════════════════════
    with tab3:
        st.markdown('<div class="section-header">⬇️ Simulasi Pengosongan Tangki (Outlet Only)</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        📌 Pada skenario ini, <b>hanya outlet yang aktif</b> (inlet ditutup).
        Air mengalir keluar mengikuti <b>Hukum Torricelli</b>: laju aliran berkurang
        seiring turunnya ketinggian air.
        </div>
        """, unsafe_allow_html=True)

        cfg_empty = TankConfig(
            radius=config.radius, height=config.height,
            initial_level=config.height,
            outlet_diameter=config.outlet_diameter,
            outlet_cd=config.outlet_cd,
            inlet_flow_rate=config.inlet_flow_rate,
            simulation_time=config.simulation_time,
        )
        sim_empty = WaterTankSimulator(cfg_empty)
        with st.spinner("Menjalankan simulasi pengosongan..."):
            df_empty = sim_empty.run(inlet_on=False, outlet_on=True)

        empty_rows = df_empty[df_empty["Ketinggian Air (m)"] <= config.height * 0.001]
        t_empty = float(empty_rows["Waktu (menit)"].iloc[0]) if not empty_rows.empty else None

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            val = f"{t_empty:.1f}" if t_empty else ">" + str(config.simulation_time)
            st.markdown(metric_card("⏱️ Waktu Kosong", val, "menit", "red"), unsafe_allow_html=True)
        with c2:
            q_out_max = config.outlet_cd * config.outlet_area * math.sqrt(2 * config.g * config.height) * 1000
            st.markdown(metric_card("🌊 Q_out Maks", f"{q_out_max:.3f}", "L/s", "orange"), unsafe_allow_html=True)
        with c3:
            h_final_e = float(df_empty["Ketinggian Air (m)"].iloc[-1])
            st.markdown(metric_card("📏 Ketinggian Akhir", f"{h_final_e:.4f}", "m"), unsafe_allow_html=True)
        with c4:
            v_drained = (config.height - h_final_e) * config.area * 1000
            st.markdown(metric_card("💧 Volume Terkuras", f"{v_drained:.0f}", "Liter", "green"), unsafe_allow_html=True)

        st.plotly_chart(
            plot_height_profile(df_empty, "Profil Pengosongan Tangki (Hukum Torricelli)", config.height),
            use_container_width=True
        )
        st.plotly_chart(plot_fill_percentage(df_empty), use_container_width=True)

        with st.expander("📐 Detail Model Matematika Pengosongan"):
            q0 = config.outlet_cd * config.outlet_area * math.sqrt(2 * config.g * config.height)
            k = config.outlet_cd * config.outlet_area * math.sqrt(2 * config.g) / config.area
            t_theory = 2 * config.height / (k * math.sqrt(config.height)) / 60 if config.height > 0 else 0
            st.markdown(f"""
            **Hukum Torricelli:**

            $$Q_{{out}} = C_d \\cdot A_{{out}} \\cdot \\sqrt{{2 g h}}$$

            **Persamaan ODE:**

            $$\\frac{{dh}}{{dt}} = -\\frac{{C_d \\cdot A_{{out}}}}{{A_{{tank}}}} \\cdot \\sqrt{{2 g h}}$$

            **Solusi Analitik:**

            $$h(t) = \\left(\\sqrt{{h_0}} - \\frac{{k}}{{2}} t\\right)^2, \\quad k = \\frac{{C_d A_{{out}} \\sqrt{{2g}}}}{{A_{{tank}}}}$$

            **Nilai parameter:**
            - $C_d$ = {config.outlet_cd}
            - $A_{{out}}$ = {config.outlet_area*10000:.4f} cm²
            - $A_{{tank}}$ = {config.area:.4f} m²
            - $Q_{{out,max}}$ (saat penuh) = {q0*1000:.4f} L/s
            - Waktu teoritis kosong ≈ {t_theory:.2f} menit
            """)

        with st.expander("📋 Tampilkan Data Simulasi"):
            st.dataframe(df_empty.style.format({col: "{:.4f}" for col in df_empty.columns}),
                         use_container_width=True, height=300)
            csv = df_empty.to_csv(index=False)
            st.download_button("📥 Download CSV", csv, "simulasi_pengosongan.csv", "text/csv")


    # ════════════════════════════════════════════════════════
    # TAB 4 — SIMULTAN
    # ════════════════════════════════════════════════════════
    with tab4:
        st.markdown('<div class="section-header">↕️ Simulasi Pengisian + Pengosongan Bersamaan</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        📌 Skenario <b>realistis</b>: inlet dan outlet aktif bersamaan.
        Ketinggian air bergantung pada keseimbangan antara Q_in dan Q_out(h).
        Sistem akan menuju <b>keadaan tunak (steady state)</b> jika Q_in = Q_out.
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Menjalankan simulasi simultan..."):
            df_sim = sim.run(inlet_on=config.inlet_active, outlet_on=config.outlet_active)

        h_ss = (config.inlet_flow_rate / (config.outlet_cd * config.outlet_area))**2 / (2 * config.g)
        h_ss = min(h_ss, config.height)
        h_final_sim = float(df_sim["Ketinggian Air (m)"].iloc[-1])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(metric_card("📏 h Steady State", f"{h_ss:.3f}", "m"), unsafe_allow_html=True)
        with c2:
            pct_ss = h_ss / config.height * 100
            col = "green" if pct_ss >= 30 else "red"
            st.markdown(metric_card("📊 Pengisian SS", f"{pct_ss:.1f}", "%", col), unsafe_allow_html=True)
        with c3:
            q_ss = config.outlet_cd * config.outlet_area * math.sqrt(2 * config.g * h_ss) * 1000
            st.markdown(metric_card("⚖️ Q (Seimbang)", f"{q_ss:.3f}", "L/s", "orange"), unsafe_allow_html=True)
        with c4:
            st.markdown(metric_card("📏 h Akhir Sim.", f"{h_final_sim:.3f}", "m"), unsafe_allow_html=True)

        st.plotly_chart(
            plot_height_profile(df_sim, "Profil Simulasi Simultan (Inlet + Outlet)", config.height),
            use_container_width=True
        )

        st.markdown('<div class="section-header">⚖️ Analisis Keseimbangan</div>',
                    unsafe_allow_html=True)
        col_l, col_r = st.columns(2)
        with col_l:
            h_range = np.linspace(0, config.height, 200)
            q_out_range = config.outlet_cd * config.outlet_area * np.sqrt(2 * config.g * h_range) * 1000
            q_in_line = np.full_like(h_range, config.inlet_flow_rate * 1000)

            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(x=h_range, y=q_out_range,
                             line=dict(color="#1565c0", width=2),
                             name="Q_out(h) — Torricelli"))
            fig_eq.add_trace(go.Scatter(x=h_range, y=q_in_line,
                             line=dict(color="#4caf50", width=2, dash="dash"),
                             name="Q_in (konstan)"))
            fig_eq.add_vline(x=h_ss, line_dash="dot", line_color="#90caf9",
                             annotation_text=f"h_ss={h_ss:.3f}m",
                             annotation_font_color="#0d47a1")
            fig_eq.update_layout(
                title=dict(text="Kurva Keseimbangan Q_in = Q_out", font=dict(color="#0d47a1")),
                xaxis_title="Ketinggian h (m)", yaxis_title="Laju Aliran (L/s)",
                plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
                height=320, margin=dict(l=50, r=20, t=50, b=40),
                xaxis=dict(gridcolor=GRID_COLOR),
                yaxis=dict(gridcolor=GRID_COLOR),
                font=dict(color="#0d47a1"),
                legend=dict(bgcolor="rgba(255,255,255,0.6)"),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

        with col_r:
            st.markdown("**🧮 Analisis Steady State:**")
            st.markdown(f"""
            Kondisi steady state tercapai ketika:

            $$Q_{{in}} = Q_{{out}}$$

            $$Q_{{in}} = C_d \\cdot A_{{out}} \\cdot \\sqrt{{2 g h_{{ss}}}}$$

            $$h_{{ss}} = \\frac{{1}}{{2g}} \\left(\\frac{{Q_{{in}}}}{{C_d \\cdot A_{{out}}}}\\right)^2$$

            | Parameter | Nilai |
            |-----------|-------|
            | Q_in | {config.inlet_flow_rate*1000:.4f} L/s |
            | Cd | {config.outlet_cd} |
            | A_out | {config.outlet_area*10000:.4f} cm² |
            | **h_ss** | **{h_ss:.4f} m** |
            | **% Kapasitas** | **{h_ss/config.height*100:.1f}%** |
            """)
            if h_ss >= config.height:
                st.markdown('<div class="warn-box">⚠️ Q_in > Q_out(H_max): tangki akan PENUH! Kurangi Q_in atau perbesar outlet.</div>', unsafe_allow_html=True)
            elif h_ss < 0.05 * config.height:
                st.markdown('<div class="warn-box">⚠️ h_ss sangat rendah: Q_out > Q_in. Pertimbangkan memperbesar inlet.</div>', unsafe_allow_html=True)

        with st.expander("📋 Tampilkan Data Simulasi"):
            st.dataframe(df_sim.style.format({col: "{:.4f}" for col in df_sim.columns}),
                         use_container_width=True, height=300)
            csv = df_sim.to_csv(index=False)
            st.download_button("📥 Download CSV", csv, "simulasi_simultan.csv", "text/csv")


    # ════════════════════════════════════════════════════════
    # TAB 5 — PERBANDINGAN SKENARIO
    # ════════════════════════════════════════════════════════
    with tab5:
        st.markdown('<div class="section-header">📊 Perbandingan Multi-Skenario</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="info-box">📌 Bandingkan berbagai kombinasi Q_in untuk melihat efeknya terhadap profil ketinggian.</div>', unsafe_allow_html=True)

        q_base = config.inlet_flow_rate * 1000
        q_options = {
            f"Q_in = {q_base*0.5:.2f} L/s (50%)" : q_base * 0.5 / 1000,
            f"Q_in = {q_base:.2f} L/s (100%)"    : q_base / 1000,
            f"Q_in = {q_base*1.5:.2f} L/s (150%)": q_base * 1.5 / 1000,
            f"Q_in = {q_base*2.0:.2f} L/s (200%)": q_base * 2.0 / 1000,
        }

        selected = st.multiselect(
            "Pilih skenario untuk dibandingkan:",
            list(q_options.keys()),
            default=list(q_options.keys()),
        )

        if selected:
            results = {}
            with st.spinner("Menjalankan semua skenario..."):
                for label in selected:
                    q_val = q_options[label]
                    df_s = sim.run(inlet_on=True, outlet_on=True, q_in_override=q_val)
                    results[label] = df_s

            st.plotly_chart(plot_comparison(results, config.height), use_container_width=True)

            summary_rows = []
            for label, df_s in results.items():
                h_f = float(df_s["Ketinggian Air (m)"].iloc[-1])
                q_val = q_options[label]
                h_ss_s = min((q_val / (config.outlet_cd * config.outlet_area))**2 / (2*config.g), config.height)
                summary_rows.append({
                    "Skenario": label,
                    "h Akhir (m)": f"{h_f:.3f}",
                    "h Steady State (m)": f"{h_ss_s:.3f}",
                    "% Kapasitas Akhir": f"{h_f/config.height*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Pilih minimal satu skenario untuk ditampilkan.")


    # ════════════════════════════════════════════════════════
    # TAB 6 — UKURAN OPTIMAL
    # ════════════════════════════════════════════════════════
    with tab6:
        st.markdown('<div class="section-header">📐 Penentuan Ukuran Pam Optimal</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        📌 Tentukan ukuran tangki optimal berdasarkan kebutuhan air harian dan jumlah penghuni.
        Target: tangki harus mampu memasok air selama <b>minimal 6–24 jam</b> tanpa pengisian ulang.
        </div>
        """, unsafe_allow_html=True)

        col_l, col_r = st.columns([1, 1.2])
        with col_l:
            st.markdown("**🎯 Parameter Kebutuhan**")
            target_hours = st.slider("Target Durasi Pasokan (jam)", 4, 48, 12, 2)
            per_person_liter = st.slider("Konsumsi per Orang (L/hari)", 50, 300, 150, 10)
            safety_factor = st.slider("Faktor Keamanan", 1.0, 2.0, 1.2, 0.1)

            demand_calc = config.residents * per_person_liter / 1000
            required_vol = demand_calc / 24 * target_hours * safety_factor

            st.markdown("---")
            st.markdown("**📊 Hasil Perhitungan:**")
            st.metric("Kebutuhan Air/Hari", f"{demand_calc:.1f} m³")
            st.metric("Volume Minimum Diperlukan", f"{required_vol:.2f} m³")
            st.metric("Volume = Liter", f"{required_vol*1000:.0f} L")

            r_rec = math.sqrt(required_vol / (math.pi * 3.0))
            st.markdown("---")
            st.markdown(f"""
            **💡 Rekomendasi Dimensi (H=3m):**
            - Radius ≥ **{r_rec:.2f} m**
            - Diameter ≥ **{r_rec*2:.2f} m**
            - Volume = **{math.pi*r_rec**2*3:.2f} m³**
            """)

        with col_r:
            st.plotly_chart(
                plot_optimal_sizing(demand_calc, config.residents),
                use_container_width=True
            )

        st.markdown("---")
        st.markdown('<div class="section-header">📈 Sensitivitas: Volume vs Jumlah Penghuni</div>',
                    unsafe_allow_html=True)

        residents_range = np.arange(50, 601, 50)
        vol_needed = residents_range * per_person_liter / 1000 / 24 * target_hours * safety_factor

        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(
            x=residents_range, y=vol_needed,
            fill='tozeroy', fillcolor="rgba(30, 136, 229, 0.12)",
            line=dict(color="#1e88e5", width=2.5),
            name="Volume Diperlukan",
            hovertemplate="Penghuni: %{x}<br>Volume: %{y:.2f} m³<extra></extra>",
        ))
        fig_sens.add_hline(y=config.max_volume, line_dash="dash",
                           line_color="#4caf50",
                           annotation_text=f"Kapasitas Saat Ini: {config.max_volume:.2f} m³",
                           annotation_font_color="#4caf50")
        fig_sens.update_layout(
            title=dict(text="Volume Tangki Minimum vs Jumlah Penghuni", font=dict(color="#0d47a1")),
            xaxis_title="Jumlah Penghuni", yaxis_title="Volume (m³)",
            plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
            height=350, margin=dict(l=50, r=20, t=50, b=40),
            xaxis=dict(gridcolor=GRID_COLOR),
            yaxis=dict(gridcolor=GRID_COLOR),
            font=dict(color="#0d47a1"),
        )
        st.plotly_chart(fig_sens, use_container_width=True)

    # ── Footer ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
        <div class="footer-box">
        💧 <b>Simulasi Pam Air — MODSIM 2026</b> &nbsp;|&nbsp;
        Continuous Simulation with ODE (RK45) &nbsp;|&nbsp;
        Hukum Torricelli &nbsp;|&nbsp;
        Streamlit + Plotly
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
