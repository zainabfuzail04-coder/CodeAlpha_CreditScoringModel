import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.features  # noqa: F401,E402  # ensure pickled FunctionTransformer resolves

DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"

# Nova Bank Credit Risk — Dark Navy Palette
BG = "#0B1220"
CARD = "#131C2E"
CARD_ALT = "#182338"
BORDER = "#24324A"
TEXT = "#E6EDF7"
MUTED = "#94A3B8"
PRIMARY = "#3B82F6"
SUCCESS = "#22C55E"
WARNING = "#F59E0B"
DANGER = "#EF4444"

# Neutral blue ramp for non-risk categorical charts
NEUTRAL_BLUES = [PRIMARY, "#60A5FA", "#1D4ED8", "#93C5FD", "#64748B", "#2563EB"]

# Risk continuous scale (green -> amber -> red) strictly for default rates
RISK_SCALE = [
    [0.0, "#14532D"],
    [0.25, "#1E4D3B"],
    [0.5, "#B45309"],
    [0.75, "#DC2626"],
    [1.0, "#991B1B"],
]

INTENT_LABELS = {
    "DEBTCONSOLIDATION": "Debt consolidation",
    "EDUCATION": "Education",
    "HOMEIMPROVEMENT": "Home improvement",
    "MEDICAL": "Medical",
    "PERSONAL": "Personal",
    "VENTURE": "Venture",
}

OWNERSHIP_LABELS = {
    "MORTGAGE": "Mortgage",
    "OTHER": "Other",
    "OWN": "Own",
    "RENT": "Rent",
}

DEFAULT_FORM = {
    "form_age": 30,
    "form_income": 55000,
    "form_home": "RENT",
    "form_emp": 5,
    "form_intent": "EDUCATION",
    "form_grade": "B",
    "form_amount": 10000,
    "form_rate": 11.0,
    "form_prev_default": "N",
    "form_cred_hist": 5,
}

st.set_page_config(
    page_title="Nova Bank Credit Risk",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background-color: {BG};
        color: {TEXT};
      }}
      .block-container {{
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
      }}
      [data-testid="stSidebar"] {{
        background-color: {CARD};
        border-right: 1px solid {BORDER};
      }}
      [data-testid="stSidebar"] * {{
        color: {TEXT};
      }}
      .brand {{
        border-bottom: 1px solid {BORDER};
        padding: 0 4px 16px;
        margin-bottom: 12px;
      }}
      .brand-title {{
        font-size: 1.45rem;
        font-weight: 700;
        color: {TEXT};
        letter-spacing: -0.02em;
        line-height: 1.2;
      }}
      .brand-sub {{
        color: {PRIMARY};
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 2px;
      }}
      /* Sidebar navigation pills */
      [data-testid="stSidebar"] [data-testid="stRadio"],
      [data-testid="stSidebar"] [role="radiogroup"],
      [data-testid="stSidebar"] [role="radiogroup"] > div,
      [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]) {{
        width: 100% !important;
        align-items: stretch;
      }}
      [data-testid="stSidebar"] [role="radiogroup"] {{
        gap: 6px;
      }}
      [data-testid="stSidebar"] [role="radiogroup"] label {{
        width: 100%;
        margin: 0;
        padding: 10px 12px;
        border-radius: 8px;
        border: 1px solid transparent;
        cursor: pointer;
        transition: background-color 0.15s ease, border-color 0.15s ease;
      }}
      [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
      [data-testid="stSidebar"] [role="radiogroup"] label div:has(+ [data-testid="stMarkdownContainer"]) {{
        display: none;
      }}
      [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
        background-color: {CARD_ALT};
        border-color: {BORDER};
      }}
      [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background-color: {PRIMARY};
        border-color: {PRIMARY};
      }}
      [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{
        color: #FFFFFF !important;
        font-weight: 600;
      }}
      /* Page header */
      .page-header {{
        margin-bottom: 1.25rem;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid {BORDER};
      }}
      .page-header h1 {{
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: {TEXT};
        letter-spacing: -0.02em;
        line-height: 1.2;
      }}
      .page-header p {{
        margin: 0.35rem 0 0;
        font-size: 0.95rem;
        color: {MUTED};
      }}
      /* Equal-height responsive KPI grid */
      .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 1.25rem;
      }}
      .kpi-card {{
        background-color: {CARD};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 132px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
      }}
      .kpi-label {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {MUTED};
        text-transform: uppercase;
        letter-spacing: 0.04em;
      }}
      .kpi-value {{
        font-size: 2rem;
        font-weight: 700;
        color: {TEXT};
        line-height: 1.15;
        margin: 6px 0;
      }}
      .kpi-sub {{
        font-size: 0.8rem;
        color: {MUTED};
        line-height: 1.4;
      }}
      .tone-danger {{ color: {DANGER}; }}
      .tone-warning {{ color: {WARNING}; }}
      .tone-success {{ color: {SUCCESS}; }}
      .tone-primary {{ color: {PRIMARY}; }}
      /* Chart wrappers & cards */
      [data-testid="stPlotlyChart"] {{
        background-color: {CARD};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 6px 8px 4px;
      }}
      .section-title {{
        font-size: 1.05rem;
        font-weight: 600;
        color: {TEXT};
        margin: 1rem 0 0.45rem;
      }}
      .info-banner {{
        background-color: {CARD};
        border: 1px solid {BORDER};
        border-left: 3px solid {PRIMARY};
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: {MUTED};
        margin-bottom: 1rem;
        line-height: 1.45;
      }}
      .info-banner strong {{ color: {TEXT}; }}
      .warn-banner {{
        background-color: {CARD};
        border: 1px solid {BORDER};
        border-left: 3px solid {WARNING};
        border-radius: 8px;
        padding: 12px 15px;
        font-size: 0.86rem;
        color: {MUTED};
        margin-top: 0.75rem;
        line-height: 1.5;
      }}
      .warn-banner strong {{ color: {TEXT}; }}
      .risk-panel {{
        background-color: {CARD};
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 20px 22px;
        margin-top: 0.5rem;
      }}
      .risk-badge {{
        display: inline-block;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 10px;
      }}
      .risk-low {{
        background-color: rgba(34, 197, 94, 0.16);
        color: {SUCCESS};
        border: 1px solid rgba(34, 197, 94, 0.45);
      }}
      .risk-medium {{
        background-color: rgba(245, 158, 11, 0.16);
        color: {WARNING};
        border: 1px solid rgba(245, 158, 11, 0.45);
      }}
      .risk-high {{
        background-color: rgba(239, 68, 68, 0.16);
        color: {DANGER};
        border: 1px solid rgba(239, 68, 68, 0.45);
      }}
      /* Form section containers */
      [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {CARD};
        border-color: {BORDER} !important;
        border-radius: 12px;
      }}
      .group-heading {{
        font-size: 0.92rem;
        font-weight: 700;
        color: {TEXT};
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid {BORDER};
      }}
      /* Responsive */
      @media (max-width: 1024px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      }}
      @media (max-width: 640px) {{
        .block-container {{ padding-top: 1.2rem; padding-left: 0.9rem; padding-right: 0.9rem; }}
        .kpi-grid {{ grid-template-columns: 1fr; gap: 10px; }}
        .kpi-value {{ font-size: 1.65rem; }}
        .page-header h1 {{ font-size: 1.45rem; }}
      }}
      /* Buttons */
      .stButton > button, .stDownloadButton > button {{
        border-radius: 8px;
        border: 1px solid {BORDER};
        font-weight: 600;
      }}
      .stButton > button[kind="primary"] {{
        background-color: {PRIMARY};
        border-color: {PRIMARY};
        color: #FFFFFF;
      }}
      .stButton > button[kind="primary"]:hover {{
        background-color: #2563EB;
        border-color: #2563EB;
      }}
      .stButton > button[kind="secondary"], .stDownloadButton > button {{
        background-color: {CARD_ALT};
        color: {TEXT};
      }}
      .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {{
        border-color: {PRIMARY};
        color: #FFFFFF;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, int, int]:
    raw = pd.read_csv(DATA_PATH)
    dup_count = int(raw.duplicated().sum())
    df = raw.drop_duplicates().copy()
    age_removed = int((df["person_age"] > 100).sum())
    df = df[df["person_age"] <= 100].copy()
    df["Age"] = pd.cut(
        df["person_age"],
        [0, 29, 39, 49, 59, 200],
        labels=["20–29", "30–39", "40–49", "50–59", "60+"],
    ).astype(str)
    df["Employment"] = (
        pd.cut(
            df["person_emp_length"].where(df["person_emp_length"] <= 60),
            [-1, 0, 5, 10, 20, 60],
            labels=["<1 yr", "1–5 yrs", "6–10 yrs", "11–20 yrs", "21+ yrs"],
        )
        .astype(object)
        .fillna("Unknown")
    )
    df["Purpose"] = df["loan_intent"].map(INTENT_LABELS).fillna(df["loan_intent"])
    df["Ownership"] = df["person_home_ownership"].map(OWNERSHIP_LABELS).fillna(df["person_home_ownership"])
    df["High risk"] = df["loan_grade"].isin(list("DEFG")) | (df["loan_percent_income"] > 0.30)
    return df, dup_count, age_removed


@st.cache_resource
def load_model_artifact(mtime: float):
    return joblib.load(MODEL_PATH)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_kpis(items: list[dict]) -> None:
    cards = []
    for item in items:
        tone = f' {item["tone"]}' if item.get("tone") else ""
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{item["label"]}</div>'
            f'<div class="kpi-value{tone}">{item["value"]}</div>'
            f'<div class="kpi-sub">{item["sub"]}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def risk_color(rate: float) -> str:
    if rate >= 0.30:
        return DANGER
    if rate >= 0.15:
        return WARNING
    return SUCCESS


def style_fig(fig: go.Figure, title: str, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color=TEXT, size=15), x=0.01, xanchor="left"),
        height=height,
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, size=12),
        margin=dict(l=18, r=18, t=50, b=18),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=MUTED, size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor=CARD_ALT, bordercolor=BORDER, font_color=TEXT),
    )
    fig.update_xaxes(
        tickfont=dict(color=MUTED),
        title_font=dict(color=MUTED),
        gridcolor=BORDER,
        zerolinecolor=BORDER,
    )
    fig.update_yaxes(
        tickfont=dict(color=MUTED),
        title_font=dict(color=MUTED),
        gridcolor=BORDER,
        zerolinecolor=BORDER,
    )
    return fig


def show_chart(container, fig: go.Figure, title: str, height: int = 340, legend: bool = False) -> None:
    container.plotly_chart(style_fig(fig, title, height=height, legend=legend), width="stretch", theme=None)


def make_confusion_matrix_fig(cm: np.ndarray, title: str) -> go.Figure:
    tn, fp, fn, tp = (int(v) for v in np.asarray(cm).ravel())
    neg_total = tn + fp or 1
    pos_total = fn + tp or 1

    # Discrete color index: 0=TN (green), 1=TP (green), 2=FP (amber), 3=FN (red)
    # Row 0 (bottom) = Actual Default, Row 1 (top) = Actual Repaid
    z_grid = [[3, 1], [0, 2]]
    text_grid = [
        [
            f"<b>Missed Default (FN)</b><br>{fn:,}<br><span style='font-size:11px'>{fn / pos_total:.1%} of defaults</span>",
            f"<b>Caught Default (TP)</b><br>{tp:,}<br><span style='font-size:11px'>{tp / pos_total:.1%} of defaults</span>",
        ],
        [
            f"<b>Correct Repaid (TN)</b><br>{tn:,}<br><span style='font-size:11px'>{tn / neg_total:.1%} of repaid</span>",
            f"<b>False Alarm (FP)</b><br>{fp:,}<br><span style='font-size:11px'>{fp / neg_total:.1%} of repaid</span>",
        ],
    ]
    discrete_scale = [
        [0.0, "#123225"],
        [0.33, "#123225"],
        [0.34, "#153D2B"],
        [0.66, "#3D2B10"],
        [0.67, "#3D2B10"],
        [1.0, "#4A1818"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_grid,
            x=["Predicted: Repaid", "Predicted: Default"],
            y=["Actual: Default", "Actual: Repaid"],
            zmin=0,
            zmax=3,
            colorscale=discrete_scale,
            showscale=False,
            hoverinfo="skip",
            xgap=4,
            ygap=4,
        )
    )
    annotations = []
    y_labels = ["Actual: Default", "Actual: Repaid"]
    x_labels = ["Predicted: Repaid", "Predicted: Default"]
    for yi, y_val in enumerate(y_labels):
        for xi, x_val in enumerate(x_labels):
            annotations.append(
                dict(
                    x=x_val,
                    y=y_val,
                    text=text_grid[yi][xi],
                    showarrow=False,
                    font=dict(color=TEXT, size=13),
                    align="center",
                )
            )
    fig.update_layout(annotations=annotations)
    fig.update_xaxes(side="bottom", showgrid=False)
    fig.update_yaxes(showgrid=False)
    return style_fig(fig, title, height=320)


# Load dataset
df, dup_removed, age_removed = load_data()

# Sidebar brand & navigation
st.sidebar.markdown(
    '<div class="brand">'
    '<div class="brand-title">Nova Bank</div>'
    '<div class="brand-sub">Credit Risk</div>'
    "</div>",
    unsafe_allow_html=True,
)

nav_icons = {
    "Overview": "monitoring",
    "Credit exposure": "account_balance",
    "Model performance": "speed",
    "Check a borrower": "person_search",
}
page = st.sidebar.radio(
    "Navigation",
    list(nav_icons),
    format_func=lambda p: f":material/{nav_icons[p]}:  {p}",
    label_visibility="collapsed",
)

# Sidebar filters for analytical pages
d = df
if page in ("Overview", "Credit exposure"):
    filters = [
        ("person_home_ownership", "Home ownership", OWNERSHIP_LABELS),
        ("loan_intent", "Loan purpose", INTENT_LABELS),
        ("loan_grade", "Loan grade", None),
    ]

    def reset_filters() -> None:
        for col, _, _ in filters:
            st.session_state[f"flt_{col}"] = []

    with st.sidebar.expander(":material/filter_alt: Filters", expanded=True):
        for col, label, label_map in filters:
            options = sorted(df[col].unique().tolist())
            fmt = (lambda v, m=label_map: m.get(v, v)) if label_map else str
            pick = st.multiselect(label, options, format_func=fmt, key=f"flt_{col}", placeholder="All")
            if pick:
                d = d[d[col].isin(pick)]
        st.button(":material/restart_alt: Reset filters", on_click=reset_filters, width="stretch")

    st.sidebar.caption(
        f"Showing {len(d):,} of {len(df):,} clean loans "
        f"({dup_removed:,} duplicates removed)."
    )

    if d.empty:
        st.warning("No loans match the selected filters. Reset or broaden a filter to view data.")
        st.stop()

# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    page_header(
        "Borrower Risk Overview",
        "Portfolio-level default metrics, borrower demographics, and filtered loan records.",
    )

    default_rate = float(d["loan_status"].mean())
    defaults_n = int(d["loan_status"].sum())
    repaid_n = len(d) - defaults_n
    high_risk_n = int(d["High risk"].sum())
    high_risk_pct = high_risk_n / len(d)
    avg_income = float(d["person_income"].mean())
    avg_int = float(d["loan_int_rate"].mean()) if d["loan_int_rate"].notna().any() else 0.0

    render_kpis(
        [
            {
                "label": "Default rate",
                "value": f"{default_rate:.1%}",
                "sub": f"{defaults_n:,} defaulted · {repaid_n:,} repaid",
                "tone": "tone-danger" if default_rate >= 0.30 else ("tone-warning" if default_rate >= 0.15 else "tone-success"),
            },
            {
                "label": "Number of loans",
                "value": f"{len(d):,}",
                "sub": f"Avg income ${avg_income:,.0f} · {dup_removed:,} dupes removed",
            },
            {
                "label": "Total loan amount",
                "value": f"${d['loan_amnt'].sum() / 1e6:.2f}M",
                "sub": f"Avg loan ${d['loan_amnt'].mean():,.0f} · Avg rate {avg_int:.2f}%",
            },
            {
                "label": "High-risk loans",
                "value": f"{high_risk_n:,}",
                "sub": f"{high_risk_pct:.1%} of view · Grade D–G or loan/income > 30%",
                "tone": "tone-warning",
            },
        ]
    )

    # Row 1 — 2-column grid (Risk trends)
    r1a, r1b = st.columns(2)
    g_grade = (
        d.groupby("loan_grade", as_index=False)
        .agg(default_rate=("loan_status", "mean"), count=("loan_status", "size"))
        .sort_values("loan_grade")
    )
    fig_grade = go.Figure(
        go.Bar(
            x=g_grade["loan_grade"],
            y=g_grade["default_rate"],
            marker_color=[risk_color(r) for r in g_grade["default_rate"]],
            text=[f"{r:.1%}" for r in g_grade["default_rate"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            customdata=g_grade["count"],
            hovertemplate="Grade %{x}<br>Default rate: %{y:.1%}<br>Loans: %{customdata:,}<extra></extra>",
        )
    )
    fig_grade.update_yaxes(title="Default rate", tickformat=".0%", range=[0, min(1.08, max(0.25, float(g_grade["default_rate"].max()) * 1.22))])
    fig_grade.update_xaxes(title="Loan grade")
    show_chart(r1a, fig_grade, "Default rate by loan grade")

    emp_order = ["<1 yr", "1–5 yrs", "6–10 yrs", "11–20 yrs", "21+ yrs", "Unknown"]
    g_emp = (
        d.groupby("Employment", as_index=False)
        .agg(default_rate=("loan_status", "mean"), count=("loan_status", "size"))
    )
    g_emp["Employment"] = pd.Categorical(g_emp["Employment"], categories=emp_order, ordered=True)
    g_emp = g_emp.sort_values("Employment")
    fig_emp = go.Figure(
        go.Scatter(
            x=g_emp["Employment"],
            y=g_emp["default_rate"],
            mode="lines+markers+text",
            line=dict(color=WARNING, width=2.5),
            marker=dict(size=8, color=WARNING, line=dict(width=1.5, color=BG)),
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.14)",
            text=[f"{r:.1%}" for r in g_emp["default_rate"]],
            textposition="top center",
            textfont=dict(color=TEXT, size=11),
            customdata=g_emp["count"],
            hovertemplate="%{x}<br>Default rate: %{y:.1%}<br>Loans: %{customdata:,}<extra></extra>",
        )
    )
    fig_emp.update_yaxes(title="Default rate", tickformat=".0%", range=[0, min(1.05, max(0.35, float(g_emp["default_rate"].max()) * 1.3))])
    fig_emp.update_xaxes(title="Years employed")
    show_chart(r1b, fig_emp, "Default rate by years employed")

    # Row 2 — 2-column grid (Portfolio mix — neutral blues)
    r2a, r2b = st.columns(2)
    g_home = d["Ownership"].value_counts().reset_index()
    g_home.columns = ["Ownership", "Count"]
    fig_home = px.pie(
        g_home,
        names="Ownership",
        values="Count",
        hole=0.62,
        color_discrete_sequence=NEUTRAL_BLUES,
    )
    fig_home.update_traces(
        textinfo="label+percent",
        textfont=dict(color=TEXT, size=12),
        marker=dict(line=dict(color=CARD, width=2)),
        hovertemplate="%{label}<br>Loans: %{value:,} (%{percent})<extra></extra>",
    )
    show_chart(r2a, fig_home, "Loans by home ownership")

    age_order = ["20–29", "30–39", "40–49", "50–59", "60+"]
    g_age = d.groupby("Age", as_index=False).agg(avg_loan=("loan_amnt", "mean"), count=("loan_amnt", "size"))
    g_age["Age"] = pd.Categorical(g_age["Age"], categories=age_order, ordered=True)
    g_age = g_age.sort_values("Age")
    fig_age = go.Figure(
        go.Bar(
            x=g_age["Age"],
            y=g_age["avg_loan"],
            marker_color=PRIMARY,
            text=[f"${v:,.0f}" for v in g_age["avg_loan"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            customdata=g_age["count"],
            hovertemplate="Age %{x}<br>Avg loan: $%{y:,.0f}<br>Loans: %{customdata:,}<extra></extra>",
        )
    )
    fig_age.update_yaxes(title="Average loan ($)", tickprefix="$", range=[0, float(g_age["avg_loan"].max()) * 1.25])
    fig_age.update_xaxes(title="Borrower age group")
    show_chart(r2b, fig_age, "Average loan amount by age")

    # Row 3 — 2-column grid (Credit history risk signal)
    r3a, r3b = st.columns(2)
    g_prev = d["cb_person_default_on_file"].map({"N": "No previous default", "Y": "Previous default"}).value_counts().reset_index()
    g_prev.columns = ["History", "Count"]
    prev_colors = {"No previous default": SUCCESS, "Previous default": DANGER}
    fig_prev = go.Figure(
        go.Pie(
            labels=g_prev["History"],
            values=g_prev["Count"],
            hole=0.62,
            marker=dict(colors=[prev_colors[h] for h in g_prev["History"]], line=dict(color=CARD, width=2)),
            textinfo="label+percent",
            textfont=dict(color=TEXT, size=12),
            hovertemplate="%{label}<br>Loans: %{value:,} (%{percent})<extra></extra>",
        )
    )
    show_chart(r3a, fig_prev, "Loans by prior default on file", height=300)

    g_prev_rate = (
        d.groupby("cb_person_default_on_file", as_index=False)
        .agg(default_rate=("loan_status", "mean"), count=("loan_status", "size"))
    )
    g_prev_rate["Label"] = g_prev_rate["cb_person_default_on_file"].map({"N": "No previous default", "Y": "Previous default"})
    fig_prev_rate = go.Figure(
        go.Bar(
            x=g_prev_rate["Label"],
            y=g_prev_rate["default_rate"],
            marker_color=[prev_colors[l] for l in g_prev_rate["Label"]],
            text=[f"{r:.1%}" for r in g_prev_rate["default_rate"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=12),
            customdata=g_prev_rate["count"],
            hovertemplate="%{x}<br>Default rate: %{y:.1%}<br>Loans: %{customdata:,}<extra></extra>",
        )
    )
    fig_prev_rate.update_yaxes(title="Default rate", tickformat=".0%", range=[0, min(1.05, float(g_prev_rate["default_rate"].max()) * 1.28)])
    show_chart(r3b, fig_prev_rate, "Default rate by prior default on file", height=300)

    # Data table with explicit 500-row notice + full filtered CSV download
    table_cols = [
        "person_age",
        "person_income",
        "Ownership",
        "Purpose",
        "loan_grade",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_default_on_file",
        "loan_status",
    ]
    export_df = d[table_cols].copy()
    export_df["loan_status"] = export_df["loan_status"].map({1: "Default", 0: "Repaid"})
    export_df.columns = [
        "Age",
        "Income ($)",
        "Home ownership",
        "Loan purpose",
        "Grade",
        "Loan amount ($)",
        "Interest rate (%)",
        "Loan / income",
        "Prior default",
        "Status",
    ]

    st.markdown('<div class="section-title">Filtered loan records</div>', unsafe_allow_html=True)
    h_left, h_right = st.columns([3, 1])
    if len(export_df) > 500:
        h_left.caption(f"Showing the first 500 of {len(export_df):,} filtered rows. Use Download CSV to export all {len(export_df):,} rows.")
    else:
        h_left.caption(f"Showing all {len(export_df):,} filtered rows.")
    h_right.download_button(
        label=":material/download: Download CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="nova_bank_filtered_loans.csv",
        mime="text/csv",
        width="stretch",
    )

    st.dataframe(
        export_df.head(500),
        width="stretch",
        height=360,
        hide_index=True,
        column_config={
            "Income ($)": st.column_config.NumberColumn(format="$%d"),
            "Loan amount ($)": st.column_config.NumberColumn(format="$%d"),
            "Interest rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Loan / income": st.column_config.NumberColumn(format="%.2f"),
        },
    )

# ---------------------------------------------------------------------------
# PAGE 2: CREDIT EXPOSURE
# ---------------------------------------------------------------------------
elif page == "Credit exposure":
    page_header(
        "Credit Exposure",
        "Principal lent by loan purpose and grade alongside default-rate concentration.",
    )

    total_exp = float(d["loan_amnt"].sum())
    by_purpose = d.groupby("Purpose", as_index=False).agg(amount=("loan_amnt", "sum"), loans=("loan_amnt", "size")).sort_values("amount", ascending=False)
    by_grade = d.groupby("loan_grade", as_index=False).agg(amount=("loan_amnt", "sum"), loans=("loan_amnt", "size")).sort_values("loan_grade")
    top_purpose = by_purpose.iloc[0]
    high_grade_exp = float(d.loc[d["loan_grade"].isin(list("DEFG")), "loan_amnt"].sum())

    render_kpis(
        [
            {
                "label": "Total exposure",
                "value": f"${total_exp / 1e6:.2f}M",
                "sub": f"{len(d):,} active records in view",
            },
            {
                "label": "Largest purpose",
                "value": top_purpose["Purpose"],
                "sub": f"${top_purpose['amount'] / 1e6:.2f}M ({top_purpose['amount'] / total_exp:.1%} of total)",
            },
            {
                "label": "Sub-investment grade",
                "value": f"${high_grade_exp / 1e6:.2f}M",
                "sub": f"Grades D–G ({high_grade_exp / total_exp:.1%} of exposure)",
                "tone": "tone-warning",
            },
            {
                "label": "Defaulted principal",
                "value": f"${d.loc[d['loan_status'] == 1, 'loan_amnt'].sum() / 1e6:.2f}M",
                "sub": f"{d.loc[d['loan_status'] == 1, 'loan_amnt'].sum() / total_exp:.1%} of total amount lent",
                "tone": "tone-danger",
            },
        ]
    )

    c1, c2 = st.columns(2)
    fig_purp = go.Figure(
        go.Bar(
            x=by_purpose["Purpose"],
            y=by_purpose["amount"] / 1e6,
            marker_color=PRIMARY,
            text=[f"${v / 1e6:.1f}M" for v in by_purpose["amount"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            customdata=by_purpose["loans"],
            hovertemplate="%{x}<br>Exposure: $%{y:.2f}M<br>Loans: %{customdata:,}<extra></extra>",
        )
    )
    fig_purp.update_yaxes(title="Total lent ($M)", tickprefix="$", range=[0, float(by_purpose["amount"].max() / 1e6) * 1.24])
    fig_purp.update_xaxes(title="Loan purpose")
    show_chart(c1, fig_purp, "Total amount lent by purpose")

    fig_grd = go.Figure(
        go.Bar(
            x=by_grade["loan_grade"],
            y=by_grade["amount"] / 1e6,
            marker_color=PRIMARY,
            text=[f"${v / 1e6:.1f}M" for v in by_grade["amount"]],
            textposition="outside",
            textfont=dict(color=TEXT, size=11),
            customdata=by_grade["loans"],
            hovertemplate="Grade %{x}<br>Exposure: $%{y:.2f}M<br>Loans: %{customdata:,}<extra></extra>",
        )
    )
    fig_grd.update_yaxes(title="Total lent ($M)", tickprefix="$", range=[0, float(by_grade["amount"].max() / 1e6) * 1.24])
    fig_grd.update_xaxes(title="Loan grade")
    show_chart(c2, fig_grd, "Total amount lent by grade")

    pivot_rate = d.pivot_table(index="loan_grade", columns="Purpose", values="loan_status", aggfunc="mean")
    pivot_cnt = d.pivot_table(index="loan_grade", columns="Purpose", values="loan_status", aggfunc="size").fillna(0)
    z_vals = pivot_rate.values
    text_vals = [
        [f"{val:.0%}" if pd.notna(val) else "—" for val in row]
        for row in z_vals
    ]
    hover_vals = [
        [
            f"Grade {grade} · {purpose}<br>Default rate: {pivot_rate.loc[grade, purpose]:.1%}<br>Loans: {int(pivot_cnt.loc[grade, purpose]):,}"
            if pd.notna(pivot_rate.loc[grade, purpose])
            else f"Grade {grade} · {purpose}<br>No loans"
            for purpose in pivot_rate.columns
        ]
        for grade in pivot_rate.index
    ]

    fig_hm = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=list(pivot_rate.columns),
            y=list(pivot_rate.index),
            zmin=0.0,
            zmax=1.0,
            colorscale=RISK_SCALE,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(color=TEXT, size=12),
            customdata=hover_vals,
            hovertemplate="%{customdata}<extra></extra>",
            colorbar=dict(
                title=dict(text="Default rate", font=dict(color=MUTED, size=11)),
                tickformat=".0%",
                tickfont=dict(color=MUTED),
                outlinecolor=BORDER,
            ),
            xgap=2,
            ygap=2,
        )
    )
    fig_hm.update_yaxes(title="Loan grade", autorange="reversed", showgrid=False)
    fig_hm.update_xaxes(title="Loan purpose", showgrid=False)
    show_chart(st, fig_hm, "Default rate heatmap: loan grade vs purpose", height=400)

# ---------------------------------------------------------------------------
# MODEL-BACKED PAGES
# ---------------------------------------------------------------------------
else:
    if not MODEL_PATH.exists():
        st.error("Model file not found at `models/model.joblib`. Run `python src/train.py` to train it.")
        st.stop()
    art = load_model_artifact(MODEL_PATH.stat().st_mtime)

    # -----------------------------------------------------------------------
    # PAGE 3: MODEL PERFORMANCE
    # -----------------------------------------------------------------------
    if page == "Model performance":
        page_header(
            "Model Performance",
            "Out-of-sample evaluation, validation threshold tuning, and key predictive drivers.",
        )

        info = art["dataset_info"]
        m_def = art["best_metrics_default"]
        m_tun = art["best_metrics_tuned"]
        thr = float(art["threshold"])
        best_name = art["name"]

        st.markdown(
            f'<div class="info-banner">'
            f'<strong>Evaluation setup:</strong> {info["clean_rows"]:,} clean loans '
            f'({info["duplicates_removed"]:,} exact duplicates and {info["invalid_age_removed"]:,} invalid ages removed; '
            f'{info["invalid_emp_capped"]:,} employment outliers capped) · Stratified split: '
            f'<strong>{info["train_rows"]:,} train</strong> (60%) / '
            f'<strong>{info["val_rows"]:,} validation</strong> (20%) / '
            f'<strong>{info["test_rows"]:,} test</strong> (20%). '
            f'Best model (<strong>{best_name}</strong>) selected by validation ROC-AUC. '
            f'Threshold <strong>{thr:.2f}</strong> chosen on the validation split via {art["threshold_strategy"].lower()}.'
            f"</div>",
            unsafe_allow_html=True,
        )

        recall_delta = (m_tun["recall"] - m_def["recall"]) * 100
        fn_delta = m_tun["fn"] - m_def["fn"]
        prec_delta = (m_tun["precision"] - m_def["precision"]) * 100

        render_kpis(
            [
                {
                    "label": "Recall (defaults caught)",
                    "value": f"{m_tun['recall']:.1%}",
                    "sub": f"{recall_delta:+.1f} pts vs 0.50 ({m_def['recall']:.1%})",
                    "tone": "tone-success",
                },
                {
                    "label": "Missed defaulters",
                    "value": f"{m_tun['fn']:,}",
                    "sub": f"{m_tun['miss_rate']:.1%} miss rate ({fn_delta:+d} vs {m_def['fn']:,} at 0.50)",
                    "tone": "tone-danger",
                },
                {
                    "label": "Precision",
                    "value": f"{m_tun['precision']:.1%}",
                    "sub": f"{prec_delta:+.1f} pts vs 0.50 ({m_def['precision']:.1%}) · {m_tun['fp']:,} false alarms",
                    "tone": "tone-warning",
                },
                {
                    "label": "ROC-AUC (test set)",
                    "value": f"{m_tun['roc_auc']:.4f}",
                    "sub": f"Decision threshold: {thr:.2f} (default 0.50) · F2: {m_tun['f2']:.3f}",
                    "tone": "tone-primary",
                },
            ]
        )

        # Row 1: Model comparison + Precision/Recall trade-off
        r1a, r1b = st.columns(2)
        res_df = art["results"].sort_values("ROC-AUC", ascending=True)
        fig_cmp = go.Figure(
            go.Bar(
                x=res_df["ROC-AUC"],
                y=res_df["Model"],
                orientation="h",
                marker_color=[PRIMARY if n == best_name else "#475569" for n in res_df["Model"]],
                text=[f"{v:.4f}" for v in res_df["ROC-AUC"]],
                textposition="outside",
                textfont=dict(color=TEXT, size=12),
                hovertemplate="%{y}<br>Test ROC-AUC: %{x:.4f}<extra></extra>",
            )
        )
        fig_cmp.update_xaxes(title="Test ROC-AUC", range=[0.75, 1.0])
        show_chart(r1a, fig_cmp, "Model comparison (test ROC-AUC)")

        tc = art["threshold_curve"]
        fig_tc = go.Figure()
        fig_tc.add_trace(
            go.Scatter(
                x=tc["Threshold"],
                y=tc["Recall"],
                mode="lines",
                name="Recall",
                line=dict(color=SUCCESS, width=2.4),
                hovertemplate="Threshold %{x:.2f}<br>Recall: %{y:.1%}<extra></extra>",
            )
        )
        fig_tc.add_trace(
            go.Scatter(
                x=tc["Threshold"],
                y=tc["Precision"],
                mode="lines",
                name="Precision",
                line=dict(color=PRIMARY, width=2.4),
                hovertemplate="Threshold %{x:.2f}<br>Precision: %{y:.1%}<extra></extra>",
            )
        )
        fig_tc.add_trace(
            go.Scatter(
                x=tc["Threshold"],
                y=tc["F2"],
                mode="lines",
                name="F2 score",
                line=dict(color=WARNING, width=2.0, dash="dot"),
                hovertemplate="Threshold %{x:.2f}<br>F2: %{y:.3f}<extra></extra>",
            )
        )
        fig_tc.add_vline(
            x=thr,
            line_width=2,
            line_dash="solid",
            line_color=WARNING,
            annotation_text=f"Chosen ({thr:.2f})",
            annotation_position="top right",
            annotation_font_color=WARNING,
        )
        fig_tc.add_vline(
            x=0.50,
            line_width=1.5,
            line_dash="dash",
            line_color=MUTED,
            annotation_text="Default (0.50)",
            annotation_position="bottom right",
            annotation_font_color=MUTED,
        )
        fig_tc.update_xaxes(title="Classification threshold", range=[0.05, 0.95])
        fig_tc.update_yaxes(title="Score", tickformat=".0%", range=[0, 1.05])
        show_chart(r1b, fig_tc, "Precision / recall trade-off (validation set)", legend=True)

        # Row 2: Side-by-side labelled confusion matrices
        r2a, r2b = st.columns(2)
        r2a.plotly_chart(
            make_confusion_matrix_fig(art["cm"], f"Confusion matrix @ {thr:.2f} (tuned threshold)"),
            width="stretch",
            theme=None,
        )
        r2b.plotly_chart(
            make_confusion_matrix_fig(art["cm_default"], "Confusion matrix @ 0.50 (default threshold)"),
            width="stretch",
            theme=None,
        )

        # Row 3: ROC Curves + Feature importance
        r3a, r3b = st.columns(2)
        roc_colors = {"Random Forest": PRIMARY, "Decision Tree": "#60A5FA", "Logistic Regression": MUTED}
        fig_roc = go.Figure()
        for m_name, curve in art["roc_curves"].items():
            fig_roc.add_trace(
                go.Scatter(
                    x=curve["fpr"],
                    y=curve["tpr"],
                    mode="lines",
                    name=f"{m_name} ({curve['auc']:.3f})",
                    line=dict(color=roc_colors.get(m_name, PRIMARY), width=2.6 if m_name == best_name else 1.8),
                    hovertemplate=f"{m_name}<br>FPR: %{{x:.1%}}<br>TPR: %{{y:.1%}}<extra></extra>",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random baseline",
                line=dict(color=BORDER, width=1.5, dash="dash"),
                hoverinfo="skip",
            )
        )
        fig_roc.update_xaxes(title="False positive rate", tickformat=".0%", range=[0, 1])
        fig_roc.update_yaxes(title="True positive rate (recall)", tickformat=".0%", range=[0, 1.02])
        show_chart(r3a, fig_roc, "ROC curves (held-out test set)", height=380, legend=True)

        imp_df = art["feature_importance"].sort_values("Importance", ascending=True)
        fig_imp = go.Figure(
            go.Bar(
                x=imp_df["Importance"],
                y=imp_df["Feature"],
                orientation="h",
                marker_color=PRIMARY,
                text=[f"{v:.1%}" for v in imp_df["Importance"]],
                textposition="outside",
                textfont=dict(color=TEXT, size=11),
                hovertemplate="%{y}<br>Share of importance: %{x:.1%}<extra></extra>",
            )
        )
        fig_imp.update_xaxes(title="Relative importance (grouped by input)", tickformat=".0%", range=[0, float(imp_df["Importance"].max()) * 1.24])
        show_chart(r3b, fig_imp, f"Feature importance ({best_name})", height=380)

        # Comparison tables
        st.markdown('<div class="section-title">All models — baseline test metrics (threshold 0.50)</div>', unsafe_allow_html=True)
        st.dataframe(
            art["results"].sort_values("Val ROC-AUC", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={
                "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                "Precision": st.column_config.NumberColumn(format="%.4f"),
                "Recall": st.column_config.NumberColumn(format="%.4f"),
                "F1": st.column_config.NumberColumn(format="%.4f"),
                "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                "Val ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            },
        )

        st.markdown(f'<div class="section-title">{best_name} — default vs tuned threshold (held-out test set)</div>', unsafe_allow_html=True)
        thresh_cmp = pd.DataFrame(
            [
                {
                    "Setting": "Default (0.50)",
                    "Accuracy": m_def["accuracy"],
                    "Precision": m_def["precision"],
                    "Recall": m_def["recall"],
                    "F1": m_def["f1"],
                    "F2": m_def["f2"],
                    "Missed defaults (FN)": m_def["fn"],
                    "False alarms (FP)": m_def["fp"],
                    "Miss rate": m_def["miss_rate"],
                },
                {
                    "Setting": f"Tuned ({thr:.2f}, val max F2)",
                    "Accuracy": m_tun["accuracy"],
                    "Precision": m_tun["precision"],
                    "Recall": m_tun["recall"],
                    "F1": m_tun["f1"],
                    "F2": m_tun["f2"],
                    "Missed defaults (FN)": m_tun["fn"],
                    "False alarms (FP)": m_tun["fp"],
                    "Miss rate": m_tun["miss_rate"],
                },
            ]
        )
        st.dataframe(
            thresh_cmp,
            hide_index=True,
            width="stretch",
            column_config={
                "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                "Precision": st.column_config.NumberColumn(format="%.4f"),
                "Recall": st.column_config.NumberColumn(format="%.4f"),
                "F1": st.column_config.NumberColumn(format="%.4f"),
                "F2": st.column_config.NumberColumn(format="%.4f"),
                "Miss rate": st.column_config.NumberColumn(format="%.1%"),
            },
        )

    # -----------------------------------------------------------------------
    # PAGE 4: CHECK A BORROWER
    # -----------------------------------------------------------------------
    else:
        page_header(
            "Check a Borrower",
            "Estimate default probability for a single loan application using the trained model.",
        )

        # Initialize form defaults once
        for k, v in DEFAULT_FORM.items():
            if k not in st.session_state:
                st.session_state[k] = v

        def reset_form() -> None:
            for k, v in DEFAULT_FORM.items():
                st.session_state[k] = v
            st.session_state.pop("borrower_result", None)

        bands = art["risk_bands"]
        low_max = float(bands["low_max"])
        high_min = float(bands["high_min"])

        g1, g2, g3 = st.columns(3)
        with g1:
            with st.container(border=True):
                st.markdown('<div class="group-heading">Borrower profile</div>', unsafe_allow_html=True)
                age = st.number_input("Age (years)", min_value=18, max_value=100, step=1, key="form_age")
                income = st.number_input("Yearly income ($)", min_value=0, max_value=5_000_000, step=1000, key="form_income")
                home = st.selectbox(
                    "Home ownership",
                    sorted(df["person_home_ownership"].unique().tolist()),
                    format_func=lambda v: OWNERSHIP_LABELS.get(v, v),
                    key="form_home",
                )
                emp_len = st.number_input("Years employed", min_value=0, max_value=60, step=1, key="form_emp")

        with g2:
            with st.container(border=True):
                st.markdown('<div class="group-heading">Loan details</div>', unsafe_allow_html=True)
                intent = st.selectbox(
                    "Loan purpose",
                    sorted(df["loan_intent"].unique().tolist()),
                    format_func=lambda v: INTENT_LABELS.get(v, v),
                    key="form_intent",
                )
                grade = st.selectbox("Loan grade (lender-assigned)", list("ABCDEFG"), key="form_grade")
                amount = st.number_input("Loan amount ($)", min_value=0, max_value=100_000, step=500, key="form_amount")
                int_rate = st.number_input("Interest rate (%) (lender-assigned)", min_value=5.0, max_value=25.0, step=0.25, key="form_rate")

        with g3:
            with st.container(border=True):
                st.markdown('<div class="group-heading">Credit history</div>', unsafe_allow_html=True)
                prev_def = st.selectbox(
                    "Previous default on file",
                    ["N", "Y"],
                    format_func=lambda v: "No" if v == "N" else "Yes",
                    key="form_prev_default",
                )
                cred_hist = st.number_input("Credit history length (years)", min_value=0, max_value=60, step=1, key="form_cred_hist")
                ratio_preview = (amount / income) if income > 0 else 0.0
                st.metric("Calculated loan / income ratio", f"{ratio_preview:.1%}")
                st.caption(f"Risk bands: Low < {low_max:.0%} · Medium {low_max:.0%}–{high_min:.0%} · High ≥ {high_min:.0%}")

        btn_col1, btn_col2, _ = st.columns([1.2, 1.0, 3.8])
        check_clicked = btn_col1.button(":material/analytics: Check risk", type="primary", width="stretch")
        btn_col2.button(":material/restart_alt: Reset form", on_click=reset_form, width="stretch")

        if check_clicked:
            errors = []
            if income <= 0:
                errors.append("Yearly income must be greater than $0.")
            elif income < 1000:
                errors.append("Yearly income must be at least $1,000.")
            if amount <= 0:
                errors.append("Loan amount must be greater than $0.")
            elif amount < 500:
                errors.append("Loan amount must be at least $500.")
            max_work_years = max(0, age - 14)
            if emp_len > max_work_years:
                errors.append(f"Years employed ({emp_len}) cannot exceed age minus 14 ({max_work_years} years for age {age}).")
            if cred_hist > max_work_years:
                errors.append(f"Credit history length ({cred_hist}) cannot exceed age minus 14 ({max_work_years} years for age {age}).")

            if errors:
                st.session_state.pop("borrower_result", None)
                for err in errors:
                    st.error(err)
            else:
                ratio = amount / income
                row = {
                    "person_age": int(age),
                    "person_income": int(income),
                    "person_home_ownership": home,
                    "person_emp_length": float(emp_len),
                    "loan_intent": intent,
                    "loan_grade": grade,
                    "loan_amnt": int(amount),
                    "loan_int_rate": float(int_rate),
                    "loan_percent_income": float(ratio),
                    "cb_person_default_on_file": prev_def,
                    "cb_person_cred_hist_length": int(cred_hist),
                }
                prob = float(art["model"].predict_proba(pd.DataFrame([row]))[0, 1])
                st.session_state["borrower_result"] = {
                    "prob": prob,
                    "ratio": ratio,
                    "grade": grade,
                    "rate": int_rate,
                }

        result = st.session_state.get("borrower_result")
        if result:
            prob = result["prob"]
            if prob >= high_min:
                band = "High"
                badge_cls = "risk-high"
                band_color = DANGER
                summary = f"Probability is at or above the {high_min:.0%} alert threshold — flagged for closer review."
            elif prob >= low_max:
                band = "Medium"
                badge_cls = "risk-medium"
                band_color = WARNING
                summary = f"Probability falls between {low_max:.0%} and {high_min:.0%} — moderate risk profile."
            else:
                band = "Low"
                badge_cls = "risk-low"
                band_color = SUCCESS
                summary = f"Probability is below {low_max:.0%} — low predicted default risk."

            b_stat = art["band_stats"][band]
            res_left, res_right = st.columns([1.15, 1.35])
            with res_left:
                st.markdown(
                    f'<div class="risk-panel">'
                    f'<span class="risk-badge {badge_cls}">{band} risk</span>'
                    f'<div style="font-size:2.4rem;font-weight:700;color:{band_color};line-height:1.1;margin:4px 0 10px">'
                    f'{prob:.1%} default probability</div>'
                    f'<div style="font-size:0.94rem;color:{TEXT};margin-bottom:12px">{summary}</div>'
                    f'<div style="font-size:0.84rem;color:{MUTED};line-height:1.55">'
                    f'<strong>Context from held-out test set:</strong> Loans placed in the '
                    f'<strong>{band} risk</strong> band represented <strong>{b_stat["share"]:.1%}</strong> of test loans '
                    f'and had an actual default rate of <strong>{b_stat["default_rate"]:.1%}</strong>.<br>'
                    f'<strong>Inputs scored:</strong> Loan / income {result["ratio"]:.1%} · '
                    f'Grade {result["grade"]} · Interest rate {result["rate"]:.2f}%'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                if result["ratio"] > 0.85:
                    st.warning("This loan-to-income ratio exceeds the training dataset maximum (~83%); treat the estimate with extra caution.")

            with res_right:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob * 100,
                        number={"suffix": "%", "valueformat": ".1f", "font": {"color": TEXT, "size": 38}},
                        title={"text": "Estimated default probability", "font": {"color": MUTED, "size": 14}},
                        gauge={
                            "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": MUTED, "tickfont": {"color": MUTED}},
                            "bar": {"color": band_color, "thickness": 0.28},
                            "bgcolor": CARD_ALT,
                            "borderwidth": 1,
                            "bordercolor": BORDER,
                            "steps": [
                                {"range": [0, low_max * 100], "color": "rgba(34, 197, 94, 0.22)"},
                                {"range": [low_max * 100, high_min * 100], "color": "rgba(245, 158, 11, 0.24)"},
                                {"range": [high_min * 100, 100], "color": "rgba(239, 68, 68, 0.22)"},
                            ],
                            "threshold": {
                                "line": {"color": TEXT, "width": 3},
                                "thickness": 0.82,
                                "value": high_min * 100,
                            },
                        },
                    )
                )
                show_chart(res_right, fig_gauge, f"Risk gauge (alert line at {high_min:.0%})", height=285)

        st.markdown(
            f'<div class="warn-banner">'
            f'<strong>Educational demo only:</strong> Nova Bank Credit Risk is a machine-learning demonstration '
            f'built on historical public data. Its output is <strong>not</strong> a real lending, underwriting, or credit approval decision.<br>'
            f'<strong>Note on lender-set fields:</strong> <strong>Loan grade</strong> (A–G) and <strong>interest rate</strong> (%) '
            f'are set by the lender during underwriting rather than chosen by the borrower, and they strongly affect the model\'s prediction '
            f'(together they account for a major share of the model\'s feature importance).'
            f"</div>",
            unsafe_allow_html=True,
        )
