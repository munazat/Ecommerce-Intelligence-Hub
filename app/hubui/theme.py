"""One visual system for every page: colours by role, a Plotly template and KPI cards.

Colour follows the job it does. Segments take categorical slots in a fixed order (an entity
keeps its colour whatever the filters), magnitude uses one blue ramp, and risk bands use the
reserved status colours and always carry a text label, so nothing is encoded by colour alone.
"""

from __future__ import annotations

import html
import math

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INK = "#14213d"
INK_SECONDARY = "#5b6475"
GRID = "#e8ebf0"
SURFACE = "#ffffff"
ACCENT = "#2a9d8f"

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STATUS = {"low": "#0aac23", "medium": "#fbb315", "high": "#dc3c3d"}
STATUS_ICON = {"low": "●", "medium": "▲", "high": "■"}

SEGMENT_ORDER = [
    "Champions",
    "Cooling mid value",
    "New / one-time",
    "Lapsed low value",
    "Returns-heavy accounts",
]
SEGMENT_COLORS = dict(zip(SEGMENT_ORDER, CATEGORICAL, strict=False))

pio.templates["hub"] = go.layout.Template(
    layout=go.Layout(
        font={"family": "Inter, Segoe UI, system-ui, sans-serif", "color": INK, "size": 13},
        colorway=CATEGORICAL,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin={"l": 10, "r": 10, "t": 78, "b": 10},
        title={
            "font": {"size": 15, "color": INK},
            "x": 0,
            "xanchor": "left",
            "xref": "paper",
            "y": 0.985,
            "yref": "container",
            "yanchor": "top",
        },
        xaxis={"gridcolor": GRID, "linecolor": "#c9ced6", "zeroline": False, "ticks": ""},
        yaxis={"gridcolor": GRID, "linecolor": "#c9ced6", "zeroline": False, "ticks": ""},
        hoverlabel={"bgcolor": INK, "font": {"color": "#ffffff"}, "bordercolor": INK},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "title": None},
        hovermode="x unified",
        bargap=0.25,
    )
)
pio.templates.default = "plotly_white+hub"

CSS = """
<style>
  .block-container {padding-top: 3.2rem; max-width: 1280px;}
  h1, h2, h3 {letter-spacing: -0.01em; color: #14213d;}
  .hub-eyebrow {text-transform: uppercase; letter-spacing: .12em; font-size: .72rem;
                color: #2a9d8f; font-weight: 700; margin-bottom: -.4rem;}
  .hub-kpi {border: 1px solid #e8ebf0; border-top: 3px solid #2a9d8f; border-radius: 10px;
            padding: .85rem 1rem .75rem; background: #ffffff; height: 100%;}
  .hub-kpi .label {font-size: .74rem; text-transform: uppercase; letter-spacing: .06em;
                   color: #5b6475;}
  .hub-kpi .value {font-size: 1.65rem; font-weight: 700; color: #14213d; line-height: 1.25;}
  .hub-kpi .note {font-size: .8rem; color: #5b6475;}
  .hub-kpi .up {color: #006c10; font-weight: 600;}
  .hub-kpi .down {color: #b42324; font-weight: 600;}
  .hub-callout {border-left: 3px solid #2a9d8f; background: #f3f8f7; padding: .7rem 1rem;
                border-radius: 0 8px 8px 0; margin: .4rem 0 1rem; color: #14213d;}
  .hub-badge {display: inline-block; padding: .1rem .55rem; border-radius: 999px;
              font-size: .78rem; font-weight: 600; border: 1px solid currentColor;}
  [data-testid="stSidebar"] {background: #f6f7f9;}
</style>
"""


def apply() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow: str, title: str, lede: str | None = None) -> None:
    st.markdown(f'<div class="hub-eyebrow">{html.escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    if lede:
        st.caption(lede)


def kpi(label: str, value: str, note: str = "", delta: float | None = None) -> str:
    delta_html = ""
    if delta is not None and not math.isnan(delta):
        cls = "up" if delta >= 0 else "down"
        arrow = "▲" if delta >= 0 else "▼"
        delta_html = f'<span class="{cls}">{arrow} {abs(delta):.1%}</span> '
    return (
        f'<div class="hub-kpi"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div>'
        f'<div class="note">{delta_html}{html.escape(note)}</div></div>'
    )


def kpi_row(cards: list[str]) -> None:
    for column, card in zip(st.columns(len(cards)), cards, strict=True):
        column.markdown(card, unsafe_allow_html=True)


def callout(text: str) -> None:
    st.markdown(f'<div class="hub-callout">{text}</div>', unsafe_allow_html=True)


def badge(band: str) -> str:
    color = STATUS.get(band, INK_SECONDARY)
    icon = STATUS_ICON.get(band, "")
    return f'<span class="hub-badge" style="color:{color}">{icon} {html.escape(band)} risk</span>'


def gbp(value: float, *, pence: bool = False) -> str:
    """Pounds with the sign before the symbol (-£1.2k, never £-1.2k)."""
    sign, size = ("-" if value < 0 else ""), abs(value)
    if size >= 1e6:
        return f"{sign}£{size / 1e6:,.2f}m"
    if size >= 1e4:
        return f"{sign}£{size / 1e3:,.0f}k"
    return f"{sign}£{size:,.2f}" if pence else f"{sign}£{size:,.0f}"
