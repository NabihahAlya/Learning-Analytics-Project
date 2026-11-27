"""Komponen grafik Plotly bertema terang (light theme) untuk aplikasi.

Warna diambil dari panduan desain proyek. Pasangan hijau #16A34A / merah #DC2626
tidak dapat dibedakan oleh penderita buta warna merah-hijau (deuteranopia) bila
diletakkan bersebelahan, sehingga pada grafik kategori "berisiko" memakai merah
yang lebih gelap (#991B1B). Palet hasil akhir pada grafik ini lolos uji
separasi CVD; #16A34A / #DC2626 tetap dipakai pada banner dan kartu status
(selalu disertai label teks).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- token warna ---------------------------------------------------------------
PRIMARY = "#2B59C3"
TEXT = "#1E293B"
TEXT_SECONDARY = "#475569"
SURFACE = "#FFFFFF"
SURFACE_2 = "#F4F6FA"
GRID = "#E2E8F0"
AXIS = "#CBD5E1"

FAIR = "#16A34A"
UNFAIR = "#DC2626"
PRIVILEGED = "#2563EB"
UNPRIVILEGED = "#F59E0B"
TRAIN = "#2B59C3"
TEST = "#0D9488"

# urutan segmen menentukan pasangan bersebelahan yang sudah divalidasi
OUTCOME_COLORS = {
    "binary": {"Pass/Distinction (Lulus)": FAIR, "Fail/Withdrawn (Berisiko)": "#991B1B"},
    "multiclass": {"Distinction": "#0369A1", "Pass": FAIR, "Fail": "#EA580C", "Withdrawn": "#991B1B"},
}
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
SEQUENTIAL = [[0.0, "#F4F6FA"], [0.25, "#B7D3F6"], [0.5, "#6DA7EC"], [0.75, "#2A78D6"], [1.0, "#184F95"]]
DIVERGING = [[0.0, "#184F95"], [0.25, "#6DA7EC"], [0.5, "#F1F5F9"], [0.75, "#F08A8A"], [1.0, "#991B1B"]]
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


_AXIS = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True,
             tickfont=dict(color=TEXT_SECONDARY),
             title=dict(standoff=10, font=dict(color=TEXT_SECONDARY, size=12)))
# template dibuat & divalidasi sekali saja (jauh lebih cepat daripada update_layout per grafik)
TEMPLATE = go.layout.Template(layout=dict(
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    font=dict(family=FONT, color=TEXT, size=13),
    title=dict(x=0, xanchor="left", font=dict(size=15, color=TEXT)),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                font=dict(color=TEXT_SECONDARY, size=12)),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=TEXT, family=FONT)),
    bargap=0.3, barcornerradius=4, xaxis=_AXIS, yaxis=_AXIS,
))


def _style(fig: go.Figure, height: int, *, legend: bool = True, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template=TEMPLATE, height=height, showlegend=legend,
        margin=dict(l=8, r=8, t=56 if title else (36 if legend else 12), b=8),
    )
    if title:
        fig.update_layout(title_text=title)
    return fig


# --- Tab 2: EDA ----------------------------------------------------------------
def outcome_by_group(groups: pd.Series, outcome: pd.Series, order: list[str],
                     outcome_order: list[str], mode: str, attr: str) -> go.Figure:
    """Stacked bar 100%: komposisi hasil akhir per kelompok demografi."""
    ct = pd.crosstab(groups, outcome).reindex(index=order, columns=outcome_order, fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0)
    colors = OUTCOME_COLORS[mode]
    fig = go.Figure()
    for cls in outcome_order:
        vals = pct[cls].values
        fig.add_bar(
            y=order, x=vals, name=cls, orientation="h",
            marker=dict(color=colors[cls], line=dict(color=SURFACE, width=2)),
            text=[f"{v:.0%}" if v >= 0.07 else "" for v in vals],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=12),
            customdata=np.stack([ct[cls].values, ct.sum(axis=1).values], axis=1),
            hovertemplate=f"<b>%{{y}}</b><br>{cls}: %{{x:.1%}} (%{{customdata[0]:,}} dari %{{customdata[1]:,}})<extra></extra>",
        )
    # legenda mengikuti urutan segmen dari kiri ke kanan
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_xaxes(tickformat=".0%", range=[0, 1], title="Proporsi mahasiswa")
    fig.update_yaxes(autorange="reversed", title=attr, gridcolor="rgba(0,0,0,0)")
    return _style(fig, 90 + 38 * len(order))


def numeric_by_outcome(values: pd.Series, outcome: pd.Series, outcome_order: list[str],
                       mode: str, feature: str, log1p: bool) -> go.Figure:
    colors = OUTCOME_COLORS[mode]
    y = np.log1p(values.clip(lower=0)) if log1p else values
    fig = go.Figure()
    for cls in outcome_order:
        m = (outcome == cls).values
        fig.add_box(y=y[m], name=cls, marker_color=colors[cls], line=dict(width=1.5),
                    fillcolor="rgba(0,0,0,0)", boxpoints=False,
                    hovertemplate=f"{cls}<extra></extra>")
    fig.update_yaxes(title=f"log(1 + {feature})" if log1p else feature)
    return _style(fig, 400, legend=False)


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, zmid=0,
        colorscale=DIVERGING, texttemplate="%{z:.2f}", textfont=dict(size=11),
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>", xgap=2, ygap=2,
        colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=TEXT_SECONDARY)),
    ))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(tickangle=-30, gridcolor="rgba(0,0,0,0)")
    return _style(fig, 400, legend=False)


# --- Tab 3: Preprocessing ------------------------------------------------------
def train_test_proportions(train: pd.Series, test: pd.Series, order: list[str],
                           x_title: str) -> go.Figure:
    """Grafik batang berdampingan: proporsi tiap kategori di data latih vs uji."""
    fig = go.Figure()
    for name, s, color in (("Data Latih (Train)", train, TRAIN), ("Data Uji (Test)", test, TEST)):
        counts = s.value_counts().reindex(order, fill_value=0)
        prop = counts / max(counts.sum(), 1)
        fig.add_bar(x=order, y=prop.values, name=name, marker_color=color,
                    customdata=counts.values,
                    hovertemplate=f"<b>%{{x}}</b><br>{name}: %{{y:.1%}} (n=%{{customdata:,}})<extra></extra>")
    fig.update_layout(barmode="group", bargroupgap=0.08)
    fig.update_yaxes(tickformat=".0%", title="Proporsi", rangemode="tozero")
    fig.update_xaxes(title=x_title, type="category", gridcolor="rgba(0,0,0,0)")
    return _style(fig, 360)


# --- Tab 4/5: Modeling & evaluasi ----------------------------------------------
def tradeoff_scatter(table: pd.DataFrame, perf_metric: str, threshold: float) -> go.Figure:
    """Trade-off performa vs disparitas (DPD) antar model."""
    x = table["DPD"].astype(float)
    xmax = max(float(np.nanmax(x)) if len(x) else 0, threshold) * 1.25 + 0.01
    fig = go.Figure()
    fig.add_vrect(x0=threshold, x1=xmax, fillcolor=UNFAIR, opacity=0.06, line_width=0)
    fig.add_vline(x=threshold, line=dict(color=UNFAIR, width=1.5),
                  annotation_text=f"Ambang {threshold:.2f}", annotation_position="top left",
                  annotation_font=dict(color=TEXT_SECONDARY, size=11))
    fig.add_scatter(
        x=x, y=table[perf_metric], mode="markers+text", text=table.index,
        textposition="top center", textfont=dict(color=TEXT, size=12),
        marker=dict(size=12, color=PRIMARY, line=dict(color=SURFACE, width=2)),
        hovertemplate="<b>%{text}</b><br>DPD = %{x:.3f}<br>" + perf_metric + " = %{y:.3f}<extra></extra>",
    )
    y = table[perf_metric].astype(float)
    pad = max(float(np.nanmax(y) - np.nanmin(y)) * 0.25, 0.02) if y.notna().any() else 0.05
    fig.update_xaxes(title="Demographic Parity Difference (lebih kecil = lebih adil)", range=[0, xmax])
    fig.update_yaxes(title=f"{perf_metric} (lebih besar = lebih baik)",
                     range=[float(np.nanmin(y)) - pad, float(np.nanmax(y)) + pad] if y.notna().any() else None)
    return _style(fig, 380, legend=False)


def subgroup_rates(by_group: pd.DataFrame, reference: str) -> go.Figure:
    metrics = ["Selection Rate", "TPR", "FPR"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=metrics, shared_yaxes=True,
                        horizontal_spacing=0.04)
    groups = list(by_group.index.astype(str))
    colors = [PRIVILEGED if g == reference else UNPRIVILEGED for g in groups]
    for i, m in enumerate(metrics, start=1):
        fig.add_bar(x=groups, y=by_group[m].values, marker_color=colors, showlegend=False,
                    customdata=by_group["n"].values,
                    hovertemplate=f"<b>%{{x}}</b><br>{m} = %{{y:.3f}}<br>n = %{{customdata:,}}<extra></extra>",
                    row=1, col=i)
    # legenda manual: identitas kelompok tidak hanya lewat warna
    fig.add_bar(x=[None], y=[None], marker_color=PRIVILEGED, name=f"Privileged (referensi: {reference})")
    fig.add_bar(x=[None], y=[None], marker_color=UNPRIVILEGED, name="Unprivileged (pembanding)")
    fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    fig.update_xaxes(type="category", tickangle=-35, gridcolor="rgba(0,0,0,0)")
    fig.update_annotations(font=dict(size=13, color=TEXT))
    _style(fig, 400)
    fig.update_layout(margin=dict(t=70), legend=dict(y=1.12))
    return fig


def confusion_heatmap(cm: np.ndarray, labels: list[str], title: str) -> go.Figure:
    row_sum = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
    text = [[f"{cm[i, j]:,}<br>{pct[i, j]:.0%}" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
    fig = go.Figure(go.Heatmap(
        z=pct, x=labels, y=labels, zmin=0, zmax=1, colorscale=SEQUENTIAL, showscale=False,
        text=text, texttemplate="%{text}", xgap=2, ygap=2,
        textfont=dict(size=11),
        hovertemplate="Aktual %{y} → Prediksi %{x}<br>%{text}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="Aktual", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title="Prediksi", gridcolor="rgba(0,0,0,0)")
    _style(fig, 300 if len(labels) <= 2 else 340, legend=False, title=title)
    fig.update_layout(margin=dict(t=44))
    return fig


def feature_importance(imp: pd.DataFrame, top: int = 15) -> go.Figure:
    d = imp.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["Importance"], y=d["Fitur"], orientation="h", marker_color=PRIMARY,
        error_x=dict(type="data", array=d["Std"], color=TEXT_SECONDARY, thickness=1, width=3),
        hovertemplate="<b>%{y}</b><br>Penurunan balanced accuracy: %{x:.4f}<extra></extra>",
    ))
    fig.update_xaxes(title="Penurunan balanced accuracy saat fitur diacak")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _style(fig, 80 + 28 * len(d), legend=False)
