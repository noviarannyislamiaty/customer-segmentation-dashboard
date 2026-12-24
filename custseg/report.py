"""Output layer: interactive Plotly dashboard, Excel action plan, PNGs, JSON/CSV."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from . import BRAND  # noqa: E402
from .actions import action_for  # noqa: E402
from .config import GRID, PALETTE, SEQ_BLUES, SNAPSHOT, TEXT, TEXT_2  # noqa: E402
from .labeling import order_key  # noqa: E402
from .pipeline import SegmentationResult  # noqa: E402

SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "cross", "star", "pentagon"]
MPL_MARKERS = ["o", "s", "D", "^", "X", "P", "*", "p"]
NEUTRAL = "#b3b3b3"


def segment_colors(segments: list[str]) -> dict[str, str]:
    """Fixed color per segment (follows the segment, never its rank in a chart)."""
    return {s: PALETTE[order_key(s) % len(PALETTE)] for s in segments}


def action_plan(res: SegmentationResult) -> pd.DataFrame:
    """One action-plan row per segment, enriched with its KPIs."""
    rows = []
    for seg, k in res.segments.iterrows():
        a = action_for(str(seg))
        rows.append({
            "segment": seg, "priority": a["priority"], "customers": int(k["customers"]),
            "revenue_share_pct": round(100 * k["revenue_share"], 1),
            "avg_clv_usd": round(k["avg_clv"], 0), "avg_churn_risk": round(k["avg_churn_risk"], 2),
            "objective": a["objective"], "tactics": a["tactics"], "channel": a["channel"],
            "offer": a["offer"], "kpi_to_watch": a["kpi_to_watch"],
        })
    return pd.DataFrame(rows)


def kpi_tiles(res: SegmentationResult) -> list[tuple[str, str, str]]:
    """(label, value, sub-caption) for the headline tiles."""
    m, seg = res.metrics, res.segments
    at_risk_rev = float(seg.loc[[s for s in seg.index if str(s).startswith("At Risk")], "revenue"].sum())
    top = seg["revenue_share"].idxmax()
    return [
        ("Customers", f"{m['n_customers']:,}", f"{m['n_transactions_used']:,} orders analysed"),
        ("Revenue (to snapshot)", f"${m['total_revenue'] / 1e6:.2f}M", f"{top}: {seg.loc[top, 'revenue_share']:.0%} of it"),
        ("Segments (k)", f"{m['chosen_k']}", f"silhouette {m['best_silhouette']:.3f}, elbow k={m['elbow_k']}"),
        ("Avg CLV estimate", f"${res.customers['clv'].mean():,.0f}", "gross margin, 10% discount rate"),
        ("At Risk lifetime revenue", f"${at_risk_rev / 1e3:,.0f}K", "high-value customers now lapsing"),
        ("Churn-risk AUC", f"{m['churn_risk_auc_holdout']:.3f}", "vs. real next-90-day behavior"),
    ]


# --------------------------------------------------------------------------- Plotly
def _layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0.01),
        height=height, margin=dict(l=60, r=20, t=50, b=50),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=TEXT, size=12),
        hoverlabel=dict(bgcolor="white", font_color=TEXT),
        legend=dict(orientation="h", y=-0.18, x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont_color=TEXT_2)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT_2)
    return fig


def fig_scatter(res: SegmentationResult) -> go.Figure:
    """Recency vs. monetary, one trace per segment (color + marker shape)."""
    c = res.customers
    colors = segment_colors(list(res.segments.index))
    fig = go.Figure()
    for i, seg in enumerate(res.segments.index):
        d = c[c["segment"] == seg]
        fig.add_trace(go.Scattergl(
            x=d["recency_days"], y=d["monetary"], mode="markers", name=str(seg),
            marker=dict(color=colors[seg], size=8, opacity=0.65, symbol=SYMBOLS[i % len(SYMBOLS)],
                        line=dict(color="white", width=1)),
            customdata=np.stack([d.index, d["frequency"], d["clv"], d["churn_risk"]], axis=1),
            hovertemplate=("<b>%{customdata[0]}</b> · " + str(seg) + "<br>Recency %{x} days"
                           "<br>Spend $%{y:,.0f} · %{customdata[1]} orders"
                           "<br>CLV $%{customdata[2]:,.0f} · churn risk %{customdata[3]:.2f}<extra></extra>"),
        ))
    fig.update_yaxes(type="log", title="Lifetime spend (USD, log)")
    fig.update_xaxes(title="Days since last order")
    return _layout(fig, "Customers by recency and spend", 460)


def fig_revenue(res: SegmentationResult) -> go.Figure:
    """Customer share vs. revenue share per segment (same unit, one axis)."""
    s = res.segments
    names = [str(x) for x in s.index]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=100 * s["customer_share"], orientation="h", name="Share of customers",
                         marker_color=NEUTRAL, hovertemplate="%{y}: %{x:.1f}% of customers<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=100 * s["revenue_share"], orientation="h", name="Share of revenue",
                         marker_color=PALETTE[0], text=[f"{v:.0%}" for v in s["revenue_share"]],
                         textposition="outside", textfont_color=TEXT,
                         customdata=s["revenue"],
                         hovertemplate="%{y}: %{x:.1f}% of revenue ($%{customdata:,.0f})<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title="% of total", showgrid=True, gridcolor=GRID)
    return _layout(fig, "Revenue concentration by segment", 460)


def fig_cohort(res: SegmentationResult) -> go.Figure:
    """Monthly cohort retention heatmap (sequential blue)."""
    r = res.cohorts.drop(columns="cohort_size")
    z = (100 * r).round(1)
    fig = go.Figure(go.Heatmap(
        z=z.values, x=[f"M{c}" for c in r.columns], y=list(r.index),
        colorscale=[[i / (len(SEQ_BLUES) - 1), c] for i, c in enumerate(SEQ_BLUES)], zmin=0, zmax=100,
        xgap=2, ygap=2, colorbar=dict(title="% active", thickness=12),
        customdata=np.repeat(res.cohorts[["cohort_size"]].values, r.shape[1], axis=1),
        hovertemplate="Cohort %{y} · %{x}<br>%{z:.1f}% active (cohort of %{customdata})<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="First-order month", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title="Months since first order")
    return _layout(fig, "Cohort retention (share of cohort ordering each month)", 560)


def fig_kselect(res: SegmentationResult) -> go.Figure:
    """Silhouette and elbow side by side (two panels, never a dual axis)."""
    sel = res.selection
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Silhouette score (higher is better)",
                                                        "Inertia / elbow (lower is tighter)"))
    fig.add_trace(go.Scatter(x=sel.ks, y=sel.silhouette, mode="lines+markers", name="Silhouette",
                             line=dict(color=PALETTE[0], width=2), marker=dict(size=9),
                             hovertemplate="k=%{x}: %{y:.3f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=sel.ks, y=sel.inertia, mode="lines+markers", name="Inertia",
                             line=dict(color=PALETTE[0], width=2), marker=dict(size=9),
                             hovertemplate="k=%{x}: %{y:,.0f}<extra></extra>"), 1, 2)
    fig.add_vline(x=sel.best_k, line_dash="dot", line_color=TEXT_2, row=1, col=1)
    fig.add_vline(x=sel.elbow_k, line_dash="dot", line_color=TEXT_2, row=1, col=2)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="k", dtick=1)
    return _layout(fig, f"Choosing k: silhouette picks k={sel.best_k}, elbow at k={sel.elbow_k}", 360)


def _table_html(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def segment_table(res: SegmentationResult) -> pd.DataFrame:
    """Human-readable segment KPI table."""
    s = res.segments
    return pd.DataFrame({
        "Segment": s.index,
        "Customers": s["customers"].map("{:,}".format),
        "Customer share": s["customer_share"].map("{:.1%}".format),
        "Revenue share": s["revenue_share"].map("{:.1%}".format),
        "Last-90d revenue share": s["revenue_90d_share"].map("{:.1%}".format),
        "Avg recency (days)": s["avg_recency_days"].map("{:.0f}".format),
        "Avg orders": s["avg_orders"].map("{:.1f}".format),
        "AOV ($)": s["avg_order_value"].map("{:.2f}".format),
        "Avg CLV ($)": s["avg_clv"].map("{:,.0f}".format),
        "Avg churn risk": s["avg_churn_risk"].map("{:.2f}".format),
        "Observed 90d churn": s["observed_holdout_churn"].map("{:.1%}".format),
    })


def write_dashboard(res: SegmentationResult, path: Path) -> Path:
    """Write a single self-contained HTML file (plotly.js inlined, no network needed)."""
    figs = [fig_scatter(res), fig_revenue(res), fig_cohort(res), fig_kselect(res)]
    divs = [f.to_html(full_html=False, include_plotlyjs=(i == 0), config={"displaylogo": False})
            for i, f in enumerate(figs)]
    tiles = "".join(f'<div class="tile"><div class="lbl">{html.escape(a)}</div><div class="val">{html.escape(b)}</div>'
                    f'<div class="sub">{html.escape(c)}</div></div>' for a, b, c in kpi_tiles(res))
    plan = action_plan(res)[["segment", "priority", "objective", "tactics", "channel", "offer", "kpi_to_watch"]]
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Customer Segmentation · {html.escape(BRAND)}</title>
<style>
body{{margin:0;background:#f6f7f9;font-family:Inter,'Segoe UI',Arial,sans-serif;color:{TEXT}}}
header{{background:#ffffff;border-bottom:1px solid {GRID};padding:18px 28px}}
header h1{{margin:0;font-size:22px}} header p{{margin:4px 0 0;color:{TEXT_2};font-size:13px}}
main{{padding:20px 28px;max-width:1500px;margin:auto}}
.tiles{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:16px}}
.tile{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:14px 16px}}
.lbl{{font-size:12px;color:{TEXT_2};text-transform:uppercase;letter-spacing:.04em}}
.val{{font-size:28px;font-weight:650;margin:6px 0 4px}} .sub{{font-size:12px;color:{TEXT_2}}}
.row{{display:grid;grid-template-columns:3fr 2fr;gap:16px;margin-bottom:16px}}
.card{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:8px;margin-bottom:16px;overflow-x:auto}}
.card h2{{font-size:15px;margin:8px 10px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid {GRID};vertical-align:top}}
th{{color:{TEXT_2};font-weight:600;background:#fafafa}}
footer{{color:{TEXT_2};font-size:12px;padding:0 28px 24px;max-width:1500px;margin:auto}}
@media(max-width:1000px){{.tiles{{grid-template-columns:repeat(2,1fr)}}.row{{grid-template-columns:1fr}}}}
</style></head><body>
<header><h1>Customer Segmentation Dashboard</h1>
<p>{html.escape(BRAND)} · synthetic data · snapshot {SNAPSHOT.date()} · RFM + behavioral KMeans</p></header>
<main>
<div class="tiles">{tiles}</div>
<div class="row"><div class="card">{divs[0]}</div><div class="card">{divs[1]}</div></div>
<div class="row"><div class="card">{divs[2]}</div><div class="card">{divs[3]}
<h2>Segment KPIs</h2>{_table_html(segment_table(res))}</div></div>
<div class="card"><h2>Action plan per segment</h2>{_table_html(plan)}</div>
</main>
<footer>All customers, orders and the brand are fictional and generated with a fixed seed.
CLV and churn risk are transparent heuristics; churn risk is checked against the following 90 days.</footer>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- Excel
def write_excel(res: SegmentationResult, path: Path) -> Path:
    """Excel workbook: Action Plan, Segment KPIs, k Selection, Customers."""
    from openpyxl.styles import Alignment, Font, PatternFill

    sel = res.selection
    ksel = pd.DataFrame({"k": sel.ks, "silhouette": sel.silhouette, "inertia": sel.inertia})
    ksel["chosen"] = ksel["k"] == sel.best_k
    seg = res.segments.reset_index().rename(columns={"index": "segment"})
    cols = ["segment", "cluster", "recency_days", "frequency", "monetary", "avg_order_value", "tenure_days",
            "orders_per_month", "overdue_ratio", "discount_rate", "R", "F", "M", "T", "churn_risk", "clv"]
    cust = res.customers[cols].reset_index()
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        sheets = {"Action Plan": action_plan(res), "Segment KPIs": seg.round(4),
                  "k Selection": ksel.round(4), "Customers": cust.round(4)}
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="257DE0")
            for col in ws.columns:
                width = min(60, max(len(str(c.value or "")) for c in col) + 2)
                ws.column_dimensions[col[0].column_letter].width = width
                if width >= 40:
                    for c in col[1:]:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "A2"
    return path


# --------------------------------------------------------------------------- PNGs
def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.title.set_color(TEXT)


def write_dashboard_png(res: SegmentationResult, path: Path) -> Path:
    """Static, screenshot-style rendering of the dashboard with matplotlib."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    colors = segment_colors(list(res.segments.index))
    fig = plt.figure(figsize=(18, 11.5), facecolor="#f6f7f9")
    fig.text(0.02, 0.965, "Customer Segmentation Dashboard", fontsize=20, weight="bold", color=TEXT)
    fig.text(0.02, 0.94, f"{BRAND} · synthetic data · snapshot {SNAPSHOT.date()} · RFM + behavioral KMeans",
             fontsize=11, color=TEXT_2)
    tiles = kpi_tiles(res)
    w = 0.96 / len(tiles)
    for i, (lbl, val, sub) in enumerate(tiles):
        ax = fig.add_axes([0.02 + i * w, 0.805, w - 0.01, 0.115])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("white")
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.text(0.07, 0.78, lbl.upper(), fontsize=9, color=TEXT_2, transform=ax.transAxes)
        ax.text(0.07, 0.40, val, fontsize=22, weight="bold", color=TEXT, transform=ax.transAxes)
        ax.text(0.07, 0.12, sub, fontsize=8.5, color=TEXT_2, transform=ax.transAxes)

    # Scatter
    ax = fig.add_axes([0.05, 0.43, 0.52, 0.33])
    c = res.customers
    for i, seg in enumerate(res.segments.index):
        d = c[c["segment"] == seg]
        ax.scatter(d["recency_days"], d["monetary"], s=16, alpha=0.6, color=colors[seg],
                   marker=MPL_MARKERS[i % len(MPL_MARKERS)], edgecolors="white", linewidths=0.4, label=str(seg))
    ax.set_yscale("log"); ax.set_xlabel("Days since last order", color=TEXT_2)
    ax.set_ylabel("Lifetime spend (USD, log)", color=TEXT_2)
    ax.set_title("Customers by recency and spend", loc="left", fontsize=12, weight="bold")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower left", markerscale=1.6)
    ax.grid(axis="y", color=GRID, linewidth=0.7); _style(ax)

    # Revenue concentration
    ax = fig.add_axes([0.70, 0.43, 0.28, 0.33])
    s = res.segments
    y = np.arange(len(s))
    ax.barh(y - 0.2, 100 * s["customer_share"], height=0.38, color=NEUTRAL, label="Share of customers")
    ax.barh(y + 0.2, 100 * s["revenue_share"], height=0.38, color=PALETTE[0], label="Share of revenue")
    for yi, v in zip(y, s["revenue_share"]):
        ax.text(100 * v + 1, yi + 0.2, f"{v:.0%}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, [str(x) for x in s.index]); ax.invert_yaxis()
    ax.set_xlabel("% of total", color=TEXT_2)
    ax.set_title("Revenue concentration by segment", loc="left", fontsize=12, weight="bold")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_xlim(0, 100 * max(s["revenue_share"].max(), s["customer_share"].max()) + 10)
    ax.set_axisbelow(True); _style(ax)

    # Cohort heatmap
    ax = fig.add_axes([0.05, 0.05, 0.52, 0.31])
    r = res.cohorts.drop(columns="cohort_size")
    cmap = LinearSegmentedColormap.from_list("blues", SEQ_BLUES).with_extremes(bad="#ffffff")
    im = ax.imshow(np.ma.masked_invalid(100 * r.values), aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(r.shape[1]), [f"M{c}" for c in r.columns], fontsize=8)
    ax.set_yticks(range(len(r.index))[::2], list(r.index)[::2], fontsize=8)
    ax.set_xlabel("Months since first order", color=TEXT_2)
    ax.set_title("Cohort retention (% of cohort ordering each month)", loc="left", fontsize=12, weight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=TEXT_2); _style(ax)

    # CLV vs churn risk per segment
    ax = fig.add_axes([0.70, 0.05, 0.28, 0.31])
    ax.barh(y, s["avg_clv"], color=[colors[x] for x in s.index], height=0.6)
    for yi, (clv, risk) in enumerate(zip(s["avg_clv"], s["avg_churn_risk"])):
        ax.text(clv + s["avg_clv"].max() * 0.02, yi, f"${clv:,.0f} · risk {risk:.2f}", va="center",
                fontsize=9, color=TEXT)
    ax.set_yticks(y, [str(x) for x in s.index]); ax.invert_yaxis()
    ax.set_xlim(0, s["avg_clv"].max() * 1.45)
    ax.set_xlabel("Average CLV estimate (USD)", color=TEXT_2)
    ax.set_title("Avg CLV and churn risk by segment", loc="left", fontsize=12, weight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.7); ax.set_axisbelow(True); _style(ax)

    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def write_silhouette_png(res: SegmentationResult, path: Path) -> Path:
    """Silhouette and elbow charts side by side."""
    sel = res.selection
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="white")
    for ax, vals, title, mark, fmt in (
        (axes[0], sel.silhouette, "Silhouette score by k (higher is better)", sel.best_k, "{:.3f}"),
        (axes[1], sel.inertia, "KMeans inertia by k (elbow)", sel.elbow_k, "{:,.0f}"),
    ):
        ax.plot(sel.ks, vals, color=PALETTE[0], lw=2, marker="o", ms=8, markeredgecolor="white")
        ax.axvline(mark, color=TEXT_2, ls=":", lw=1.2)
        i = sel.ks.index(mark)
        ax.annotate(f"k={mark}: {fmt.format(vals[i])}", (mark, vals[i]), textcoords="offset points",
                    xytext=(14, -34), fontsize=10, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID))
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("k (number of clusters)", color=TEXT_2); ax.set_xticks(sel.ks)
        ax.grid(axis="y", color=GRID, lw=0.7); _style(ax)
    fig.suptitle(f"Choosing k for KMeans: silhouette picks k={sel.best_k}, elbow at k={sel.elbow_k}",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def write_all(res: SegmentationResult, out_dir: Path) -> dict[str, str]:
    """Write every artifact into ``out_dir`` and return name -> path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "dashboard_html": write_dashboard(res, out_dir / "dashboard.html"),
        "action_plan_xlsx": write_excel(res, out_dir / "segment_action_plan.xlsx"),
        "dashboard_png": write_dashboard_png(res, out_dir / "dashboard_screenshot.png"),
        "silhouette_png": write_silhouette_png(res, out_dir / "silhouette_elbow.png"),
    }
    seg_csv = out_dir / "segment_kpis.csv"
    res.segments.round(4).to_csv(seg_csv, index_label="segment")
    cust_csv = out_dir / "customer_segments.csv"
    res.customers[["segment", "recency_days", "frequency", "monetary", "churn_risk", "clv"]].round(4).to_csv(cust_csv)
    paths["segment_kpis_csv"], paths["customer_segments_csv"] = seg_csv, cust_csv
    summary = {
        "brand": BRAND, "snapshot": str(SNAPSHOT.date()),
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.metrics.items()},
        "k_selection": {"k": res.selection.ks, "silhouette": [round(x, 4) for x in res.selection.silhouette],
                        "inertia": [round(x, 1) for x in res.selection.inertia]},
        "cluster_labels": {str(k): v for k, v in res.label_map.items()},
        "segments": json.loads(res.segments.round(4).to_json(orient="index")),
    }
    rj = out_dir / "results.json"
    rj.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paths["results_json"] = rj
    return {k: str(v) for k, v in paths.items()}
