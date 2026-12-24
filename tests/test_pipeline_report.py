import json

import openpyxl

from custseg.labeling import SEGMENT_ORDER
from custseg.report import write_all


def test_pipeline_segments_are_complete(small_result):
    res = small_result
    c = res.customers
    assert c["segment"].notna().all()
    assert abs(res.segments["customer_share"].sum() - 1) < 1e-9
    assert abs(res.segments["revenue_share"].sum() - 1) < 1e-9
    assert res.segments["customers"].sum() == len(c)
    assert all(any(str(s).startswith(n) for n in SEGMENT_ORDER) for s in res.segments.index)
    assert res.metrics["chosen_k"] == len(res.segments)


def test_churn_risk_predicts_holdout(small_result):
    # the heuristic score must clearly beat chance on the unseen 90-day window
    assert small_result.metrics["churn_risk_auc_holdout"] > 0.85
    seg = small_result.segments
    if "Champions" in seg.index and "Lost" in seg.index:
        assert seg.loc["Champions", "observed_holdout_churn"] < seg.loc["Lost", "observed_holdout_churn"]
        assert seg.loc["Champions", "avg_clv"] > seg.loc["Lost", "avg_clv"]


def test_write_all_outputs(small_result, tmp_path):
    paths = write_all(small_result, tmp_path)
    html = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert "<script src=\"http" not in html  # plotly.js is inlined -> works offline
    assert html.count("Plotly.newPlot(") >= 4
    assert "Cohort retention" in html and "Action plan per segment" in html
    wb = openpyxl.load_workbook(tmp_path / "segment_action_plan.xlsx")
    assert wb.sheetnames == ["Action Plan", "Segment KPIs", "k Selection", "Customers"]
    assert wb["Action Plan"].max_row == len(small_result.segments) + 1
    for key in ("dashboard_png", "silhouette_png"):
        with open(paths[key], "rb") as fh:
            assert fh.read(8) == b"\x89PNG\r\n\x1a\n"
    summary = json.loads((tmp_path / "results.json").read_text())
    assert summary["metrics"]["chosen_k"] == small_result.metrics["chosen_k"]
