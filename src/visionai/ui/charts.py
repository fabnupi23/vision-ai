"""Altair charts for the interface.

Every chart encodes a magnitude, so each uses one hue (a sequential blue ramp for the
confusion matrix). Values are printed in neutral text, and each chart has a tooltip.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd

BAR = "#3366cc"
TEXT = "#333333"
MUTED = "#8a8a8a"


def probabilities(top: list[dict[str, Any]], threshold: float) -> alt.LayerChart:
    frame = pd.DataFrame(top).rename(columns={"label": "class"})
    order = frame["class"].tolist()
    base = alt.Chart(frame).encode(
        y=alt.Y("class:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="Calibrated probability"),
        tooltip=[alt.Tooltip("class:N"), alt.Tooltip("probability:Q", format=".3f")],
    )
    bars = base.mark_bar(color=BAR, cornerRadiusEnd=4, height=16)
    labels = base.mark_text(align="left", dx=4, color=TEXT).encode(
        text=alt.Text("probability:Q", format=".1%")
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color=MUTED, strokeDash=[4, 3])
        .encode(x="threshold:Q", tooltip=[alt.Tooltip("threshold:Q", title="Confidence threshold")])
    )
    chart: alt.LayerChart = (bars + labels + rule).properties(height=40 * len(frame))
    return chart


def per_class_f1(rows: list[dict[str, Any]]) -> alt.LayerChart:
    frame = pd.DataFrame(rows)
    base = alt.Chart(frame).encode(
        y=alt.Y(
            "class:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=180)
        ),
        x=alt.X("f1:Q", scale=alt.Scale(domain=[0, 1]), title="F1 on the test split"),
        tooltip=[
            alt.Tooltip("class:N"),
            alt.Tooltip("precision:Q", format=".3f"),
            alt.Tooltip("recall:Q", format=".3f"),
            alt.Tooltip("f1:Q", format=".3f"),
            alt.Tooltip("support:Q"),
        ],
    )
    bars = base.mark_bar(color=BAR, cornerRadiusEnd=4, height=14)
    labels = base.mark_text(align="left", dx=4, color=TEXT).encode(
        text=alt.Text("f1:Q", format=".3f")
    )
    chart: alt.LayerChart = (bars + labels).properties(height=30 * len(frame))
    return chart


def confusion(matrix: list[list[int]], classes: list[str]) -> alt.LayerChart:
    """Rows are true classes, columns predictions; cells are shares of each true class
    (recall on the diagonal), so classes of different sizes compare fairly."""
    records = []
    for i, row in enumerate(matrix):
        total = max(sum(row), 1)
        for j, count in enumerate(row):
            records.append(
                {
                    "true": classes[i],
                    "predicted": classes[j],
                    "count": count,
                    "share": count / total,
                }
            )
    frame = pd.DataFrame(records)
    base = alt.Chart(frame).encode(
        x=alt.X(
            "predicted:N",
            sort=classes,
            title="Predicted",
            axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=180),
        ),
        y=alt.Y(
            "true:N",
            sort=classes,
            title="True class",
            axis=alt.Axis(labelOverlap=False, labelLimit=180),
        ),
        tooltip=[
            alt.Tooltip("true:N"),
            alt.Tooltip("predicted:N"),
            alt.Tooltip("count:Q"),
            alt.Tooltip("share:Q", format=".1%"),
        ],
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(
            "share:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="Share of true class"
        )
    )
    text = base.mark_text(fontSize=11).encode(
        text=alt.condition("datum.count > 0", alt.Text("count:Q"), alt.value("")),
        color=alt.condition("datum.share > 0.5", alt.value("white"), alt.value(TEXT)),
    )
    chart: alt.LayerChart = (cells + text).properties(height=520)
    return chart
