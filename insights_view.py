"""Turn insights.json into ready-to-draw chart data for templates/insights.html."""
import json
from pathlib import Path

# One shared rating axis for every dot plot, so charts compare at a glance.
DOT_LO, DOT_HI = 2.8, 4.2
DOT_TICKS = [3.0, 3.5, 4.0]


def _x(value):
    return round((value - DOT_LO) / (DOT_HI - DOT_LO) * 100, 2)


def _dots(rows):
    return [{**r, "x": _x(r["mean"])} for r in rows]


def load_insights(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    hist = data["histogram"]
    top = max(h["n"] for h in hist)
    columns = [{**h, "h": round(h["n"] / top * 100, 2)} for h in hist]

    # Label ranges under the histogram: how many 0.1-wide columns each band covers.
    bands = data["bands"]
    spans = []
    for i, band in enumerate(bands):
        upper = bands[i + 1]["min"] if i + 1 < len(bands) else 99
        width = sum(1 for h in hist if band["min"] <= h["rating"] < upper - 1e-9)
        if width:
            spans.append({"label": band["label"], "w": round(width / len(hist) * 100, 3)})

    imp_top = max(r["value"] for r in data["importance"])

    return {
        "n_rows": data["n_rows"],
        "n_test": data["n_test"],
        "mean_rating": data["mean_rating"],
        "mean_x": _x(data["mean_rating"]),
        "ticks": [{"value": t, "x": _x(t)} for t in DOT_TICKS],
        "columns": columns,
        "hist_ticks": [h["rating"] for h in hist if round(h["rating"] * 10) % 5 == 0],
        "spans": spans,
        "votes": _dots(data["votes"]),
        "cost": _dots(data["cost"]),
        "city": _dots(data["city"]),
        "services": _dots(data["services"]),
        "cuisines": _dots(data["cuisines"]),
        "importance": [{**r, "w": round(r["value"] / imp_top * 100, 2)} for r in data["importance"]],
        "models": [{**m, "w": round(max(m["r2"], 0) * 100, 2)} for m in data["models"]],
    }
