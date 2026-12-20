"""Feature building and prediction for the restaurant rating model.

Shared by app.py (prediction) and train.py (training) so both build
features the same way. Prediction is plain Python: the trained model is
a list of decision trees stored in model.json, so the web app needs no
machine-learning library at run time.
"""
import json
import math
from pathlib import Path

NUMERIC_FEATURES = [
    "log_votes",
    "cost",
    "log_cost",
    "table_booking",
    "online_delivery",
    "n_cuisines",
]


def feature_names(spec):
    return (
        NUMERIC_FEATURES
        + [f"city={c}" for c in spec["cities"]]
        + [f"cuisine={c}" for c in spec["cuisines"]]
    )


def build_features(votes, cost, city, table_booking, online_delivery, cuisines, spec):
    """Turn one restaurant's inputs into the model's feature vector.

    A city outside spec["cities"] counts as "Other" (all city flags 0).
    """
    chosen = set(cuisines)
    return (
        [
            math.log1p(votes),
            float(cost),
            math.log1p(cost),
            1.0 if table_booking else 0.0,
            1.0 if online_delivery else 0.0,
            float(len(chosen)),
        ]
        + [1.0 if city == c else 0.0 for c in spec["cities"]]
        + [1.0 if c in chosen else 0.0 for c in spec["cuisines"]]
    )


def predict_trees(trees, base, learning_rate, x):
    """Sum of tree outputs for one feature vector x.

    Each tree is parallel lists: feature (-1 marks a leaf), threshold,
    left, right, value. Go left when x[feature] <= threshold.
    """
    total = base
    for t in trees:
        node = 0
        while t["feature"][node] >= 0:
            if x[t["feature"][node]] <= t["threshold"][node]:
                node = t["left"][node]
            else:
                node = t["right"][node]
        total += learning_rate * t["value"][node]
    return total


def feature_group(name):
    """Which user-facing input a model feature belongs to."""
    if name == "log_votes":
        return "votes"
    if name in ("cost", "log_cost"):
        return "cost"
    if name.startswith("city="):
        return "city"
    if name.startswith("cuisine=") or name == "n_cuisines":
        return "cuisines"
    return name  # table_booking, online_delivery


GROUPS = ["votes", "cost", "city", "table_booking", "online_delivery", "cuisines"]


def explain_trees(trees, base, learning_rate, x, groups):
    """Split a prediction into a starting value plus one contribution per input.

    For each tree, walk the path x takes and credit each step's change in
    node value to the input that was split on (path attribution, as in
    the treeinterpreter package). The starting value plus all
    contributions equals the prediction exactly.
    """
    start = base
    contrib = {g: 0.0 for g in GROUPS}
    for t in trees:
        node = 0
        start += learning_rate * t["value"][0]
        while t["feature"][node] >= 0:
            f = t["feature"][node]
            child = t["left"][node] if x[f] <= t["threshold"][node] else t["right"][node]
            contrib[groups[f]] += learning_rate * (t["value"][child] - t["value"][node])
            node = child
    return start, contrib


def band_for(rating, bands):
    """Zomato-style label and colour for a rating, from bands sorted by floor."""
    chosen = bands[0]
    for band in bands:
        if rating >= band["min"]:
            chosen = band
    return chosen


class RatingModel:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.spec = data["spec"]
        self.metrics = data["metrics"]
        self._trees = data["trees"]
        self._base = data["base"]
        self._lr = data["learning_rate"]
        self._groups = [feature_group(n) for n in feature_names(self.spec)]

    def predict(self, votes, cost, city, table_booking, online_delivery, cuisines):
        x = build_features(
            votes, cost, city, table_booking, online_delivery, cuisines, self.spec
        )
        start, contrib = explain_trees(self._trees, self._base, self._lr, x, self._groups)
        raw = start + sum(contrib.values())
        rating = round(min(max(raw, 0.0), 5.0), 1)
        band = band_for(rating, self.spec["bands"])

        details = {
            "votes": ("Votes", f"{votes:,}"),
            "cost": ("Cost for two", f"₹{cost:,.0f}"),
            "city": ("City", city),
            "table_booking": ("Table booking", "Yes" if table_booking else "No"),
            "online_delivery": ("Online delivery", "Yes" if online_delivery else "No"),
            "cuisines": ("Cuisines", ", ".join(cuisines) if cuisines else "None picked"),
        }
        factors = [
            {"name": details[g][0], "detail": details[g][1], "value": round(contrib[g], 3)}
            for g in GROUPS
        ]
        factors.sort(key=lambda f: abs(f["value"]), reverse=True)
        return {
            "rating": rating,
            "label": band["label"],
            "color": band["color"],
            "baseline": round(start, 2),
            "factors": factors,
        }
