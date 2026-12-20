"""Train the restaurant rating model and write model.json and insights.json.

    python train.py

Uses Indian restaurants from data/zomato.csv that have a rating (so every
cost is in rupees), compares three models on the same 20% test split, and
saves gradient-boosted trees (written here in numpy) trained on all rows.
Also writes the summary statistics shown on the /insights page.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rating_model import (
    GROUPS,
    build_features,
    explain_trees,
    feature_group,
    feature_names,
    predict_trees,
)

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "zomato.csv"
OUT = ROOT / "model.json"
INSIGHTS_OUT = ROOT / "insights.json"

CITIES = ["New Delhi", "Gurgaon", "Noida", "Faridabad"]  # the rest count as "Other"
N_CUISINES = 24
SEED = 42

# Gradient boosting settings
LEARNING_RATE = 0.05
MAX_DEPTH = 4
MIN_LEAF = 20
L2 = 1.0
SUBSAMPLE = 0.8
MAX_ROUNDS = 1500
PATIENCE = 100
MAX_BINS = 64

BAND_COLORS = {
    "Red": "#e5484d",
    "Orange": "#f76b15",
    "Yellow": "#ffc53d",
    "Green": "#46a758",
    "Dark Green": "#1f7a3a",
}


def load():
    df = pd.read_csv(DATA, encoding="latin-1")
    df = df[
        (df["Country Code"] == 1)
        & (df["Aggregate rating"] > 0)
        & (df["Average Cost for two"] > 0)
    ].copy()
    df["cuisine_list"] = (
        df["Cuisines"].fillna("").str.split(r",\s*").map(lambda xs: [x for x in xs if x])
    )
    return df


def make_spec(df):
    cuisines = df["cuisine_list"].explode().value_counts().head(N_CUISINES).index.tolist()
    bands = []
    for (label, color), grp in df.groupby(["Rating text", "Rating color"]):
        bands.append(
            {
                "label": label,
                "min": float(grp["Aggregate rating"].min()),
                "color": BAND_COLORS[color],
            }
        )
    bands.sort(key=lambda b: b["min"])
    bands[0]["min"] = 0.0
    votes, cost = df["Votes"], df["Average Cost for two"]
    return {
        "cities": CITIES,
        "cuisines": cuisines,
        "bands": bands,
        "ranges": {
            "votes_max": int(votes.quantile(0.995)),
            "cost_min": 50,
            "cost_max": int(np.ceil(cost.quantile(0.995) / 100) * 100),
        },
        "defaults": {
            "votes": int(votes.median()),
            "cost": int(cost.median()),
            "city": "New Delhi",
        },
    }


def featurize(df, spec):
    rows = [
        build_features(
            r["Votes"],
            r["Average Cost for two"],
            r["City"],
            r["Has Table booking"] == "Yes",
            r["Has Online delivery"] == "Yes",
            r["cuisine_list"],
            spec,
        )
        for _, r in df.iterrows()
    ]
    return np.array(rows, dtype=float)


def metrics(y, pred):
    err = y - pred
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2)),
    }


# ---------- linear baselines ----------

def fit_ridge(X, y, alpha):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    reg = alpha * np.eye(Z.shape[1])
    reg[0, 0] = 0
    w = np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
    return lambda Xn: np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ w


# ---------- gradient-boosted trees ----------

def make_bins(X):
    edges = []
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        if len(values) <= MAX_BINS:
            cuts = (values[:-1] + values[1:]) / 2
        else:
            cuts = np.unique(np.quantile(X[:, j], np.linspace(0, 1, MAX_BINS + 1)[1:-1]))
        edges.append(cuts)
    return edges


def to_bins(X, edges):
    # bin = number of cuts below x, so "bin <= k" means "x <= edges[k]"
    return np.column_stack(
        [np.searchsorted(e, X[:, j], side="left") for j, e in enumerate(edges)]
    )


def build_tree(B, resid, rows, edges):
    tree = {"feature": [], "threshold": [], "left": [], "right": [], "value": []}

    def grow(idx, depth):
        node = len(tree["feature"])
        for key, empty in (("feature", -1), ("threshold", 0.0), ("left", -1), ("right", -1), ("value", 0.0)):
            tree[key].append(empty)
        r = resid[idx]
        g_sum, n = r.sum(), len(idx)
        tree["value"][node] = float(g_sum / (n + L2))
        if depth >= MAX_DEPTH or n < 2 * MIN_LEAF:
            return node

        parent = g_sum**2 / (n + L2)
        best_gain, best_j, best_k = 1e-9, None, None
        for j, cuts in enumerate(edges):
            n_bins = len(cuts) + 1
            if n_bins < 2:
                continue
            b = B[idx, j]
            gl = np.cumsum(np.bincount(b, weights=r, minlength=n_bins))[:-1]
            cl = np.cumsum(np.bincount(b, minlength=n_bins))[:-1]
            gr, cr = g_sum - gl, n - cl
            ok = (cl >= MIN_LEAF) & (cr >= MIN_LEAF)
            if not ok.any():
                continue
            gain = np.where(ok, gl**2 / (cl + L2) + gr**2 / (cr + L2) - parent, -np.inf)
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain, best_j, best_k = gain[k], j, k

        if best_j is None:
            return node
        go_left = B[idx, best_j] <= best_k
        tree["feature"][node] = best_j
        tree["threshold"][node] = float(edges[best_j][best_k])
        left = grow(idx[go_left], depth + 1)
        right = grow(idx[~go_left], depth + 1)
        tree["left"][node], tree["right"][node] = left, right
        return node

    grow(rows, 0)
    return tree


def tree_predict(tree, X):
    """Vectorized version of rating_model.predict_trees for one tree."""
    feat = np.array(tree["feature"])
    thr = np.array(tree["threshold"])
    left, right = np.array(tree["left"]), np.array(tree["right"])
    node = np.zeros(len(X), dtype=int)
    rows = np.arange(len(X))
    for _ in range(MAX_DEPTH):
        f = feat[node]
        go_left = X[rows, np.maximum(f, 0)] <= thr[node]
        node = np.where(f < 0, node, np.where(go_left, left[node], right[node]))
    return np.array(tree["value"])[node]


def fit_gbm(X, y, rounds, X_val=None, y_val=None, seed=SEED):
    """Fit boosted trees. With validation data, stop early and return the best round count."""
    rng = np.random.default_rng(seed)
    edges = make_bins(X)
    B = to_bins(X, edges)
    base = float(y.mean())
    pred = np.full(len(y), base)
    val_pred = np.full(len(y_val), base) if X_val is not None else None
    trees, best, best_round = [], np.inf, 0
    for t in range(rounds):
        rows = np.sort(rng.choice(len(y), int(SUBSAMPLE * len(y)), replace=False))
        tree = build_tree(B, y - pred, rows, edges)
        trees.append(tree)
        pred += LEARNING_RATE * tree_predict(tree, X)
        if X_val is not None:
            val_pred += LEARNING_RATE * tree_predict(tree, X_val)
            rmse = np.sqrt(np.mean((y_val - val_pred) ** 2))
            if rmse < best - 1e-6:
                best, best_round = rmse, t + 1
            elif t + 1 - best_round >= PATIENCE:
                break
    return trees, base, best_round


# ---------- insights page ----------

VOTE_BINS = [3, 10, 25, 50, 100, 250, 500, 1000, np.inf]
VOTE_LABELS = ["4–10", "11–25", "26–50", "51–100", "101–250", "251–500", "501–1,000", "1,000+"]
COST_BINS = [0, 250, 500, 750, 1000, 1500, 2500, np.inf]
COST_LABELS = ["₹1–250", "₹251–500", "₹501–750", "₹751–1,000", "₹1,001–1,500", "₹1,501–2,500", "₹2,500+"]
GROUP_NAMES = {
    "votes": "Votes",
    "cost": "Cost for two",
    "city": "City",
    "table_booking": "Table booking",
    "online_delivery": "Online delivery",
    "cuisines": "Cuisines",
}


def mean_rows(ratings, keys, order=None):
    """Average rating and count for each key, in the given order (or best first)."""
    g = pd.DataFrame({"r": ratings, "k": keys}).groupby("k", observed=True)["r"].agg(["mean", "size"])
    if order is None:
        g = g.sort_values("mean", ascending=False)
    else:
        g = g.reindex(order).dropna()
    return [{"label": str(k), "mean": round(float(v["mean"]), 3), "n": int(v["size"])} for k, v in g.iterrows()]


def build_insights(df, X, trees, base, spec, results, n_test):
    y = df["Aggregate rating"].to_numpy(float)

    # Histogram of ratings in 0.1 steps.
    steps = np.round(y, 1)
    hist = [
        {"rating": round(float(r), 1), "n": int((steps == r).sum())}
        for r in np.round(np.arange(steps.min(), steps.max() + 0.05, 0.1), 1)
    ]

    city = df["City"].where(df["City"].isin(CITIES), "Other cities")
    cuisine_rows = []
    for c in spec["cuisines"]:
        has = df["cuisine_list"].map(lambda xs: c in xs).to_numpy()
        cuisine_rows.append({"label": c, "mean": round(float(y[has].mean()), 3), "n": int(has.sum())})
    cuisine_rows.sort(key=lambda r: r["mean"], reverse=True)

    services = []
    for col, name in (("Has Table booking", "Table booking"), ("Has Online delivery", "Online delivery")):
        for val in ("Yes", "No"):
            mask = (df[col] == val).to_numpy()
            services.append({"label": f"{name}: {val}", "mean": round(float(y[mask].mean()), 3), "n": int(mask.sum())})

    # How much each input moves predictions, on average, across every restaurant.
    groups = [feature_group(n) for n in feature_names(spec)]
    totals = {g: 0.0 for g in GROUPS}
    for x in X:
        _, contrib = explain_trees(trees, base, LEARNING_RATE, x, groups)
        for g, v in contrib.items():
            totals[g] += abs(v)
    importance = sorted(
        ({"label": GROUP_NAMES[g], "value": round(t / len(X), 4)} for g, t in totals.items()),
        key=lambda r: r["value"],
        reverse=True,
    )

    return {
        "n_rows": int(len(y)),
        "n_test": int(n_test),
        "mean_rating": round(float(y.mean()), 3),
        "histogram": hist,
        "bands": spec["bands"],
        "votes": mean_rows(y, pd.cut(df["Votes"], VOTE_BINS, labels=VOTE_LABELS), VOTE_LABELS),
        "cost": mean_rows(y, pd.cut(df["Average Cost for two"], COST_BINS, labels=COST_LABELS), COST_LABELS),
        "city": mean_rows(y, city, CITIES + ["Other cities"]),
        "cuisines": cuisine_rows,
        "services": services,
        "importance": importance,
        "models": [{"label": k, **v} for k, v in results.items()],
    }


def split(n):
    """Row indices: 80% train / 20% test, and train split again into fit / 15% validation."""
    order = np.random.default_rng(SEED).permutation(n)
    n_test = int(0.2 * n)
    test, train = order[:n_test], order[n_test:]
    n_val = int(0.15 * len(train))
    val, fit = train[:n_val], train[n_val:]
    return train, test, fit, val


def main():
    df = load()
    spec = make_spec(df)
    X = featurize(df, spec)
    y = df["Aggregate rating"].to_numpy(float)
    print(f"{len(df)} rated Indian restaurants, {X.shape[1]} features")

    train, test, fit, val = split(len(y))
    n_test = len(test)

    results = {}

    # 1. The original approach: linear regression on votes and cost only.
    raw_vc = df[["Votes", "Average Cost for two"]].to_numpy(float)
    lin = fit_ridge(raw_vc[train], y[train], alpha=0.0)
    results["Linear, votes + cost (original)"] = metrics(y[test], lin(raw_vc[test]))

    # 2. Ridge regression on all features.
    ridge = fit_ridge(X[train], y[train], alpha=1.0)
    results["Ridge, all features"] = metrics(y[test], ridge(X[test]))

    # 3. Gradient-boosted trees: pick the round count on a validation split,
    #    refit on the whole training split, score on the test split.
    _, _, rounds = fit_gbm(X[fit], y[fit], MAX_ROUNDS, X[val], y[val])
    trees, base, _ = fit_gbm(X[train], y[train], rounds)
    gbm_pred = np.array([predict_trees(trees, base, LEARNING_RATE, x) for x in X[test]])
    results["Gradient-boosted trees"] = metrics(y[test], gbm_pred)

    print(f"\nTest set: {n_test} restaurants, rounds = {rounds}")
    print(f"{'model':36} {'RMSE':>6} {'MAE':>6} {'R2':>6}")
    for name, m in results.items():
        print(f"{name:36} {m['rmse']:6.3f} {m['mae']:6.3f} {m['r2']:6.3f}")

    # Ship a model trained on every row with the chosen round count.
    final_trees, final_base, _ = fit_gbm(X, y, rounds)
    model = {
        "spec": spec,
        "features": feature_names(spec),
        "base": final_base,
        "learning_rate": LEARNING_RATE,
        "trees": final_trees,
        "metrics": {
            "test": results,
            "n_rows": int(len(y)),
            "n_test": int(n_test),
            "rounds": int(rounds),
        },
    }
    OUT.write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    print(f"\nWrote {OUT.name} ({OUT.stat().st_size // 1024} KB)")

    insights = build_insights(df, X, final_trees, final_base, spec, results, n_test)
    INSIGHTS_OUT.write_text(json.dumps(insights, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {INSIGHTS_OUT.name}")


if __name__ == "__main__":
    main()
