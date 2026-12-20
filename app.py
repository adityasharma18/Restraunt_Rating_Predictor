import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from insights_view import load_insights
from rating_model import RatingModel

app = Flask(__name__)
ROOT = Path(__file__).parent
model = RatingModel(ROOT / "model.json")
INSIGHTS = load_insights(ROOT / "insights.json")
SPEC = model.spec


class InputError(ValueError):
    pass


def parse_inputs(get, get_list):
    """Read and check the form fields. get/get_list read one value / a list by name."""
    try:
        votes = int(float(get("votes", "")))
        cost = float(get("cost", ""))
    except (TypeError, ValueError, OverflowError):
        raise InputError("Enter numbers for votes and cost.")
    if cost != cost or votes > 10**7 or cost > 10**7:  # NaN or absurd values
        raise InputError("Those numbers look out of range.")
    if votes < 0:
        raise InputError("Votes can't be negative.")
    if cost <= 0:
        raise InputError("Cost for two must be more than ₹0.")

    city = get("city", "Other")
    if city not in SPEC["cities"]:
        city = "Other"
    cuisines = [c for c in get_list("cuisines") if c in SPEC["cuisines"]]
    return {
        "votes": votes,
        "cost": cost,
        "city": city,
        "table_booking": get("table_booking") in ("on", "true", True),
        "online_delivery": get("online_delivery") in ("on", "true", True),
        "cuisines": cuisines,
    }


def default_inputs():
    d = SPEC["defaults"]
    return {
        "votes": d["votes"],
        "cost": d["cost"],
        "city": d["city"],
        "table_booking": False,
        "online_delivery": False,
        "cuisines": ["North Indian"],
    }


def render(inputs, result=None, error=None):
    return render_template(
        "index.html",
        spec=SPEC,
        metrics=model.metrics,
        inputs=inputs,
        result=result,
        error=error,
    )


@app.route("/")
def home():
    return render(default_inputs())


@app.route("/insights")
def insights():
    return render_template("insights.html", ins=INSIGHTS)


@app.route("/predict", methods=["POST"])
def predict():
    """Form fallback for browsers without JavaScript."""
    try:
        inputs = parse_inputs(request.form.get, request.form.getlist)
    except InputError as e:
        return render(default_inputs(), error=str(e)), 400
    return render(inputs, result=model.predict(**inputs))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    get = lambda key, default=None: data.get(key, default)
    get_list = lambda key: data.get(key) or []
    try:
        inputs = parse_inputs(get, get_list)
    except InputError as e:
        return jsonify(error=str(e)), 400
    return jsonify(model.predict(**inputs))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug, host="0.0.0.0", port=port)
