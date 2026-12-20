# 🍽️ Restaurant Rating Predictor

A machine learning web app built with **Flask** that predicts a restaurant's rating out of 5 from:
- ✅ Number of votes and cost for two (₹)
- ✅ City (New Delhi, Gurgaon, Noida, Faridabad or other)
- ✅ Table booking and online delivery
- ✅ Cuisines served

The rating updates live as you move the sliders, with a breakdown of how each input pushed it up or down.
An **Insights** page charts what goes with higher ratings across the whole dataset.

---

## 🌐 Live Demo

👉 [Click here to try the Restaurant Rating Predictor](https://restraunt-rating-predictor.onrender.com/)

---

## 📦 Dataset

[`data/zomato.csv`](data/zomato.csv) is the **Zomato restaurants dataset** (9,551 restaurants in 15 countries).
The model uses the **6,504 Indian restaurants that have a rating**, so every cost is in rupees.
Restaurants marked "Not rated" (rating 0) are left out.

---

## 🧠 Model

[`train.py`](train.py) compares three models on the same 20% test split (1,300 restaurants):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear regression, votes + cost (original) | 0.447 | 0.354 | 0.22 |
| Ridge regression, all features | 0.350 | 0.260 | 0.52 |
| **Gradient-boosted trees** | **0.336** | **0.250** | **0.56** |

The boosted trees are written in numpy and saved to `model.json` as plain lists,
so the web app needs only Flask to make predictions: no scikit-learn and no pickle.
`train.py` also writes `insights.json`, the statistics behind the Insights page.
The shipped model is refit on all 6,504 restaurants.

Retrain with:

```bash
pip install -r requirements-train.txt
python train.py
```

---

## 🖥️ Web Interface

- Flask, with a JSON endpoint (`POST /api/predict`) behind the live updates
- Sliders for votes and cost, city picker, toggles and cuisine chips
- Animated rating ring, stars and a Zomato-style label (Poor → Excellent)
- **Why this rating:** each prediction is split into a starting value (a typical restaurant) plus one
  contribution per input. The contributions come from walking each tree's decision path and add up exactly to the prediction
- **Insights page** (`/insights`): rating distribution, average rating by votes, cost, city, services and cuisine,
  which inputs the model relies on most, and the model comparison. Every chart has hover tooltips and a table view
- Works on mobile, and still works with JavaScript off (the form posts to `/predict`)

---

## 📸 Demo Screenshot

![App Screenshot](screenshot.png)

---

## 🚀 How to Run Locally

```bash
git clone https://github.com/adityasharma18/Restraunt_Rating_Predictor.git
cd Restraunt_Rating_Predictor

# Create virtual environment
python -m venv venv
venv\Scripts\activate   # For Windows

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

Then open http://localhost:5000
