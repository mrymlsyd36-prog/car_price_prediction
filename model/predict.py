import json
import os
import pickle

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "car_price_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def inference(df_input):
    model = load_model()
    if model is not None:
        pred = float(model.predict(df_input)[0])
        return max(pred, 2500.0)

    row = df_input.iloc[0]
    brand_base = {
        "Toyota": 22000, "BMW": 38000, "Mercedes-Benz": 42000,
        "Audi": 36000, "Hyundai": 18000, "Kia": 17500,
        "Honda": 21000, "Ford": 20000, "Nissan": 19000,
        "Volkswagen": 23000
    }
    base = brand_base.get(row["brand"], 20000)
    depreciation = (row["car_age"] * 1050) + (row["mileage"] * 0.04)
    fuel_bonus = {"Electric": 4200, "Hybrid": 2600, "Petrol": 0, "Diesel": 800}.get(row["fuel_type"], 0)
    trans_bonus = 1400 if row["transmission"] == "Automatic" else 0
    engine_bonus = (row["engine_size"] - 1.5) * 2000
    seats_bonus = (row["seats"] - 5) * 600
    est = base - depreciation + fuel_bonus + trans_bonus + engine_bonus + seats_bonus
    return round(max(est, 2500.0), -1)