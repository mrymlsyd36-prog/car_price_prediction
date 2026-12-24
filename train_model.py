import json
import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

rng = np.random.default_rng(42)
brands = ["Toyota", "BMW", "Mercedes-Benz", "Audi", "Hyundai", "Kia", "Honda", "Ford", "Nissan", "Volkswagen"]
fuels = ["Petrol", "Diesel", "Hybrid", "Electric"]
trans = ["Automatic", "Manual"]

n = 2500
df = pd.DataFrame({
    "brand": rng.choice(brands, n),
    "year": rng.integers(2005, 2026, n),
    "mileage": rng.integers(5000, 250000, n),
    "fuel_type": rng.choice(fuels, n),
    "transmission": rng.choice(trans, n),
    "engine_size": np.round(rng.uniform(1.2, 4.5, n), 1),
    "seats": rng.choice([2, 4, 5, 7, 8], n, p=[0.05, 0.15, 0.6, 0.15, 0.05]),
})

brand_base = {
    "Toyota": 22000, "BMW": 38000, "Mercedes-Benz": 42000, "Audi": 36000,
    "Hyundai": 18000, "Kia": 17500, "Honda": 21000, "Ford": 20000,
    "Nissan": 19000, "Volkswagen": 23000
}
current_year = 2026
df["car_age"] = current_year - df["year"]
df["price"] = (
    df["brand"].map(brand_base)
    - df["car_age"] * 1050
    - df["mileage"] * 0.04
    + df["fuel_type"].map({"Electric": 4200, "Hybrid": 2600, "Diesel": 800, "Petrol": 0})
    + np.where(df["transmission"] == "Automatic", 1400, 0)
    + (df["engine_size"] - 1.5) * 2000
    + rng.normal(0, 1600, n)
).clip(2500, None)

X = df.drop(columns=["price"])
y = df["price"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["brand", "fuel_type", "transmission"]),
    ("num", "passthrough", ["year", "car_age", "mileage", "engine_size", "seats"]),
])

candidates = {
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=220, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

results = []
best_name = None
best_score = -1e9
best_pipe = None

for name, reg in candidates.items():
    pipe = Pipeline([("prep", preprocessor), ("reg", reg)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(root_mean_squared_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    results.append({"Model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)})
    if r2 > best_score:
        best_score = r2
        best_name = name
        best_pipe = pipe

with open("model/car_price_model.pkl", "wb") as f:
    pickle.dump(best_pipe, f)

with open("model/metrics.json", "w", encoding="utf-8") as f:
    json.dump({"best_model": best_name, "models": results}, f, indent=2)

print("Best model:", best_name)
for r in results:
    print(r)
