# AutoVal AI — Car Price Prediction Suite

Interactive AI/ML web application built with **Streamlit** and **Scikit-learn** to estimate used car market values, benchmark regression models, forecast depreciation, and compare vehicles side by side.

## Highlights & Benchmark Results
- **Live Pipeline Status:** `Live (.pkl)`
- **Selected Production Model:** `Gradient Boosting`
- **Test R² Score:** `0.9676` (`~0.968` in UI)
- **Test MAE:** `1456.75`

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| Ridge Regression | 1476.87 | 1915.85 | 0.9654 |
| Random Forest | 1653.80 | 2147.56 | 0.9565 |
| Gradient Boosting | 1456.75 | 1853.29 | 0.9676 |

## Key Features
- **Price Valuation:** Predicts market price with a fair range (`±8%`), condition score (`0–100`), confidence estimate, and relative factor impact chart.
- **Currency Conversion:** Instant toggle between **USD** and **EGP**.
- **Depreciation Forecast:** Estimates vehicle value in 1, 3, and 5 years.
- **Side-by-Side Comparison:** Compares two vehicles (`Car A` vs `Car B`) with price difference and condition scores.
- **Market Insights & Benchmarks:** Displays brand averages, depreciation trends, and saved evaluation metrics from `model/metrics.json`.
- **Report Export:** Downloads a `.txt` valuation summary.

## Project Structure
```text
car_price_prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── .gitignore
├── README.md
└── model/
    ├── __init__.py
    ├── preprocess.py
    ├── predict.py
    ├── car_price_model.pkl
    └── metrics.json