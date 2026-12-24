import pandas as pd

CURRENT_YEAR = 2026

def prepare_input(brand, year, mileage, fuel_type, transmission, engine_size, seats):
    car_age = max(CURRENT_YEAR - year, 0)
    data = {
        "brand": [brand],
        "year": [year],
        "car_age": [car_age],
        "mileage": [mileage],
        "fuel_type": [fuel_type],
        "transmission": [transmission],
        "engine_size": [engine_size],
        "seats": [seats],
    }
    return pd.DataFrame(data), car_age
