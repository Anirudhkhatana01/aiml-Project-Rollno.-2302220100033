"""
generate_dataset.py
--------------------
Generates a realistic synthetic 'used car price' dataset and saves it as car_data.csv.

Why synthetic? So you have a ready-to-use dataset immediately, with no download
step and no licensing issues. The price is generated using real-world-style
relationships (depreciation with age, mileage penalty, brand premium, fuel type,
transmission, owner count) plus random noise - so the ML model actually has
real patterns to learn, just like a real-world dataset.

You can later swap this file for a real Kaggle dataset (e.g. "Vehicle dataset"
or "CarDekho used car data") - just make sure the column names match, or update
train_model.py / app.py accordingly.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 5000  # number of rows

brands = {
    "Maruti":      {"base": 500000,  "premium": 1.00},
    "Hyundai":     {"base": 600000,  "premium": 1.05},
    "Honda":       {"base": 700000,  "premium": 1.10},
    "Toyota":      {"base": 800000,  "premium": 1.20},
    "Ford":        {"base": 650000,  "premium": 1.00},
    "Volkswagen":  {"base": 750000,  "premium": 1.08},
    "Skoda":       {"base": 750000,  "premium": 1.05},
    "Tata":        {"base": 550000,  "premium": 0.95},
    "Mahindra":    {"base": 700000,  "premium": 0.98},
    "BMW":         {"base": 2000000, "premium": 1.60},
    "Audi":        {"base": 2100000, "premium": 1.55},
    "Mercedes":    {"base": 2200000, "premium": 1.65},
}

brand_names = list(brands.keys())
fuel_types = ["Petrol", "Diesel", "CNG", "Electric"]
transmissions = ["Manual", "Automatic"]
owner_types = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
seller_types = ["Individual", "Dealer", "Trustmark Dealer"]

current_year = 2026

rows = []
for _ in range(N):
    brand = np.random.choice(brand_names)
    base_price = brands[brand]["base"]
    premium = brands[brand]["premium"]

    year = np.random.randint(2005, 2026)
    age = current_year - year

    km_driven = int(np.clip(np.random.normal(loc=15000 * age + 5000, scale=15000), 500, 300000))

    fuel = np.random.choice(fuel_types, p=[0.45, 0.40, 0.10, 0.05])
    transmission = np.random.choice(transmissions, p=[0.75, 0.25])
    owner = np.random.choice(owner_types, p=[0.55, 0.25, 0.15, 0.05])
    seller_type = np.random.choice(seller_types, p=[0.55, 0.35, 0.10])

    engine_cc = int(np.clip(np.random.normal(1400, 400), 700, 4000))
    max_power_bhp = round(np.clip(engine_cc / 15 + np.random.normal(0, 8), 35, 350), 1)
    mileage_kmpl = round(np.clip(np.random.normal(18 - engine_cc / 500, 3), 5, 32), 1)
    seats = int(np.random.choice([4, 5, 5, 5, 6, 7], p=[0.05, 0.55, 0.001, 0.001, 0.15, 0.25 - 0.002]))

    # ---- price formula (the "ground truth" the model must learn) ----
    price = base_price * premium

    # depreciation: ~ exponential decay with age
    depreciation = 0.90 ** age
    price *= depreciation

    # mileage penalty (more km driven -> lower price)
    price *= np.clip(1 - (km_driven / 400000), 0.35, 1.0)

    # fuel adjustment
    fuel_adj = {"Petrol": 1.00, "Diesel": 1.05, "CNG": 0.90, "Electric": 1.25}
    price *= fuel_adj[fuel]

    # transmission adjustment
    price *= 1.12 if transmission == "Automatic" else 1.00

    # owner adjustment
    owner_adj = {"First Owner": 1.00, "Second Owner": 0.90,
                 "Third Owner": 0.80, "Fourth & Above Owner": 0.70}
    price *= owner_adj[owner]

    # seller type adjustment
    seller_adj = {"Individual": 0.97, "Dealer": 1.00, "Trustmark Dealer": 1.05}
    price *= seller_adj[seller_type]

    # power / engine adjustment
    price *= (1 + (max_power_bhp - 90) / 1000)

    # random noise (real-world unpredictability)
    price *= np.random.normal(1.0, 0.08)

    price = int(np.clip(price, 40000, 12000000))

    rows.append({
        "brand": brand,
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "engine_cc": engine_cc,
        "max_power_bhp": max_power_bhp,
        "mileage_kmpl": mileage_kmpl,
        "seats": seats,
        "selling_price": price,
    })

df = pd.DataFrame(rows)
df.to_csv("car_data.csv", index=False)
print("Saved car_data.csv with shape:", df.shape)
print(df.head())
