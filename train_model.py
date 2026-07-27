"""
train_model.py
---------------
Loads car_data.csv, trains a RandomForestRegressor to predict selling_price,
evaluates it, and saves the trained pipeline (preprocessing + model) as
car_price_model.pkl for use in the Streamlit app.
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("car_data.csv")

# Feature engineering: convert 'year' into 'car_age' (more model-friendly)
CURRENT_YEAR = 2026
df["car_age"] = CURRENT_YEAR - df["year"]

target = "selling_price"
numeric_features = ["car_age", "km_driven", "engine_cc", "max_power_bhp", "mileage_kmpl", "seats"]
categorical_features = ["brand", "fuel", "seller_type", "transmission", "owner"]

X = df[numeric_features + categorical_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------------------------------------------
# 2. Preprocessing + Model pipeline
# ---------------------------------------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=14,
    min_samples_split=4,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model),
])

# ---------------------------------------------------------------
# 3. Train
# ---------------------------------------------------------------
pipeline.fit(X_train, y_train)

# ---------------------------------------------------------------
# 4. Evaluate
# ---------------------------------------------------------------
y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Model Performance on Test Set:")
print(f"  MAE  : ₹{mae:,.0f}")
print(f"  RMSE : ₹{rmse:,.0f}")
print(f"  R²   : {r2:.4f}")

# ---------------------------------------------------------------
# 5. Save model + metadata for the Streamlit app
# ---------------------------------------------------------------
metadata = {
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "brand_options": sorted(df["brand"].unique().tolist()),
    "fuel_options": sorted(df["fuel"].unique().tolist()),
    "seller_type_options": sorted(df["seller_type"].unique().tolist()),
    "transmission_options": sorted(df["transmission"].unique().tolist()),
    "owner_options": sorted(df["owner"].unique().tolist()),
    "current_year": CURRENT_YEAR,
    "mae": mae,
    "rmse": rmse,
    "r2": r2,
}

joblib.dump({"pipeline": pipeline, "metadata": metadata}, "car_price_model.pkl")
print("\nSaved trained pipeline to car_price_model.pkl")
