# 🚗 Car Price Prediction — ML + Streamlit Project

Predict the resale price of a used car using a Random Forest regression model,
served through an interactive Streamlit web app.

## 📁 Project Structure
```
car_price_project/
├── generate_dataset.py    # Creates car_data.csv (synthetic, realistic used-car data)
├── car_data.csv           # The dataset (5,000 rows, 12 columns)
├── train_model.py         # Trains the model, evaluates it, saves car_price_model.pkl
├── car_price_model.pkl    # Trained pipeline (preprocessing + Random Forest)
├── app.py                 # Streamlit app (the deployable product)
├── requirements.txt       # Python dependencies
└── README.md
```

## 📊 Dataset

`car_data.csv` has these columns:

| Column | Description |
|---|---|
| brand | Car manufacturer (Maruti, Hyundai, BMW, etc.) |
| year | Manufacturing year |
| km_driven | Total kilometers driven |
| fuel | Petrol / Diesel / CNG / Electric |
| seller_type | Individual / Dealer / Trustmark Dealer |
| transmission | Manual / Automatic |
| owner | First / Second / Third / Fourth & Above Owner |
| engine_cc | Engine displacement (cc) |
| max_power_bhp | Max power output (bhp) |
| mileage_kmpl | Fuel efficiency (km per liter) |
| seats | Number of seats |
| selling_price | Target variable (₹) |

It's **synthetically generated** with realistic depreciation, mileage penalty,
brand premium, and fuel/transmission effects baked in — so the model has real
patterns to learn (R² ≈ 0.97 on the held-out set). Swap it for a real dataset
any time (see below).

### 🔁 Using a real dataset instead
Popular free options on Kaggle: **"Vehicle Dataset from Cardekho"** or
**"Used Car Price Prediction Dataset"**. Steps:
1. Download the CSV.
2. Rename/remap its columns to match the ones `train_model.py` expects
   (or edit `numeric_features` / `categorical_features` in `train_model.py`).
3. Save it as `car_data.csv` in this folder.
4. Re-run `python train_model.py` to retrain on the real data.
5. Re-run the Streamlit app — it'll automatically pick up the new brand/fuel/etc.
   dropdown options from the retrained model's metadata.

## 🧠 Model

- **Algorithm**: Random Forest Regressor (300 trees, max depth 14)
- **Preprocessing**: `StandardScaler` for numeric features, `OneHotEncoder` for
  categorical features, wrapped in a single `sklearn.Pipeline` so the saved
  `.pkl` file handles everything end-to-end — no manual preprocessing needed
  in the app.
- **Test performance**: R² ≈ 0.97, MAE ≈ ₹42,000 (on synthetic data — retrain
  on real data to get real-world metrics).

## ▶️ Run Locally

```bash
# 1. Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Already done, but if you want to regenerate) build the dataset and model
python generate_dataset.py
python train_model.py

# 4. Launch the app
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

## ☁️ Deploy on Streamlit Community Cloud (free)

1. Create a new **public GitHub repository** and push this entire folder to it
   (including `car_data.csv` and `car_price_model.pkl` — don't `.gitignore` them).
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. Click **"New app"**, choose your repo and branch, and set:
   - **Main file path**: `app.py`
4. Click **Deploy**. Streamlit Cloud will install `requirements.txt`
   automatically and give you a public URL like
   `https://your-app-name.streamlit.app`.

That's it — no server management needed.

### Alternative deployment options
- **Hugging Face Spaces** (choose the "Streamlit" SDK when creating a Space).
- **Render / Railway**: use a `Procfile` with
  `web: streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

## 🔧 Retraining / Extending Ideas
- Try `GradientBoostingRegressor` or `XGBoost` for potentially better accuracy.
- Add hyperparameter tuning with `GridSearchCV` or `Optuna`.
- Add SHAP-based feature importance/explainability to the app.
- Add a "compare multiple cars" mode.
- Log user predictions to a CSV/DB to build a feedback loop.
