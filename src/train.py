import os
import sys
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datapreprocessing.preprocessor import Data

# ======================================================
# MLflow Configuration
# ======================================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Mustard Price Prediction")

# ======================================================
# Load Dataset
# ======================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PATH = os.path.join(BASE_DIR, "data", "data.csv")

df = pd.read_csv(PATH)

# Remove duplicate header row if present
df = df[df["state"] != "State"].copy()

# Numeric conversion
numeric_cols = ["min_price", "max_price", "modal_price"]

for col in numeric_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(",", "", regex=False)
    )

    df[col] = pd.to_numeric(df[col], errors="coerce")

df.dropna(subset=numeric_cols, inplace=True)

# ======================================================
# Features & Target
# ======================================================

X = df.drop(
    ["modal_price", "price_unit", "price_date"],
    axis=1
)

y = df["modal_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ======================================================
# Preprocessor
# ======================================================

data = Data()

preprocessor = data.preprocess_data(X_train)

# ======================================================
# Pipeline
# ======================================================

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

# ======================================================
# Training
# ======================================================

with mlflow.start_run(run_name="Linear Regression"):

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    # Parameters
    mlflow.log_param("Model", "LinearRegression")
    mlflow.log_param("Test Size", 0.20)
    mlflow.log_param("Random State", 42)

    # Metrics
    mlflow.log_metric("R2 Score", r2)
    mlflow.log_metric("MSE", mse)
    mlflow.log_metric("RMSE", rmse)

    # Log Pipeline
    mlflow.sklearn.log_model(
    sk_model=pipeline,
    name="LinearRegression",
    registered_model_name="MustardPricePredictionModel",
    serialization_format="cloudpickle")

    print("=" * 50)
    print(f"R2 Score : {r2:.4f}")
    print(f"MSE      : {mse:.2f}")
    print(f"RMSE     : {rmse:.2f}")
    print("=" * 50)

    result = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": y_pred
    })

    print(result.head(10))

    print("\n✅ Pipeline logged successfully to MLflow!")