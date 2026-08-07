from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import mlflow.pyfunc
import traceback

app = FastAPI()

model = mlflow.pyfunc.load_model(
    "mlruns/1/models/m-3088351e652c4f8a9d95ded345c89a5e/artifacts"
)

class Mustard(BaseModel):
    state: str
    district: str
    market: str
    commodity_group: str
    commodity: str
    variety: str
    min_price: float
    max_price: float
    price_unit: str
    price_date: str
    quality_grade: str


@app.post("/predict")
def predict(data: Mustard):
    try:
        print("=" * 50)
        print("1. Request received")

        data_dict = data.model_dump()

        print("Incoming Data:")
        print(data_dict)

        df = pd.DataFrame([data_dict])

        print("\nDataFrame:")
        print(df)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData Types:")
        print(df.dtypes)

        print("\n2. Calling model.predict()")

        prediction = model.predict(df)

        print("3. Prediction completed")
        print(prediction)

        return {
            "prediction": prediction.tolist()
        }

    except Exception as e:
        print("\nERROR OCCURRED")
        traceback.print_exc()

        return {
            "error": str(e)
        }
