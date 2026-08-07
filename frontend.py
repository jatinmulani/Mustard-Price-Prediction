import streamlit as st
import pandas as pd
import requests
from datetime import date

# ---------------- CONFIG ---------------- #

API_URL = "http://mustard-backend:8000/predict"

st.set_page_config(
    page_title="Mustard Price Predictor",
    page_icon="🌾",
    layout="centered"
)

# ---------------- LOAD DATA ---------------- #

df = pd.read_csv("data/data.csv")

# ---------------- TITLE ---------------- #

st.title("🌾 Mustard Price Predictor")
st.caption("Select the details below to predict the mustard market price.")

st.divider()

# ---------------- FORM ---------------- #

with st.form("predict_form"):

    col1, col2 = st.columns(2)

    # ---------- LEFT ---------- #

    with col1:

        state = st.selectbox(
            "State",
            sorted(df["state"].dropna().unique())
        )

        district = st.selectbox(
            "District",
            sorted(
                df[df["state"] == state]["district"].dropna().unique()
            )
        )

        market = st.selectbox(
            "Market",
            sorted(
                df[
                    (df["state"] == state) &
                    (df["district"] == district)
                ]["market"].dropna().unique()
            )
        )

        min_price = st.number_input(
            "Minimum Price",
            min_value=0.0,
            step=1.0
        )

        max_price = st.number_input(
            "Maximum Price",
            min_value=0.0,
            step=1.0
        )

    # ---------- RIGHT ---------- #

    with col2:

        commodity_group = st.selectbox(
            "Commodity Group",
            sorted(df["commodity_group"].dropna().unique())
        )

        commodity = st.selectbox(
            "Commodity",
            sorted(
                df[
                    df["commodity_group"] == commodity_group
                ]["commodity"].dropna().unique()
            )
        )

        variety = st.selectbox(
            "Variety",
            sorted(
                df[
                    (df["commodity_group"] == commodity_group) &
                    (df["commodity"] == commodity)
                ]["variety"].dropna().unique()
            )
        )

        price_unit = st.selectbox(
            "Price Unit",
            sorted(df["price_unit"].dropna().unique())
        )

        quality_grade = st.selectbox(
            "Quality Grade",
            sorted(df["quality_grade"].dropna().unique())
        )

    price_date = st.date_input(
        "Price Date",
        value=date.today()
    )

    submitted = st.form_submit_button(
        "Predict Price",
        use_container_width=True
    )

# ---------------- PREDICTION ---------------- #

if submitted:

    payload = {
        "state": state,
        "district": district,
        "market": market,
        "commodity_group": commodity_group,
        "commodity": commodity,
        "variety": variety,
        "min_price": float(min_price),
        "max_price": float(max_price),
        "price_unit": price_unit,
        "price_date": str(price_date),
        "quality_grade": quality_grade
    }

    with st.spinner("Predicting Price..."):

        try:

            response = requests.post(
                API_URL,
                json=payload,
                timeout=20
            )

            response.raise_for_status()

            result = response.json()

            prediction = result["prediction"]

            if isinstance(prediction, list):
                prediction = prediction[0]

            st.success("Prediction Successful ✅")

            st.metric(
                label="Predicted Mustard Price",
                value=f"₹ {prediction:,.2f}"
            )

        except requests.exceptions.ConnectionError:
            st.error("❌ Could not connect to FastAPI server.")

        except requests.exceptions.HTTPError as e:
            st.error(f"Server Error: {e.response.text}")

        except Exception as e:
            st.error(str(e))

st.divider()

st.caption("🚀 Powered by FastAPI + MLflow + Streamlit")
st.caption("📂 Data Source: [Agmarknet](https://agmarknet.gov.in/)")
st.caption("Developed by Jatin Mulani")