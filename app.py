# ============================================================
# HOUSE PRICE PREDICTION WEBSITE
# Built with Streamlit
# ============================================================

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/best_house_price_model.pkl")
DATA_PATH = Path("data/kc_house_data.csv")

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


package = load_model()
data = load_data()

st.sidebar.title("🏠 House Predictor")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Model Performance", "Dataset Analysis"]
)

if package is None:
    st.title("🏠 House Price Prediction")
    st.error("Trained model not found.")
    st.write("First run `python train_model.py` in the VS Code terminal.")
    st.stop()

if data is None:
    st.error("Dataset not found. Put kc_house_data.csv inside the data folder.")
    st.stop()

model = package["model"]
metrics = package["metrics"]
cv_results = package["cv_results"]
best_name = package["best_model_name"]

st.sidebar.success(f"Selected model: {best_name}")

if page == "Home":
    st.title("🏠 House Price Prediction")
    st.write("Enter property details to estimate its market price.")
    st.caption("This demonstration uses the King County house-sales dataset. Prices are in US dollars.")

    with st.form("prediction_form"):
        left, right = st.columns(2)

        with left:
            bedrooms = st.number_input("Bedrooms", 0, 20, 3)
            bathrooms = st.number_input("Bathrooms", 0.0, 10.0, 2.0, step=0.5)
            sqft_living = st.number_input("Living area (sq ft)", 100, 20000, 1800)
            sqft_lot = st.number_input("Lot size (sq ft)", 100, 1000000, 5000)

        with right:
            floors = st.number_input("Floors", 1.0, 4.0, 1.0, step=0.5)
            view = st.selectbox("View quality", [0, 1, 2, 3, 4])
            condition = st.selectbox("House condition", [1, 2, 3, 4, 5], index=2)
            yr_built = st.number_input("Year built", 1800, 2026, 2000)

        zipcode_options = sorted(
            data["zipcode"].dropna().apply(lambda x: str(int(float(x)))).unique().tolist()
        )
        zipcode = st.selectbox("Property zipcode", zipcode_options)
        waterfront = st.selectbox(
            "Waterfront property",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No"
        )

        submitted = st.form_submit_button(
            "Predict House Price",
            use_container_width=True
        )

    if submitted:
        input_data = pd.DataFrame([{
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "view": view,
            "condition": condition,
            "yr_built": yr_built,
            "zipcode": str(int(zipcode)),
            "waterfront": str(int(waterfront))
        }])

        try:
            predicted_log_price = model.predict(input_data)[0]
            predicted_price = max(0, float(np.expm1(predicted_log_price)))

            st.divider()
            st.success("Prediction completed!")
            st.metric("Estimated house price", f"${predicted_price:,.0f}")
            st.caption("This is a machine-learning estimate, not a professional valuation.")
            with st.expander("View submitted property details"):
                st.dataframe(input_data, use_container_width=True, hide_index=True)
        except Exception as error:
            st.error(f"Prediction error: {error}")

elif page == "Model Performance":
    st.title("📊 Model Performance")
    st.write("The metrics below are calculated on the held-out test set.")

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"${metrics['MAE']:,.0f}")
    c2.metric("RMSE", f"${metrics['RMSE']:,.0f}")
    c3.metric("R² score", f"{metrics['R2']:.4f}")

    st.subheader("5-fold cross-validation comparison")
    comparison = pd.DataFrame({
        "Model": list(cv_results.keys()),
        "CV RMSE (log price)": list(cv_results.values())
    }).sort_values("CV RMSE (log price)")

    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.bar_chart(comparison.set_index("Model"))
    st.info(f"Selected model: {best_name}. Lower cross-validation RMSE is better.")

elif page == "Dataset Analysis":
    st.title("📁 Dataset Analysis")

    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(data):,}")
    c2.metric("Columns", len(data.columns))
    c3.metric("Missing values", int(data.isna().sum().sum()))

    st.subheader("Dataset preview")
    st.dataframe(data.head(20), use_container_width=True)

    st.subheader("House price distribution")
    if "price" in data.columns:
        price_data = data["price"].dropna()
        histogram = pd.DataFrame({
            "Price range": pd.cut(price_data, bins=20).astype(str)
        })
        st.bar_chart(histogram["Price range"].value_counts().sort_index())

    st.subheader("Living area vs price")
    if {"sqft_living", "price"}.issubset(data.columns):
        chart_data = data[["sqft_living", "price"]].dropna()
        if len(chart_data) > 1000:
            chart_data = chart_data.sample(1000, random_state=42)
        st.scatter_chart(chart_data, x="sqft_living", y="price")

    st.subheader("Descriptive statistics")
    st.dataframe(data.describe(), use_container_width=True)

st.divider()
st.caption("House Price Prediction | Python • Scikit-learn • Streamlit")
