import os

import joblib
import streamlit as st

from model_features import FEATURE_NAMES


FEATURE_DETAILS = {
    "MedInc": ("Median income", 8.3252, 0.1, "%.4f", "Median income in tens of thousands of USD."),
    "HouseAge": ("Median house age", 41.0, 1.0, "%.0f", "Median house age in years."),
    "AveRooms": ("Average rooms", 6.9841, 0.1, "%.4f", "Average rooms per household."),
    "AveBedrms": ("Average bedrooms", 1.0238, 0.1, "%.4f", "Average bedrooms per household."),
    "Population": ("Population", 322.0, 1.0, "%.0f", "Population of the census block group."),
    "AveOccup": ("Average occupancy", 2.5556, 0.1, "%.4f", "Average household members per household."),
    "Latitude": ("Latitude", 37.88, 0.01, "%.4f", "California location latitude."),
    "Longitude": ("Longitude", -122.23, 0.01, "%.4f", "California location longitude."),
}

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "model.joblib"),
)


@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


st.set_page_config(page_title="California House Price Predictor", page_icon="🏠")
st.title("California House Price Predictor")
st.caption("Version 1.0.0")
st.write(
    "Estimate the median house value for a California census block using housing "
    "and location details."
)

with st.form("housing_features"):
    columns = st.columns(2)
    feature_values = {}

    for index, name in enumerate(FEATURE_NAMES):
        label, default, step, number_format, help_text = FEATURE_DETAILS[name]
        with columns[index % 2]:
            feature_values[name] = st.number_input(
                label,
                value=default,
                step=step,
                format=number_format,
                help=help_text,
            )

    submitted = st.form_submit_button("Predict house price", type="primary")

if submitted:
    try:
        artifact = load_model(MODEL_PATH)
    except FileNotFoundError:
        st.error("Model file not found. Run `python train_model.py` first.")
    else:
        if artifact["feature_names"] != list(FEATURE_NAMES):
            st.error("The trained model's feature schema does not match this app.")
        else:
            values = [feature_values[name] for name in FEATURE_NAMES]
            prediction = artifact["model"].predict([values])[0]
            price_usd = float(prediction) * artifact["target_scale"]
            st.metric("Estimated median house price", "${:,.2f}".format(price_usd))

st.caption(
    "This model estimates a census-block median value; it is not an appraisal "
    "of an individual home."
)
