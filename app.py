import streamlit as st
import pandas as pd
import numpy as np
import os
from train_model import train, load_model, load_data, _feature_target
import plotly.express as px




st.set_page_config(page_title="House Price Model", layout="wide")

st.title("House Price Model — Training & Prediction UI")

with st.sidebar:
    st.header("Controls")
    st.subheader("Dataset")
    uploaded_file = st.file_uploader("Upload CSV dataset (kc_house_data.csv)", type=["csv"])
    if uploaded_file is not None:
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        os.makedirs(data_dir, exist_ok=True)
        save_path = os.path.join(data_dir, "kc_house_data.csv")
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Saved uploaded dataset to {save_path}")
        # clear cached data so app reloads
        try:
            st.cache_data.clear()
        except Exception:
            pass
        st.experimental_rerun()

    if st.button("Train model now"):
        with st.spinner("Training model — this can take a minute..."):
            out = train(save=True)
            # persist training output for plotting
            st.session_state["train_result"] = out
        st.success("Training complete")
        st.json(out["metrics"])

    st.markdown("---")
    st.write("Model file saved to `/models/house_price_pipeline.joblib`")


@st.cache_data
def get_data():
    return load_data()


df = get_data()

st.subheader("Dataset sample")
st.dataframe(df.head(10))

st.subheader("Quick Metrics (from saved model)")
model_path = os.path.join(os.path.dirname(__file__), "models", "house_price_pipeline.joblib")
if os.path.exists(model_path):
    saved = load_model(model_path)
    st.json(saved.get("metrics", {}))
else:
    st.info("No saved model found. Click 'Train model now' in the sidebar to train and save a model.")


st.subheader("Model Diagnostics")
train_result = st.session_state.get("train_result") if "train_result" in st.session_state else None
if train_result is not None:
    metrics = train_result["metrics"]
    st.write("Metrics from last training run:")
    cols = st.columns(3)
    cols[0].metric("R2", f"{metrics['r2']:.3f}")
    cols[1].metric("RMSE", f"{metrics['rmse']:.2f}")
    cols[2].metric("MAE", f"{metrics['mae']:.2f}")

    X_test = train_result["X_test"]
    y_test = train_result["y_test"]
    preds = train_result["preds"]

    sample_n = min(2000, len(y_test))
    sample_idx = np.random.choice(len(y_test), sample_n, replace=False)
    y_s = y_test.iloc[sample_idx]
    p_s = preds[sample_idx]

    fig1 = px.scatter(x=y_s, y=p_s, labels={"x": "Actual", "y": "Predicted"}, title="Actual vs Predicted (test)")
    st.plotly_chart(fig1, use_container_width=True)

    residuals = y_test.values - preds
    fig2 = px.histogram(residuals, nbins=50, title="Residuals (test)")
    st.plotly_chart(fig2, use_container_width=True)

    feat_imp = train_result.get("feature_importances") or {}
    if feat_imp:
        fi = pd.DataFrame(sorted(feat_imp.items(), key=lambda x: x[1], reverse=True), columns=["feature", "importance"])
        fig3 = px.bar(fi, x="feature", y="importance", title="Feature Importances")
        st.plotly_chart(fig3, use_container_width=True)
else:
    # try to show diagnostics from saved model by predicting on full dataset
    if os.path.exists(model_path):
        saved = load_model(model_path)
        pipeline = saved["pipeline"]
        metrics = saved.get("metrics", {})
        st.write("Metrics (from saved model):")
        cols = st.columns(3)
        cols[0].metric("R2", f"{metrics.get('r2', 0):.3f}")
        cols[1].metric("RMSE", f"{metrics.get('rmse', 0):.2f}")
        cols[2].metric("MAE", f"{metrics.get('mae', 0):.2f}")

        X, y = _feature_target(df)
        preds = pipeline.predict(X)

        sample_n = min(2000, len(y))
        sample_idx = np.random.choice(len(y), sample_n, replace=False)
        y_s = y.iloc[sample_idx]
        p_s = preds[sample_idx]

        fig1 = px.scatter(x=y_s, y=p_s, labels={"x": "Actual", "y": "Predicted"}, title="Actual vs Predicted (all data)")
        st.plotly_chart(fig1, use_container_width=True)

        residuals = y.values - preds
        fig2 = px.histogram(residuals, nbins=50, title="Residuals (all data)")
        st.plotly_chart(fig2, use_container_width=True)

        feat_imp = saved.get("feature_importances", {})
        if feat_imp:
            fi = pd.DataFrame(sorted(feat_imp.items(), key=lambda x: x[1], reverse=True), columns=["feature", "importance"])
            fig3 = px.bar(fi, x="feature", y="importance", title="Feature Importances")
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No model available to show diagnostics. Train the model to see charts.")


st.subheader("Make a quick prediction")
if os.path.exists(model_path):
    saved = load_model(model_path)
    pipeline = saved["pipeline"]

    cols = st.columns(4)
    with cols[0]:
        bedrooms = st.number_input("bedrooms", min_value=0, value=3)
        bathrooms = st.number_input("bathrooms", min_value=0.0, value=2.0, step=0.25)
        sqft_living = st.number_input("sqft_living", min_value=100, value=1500)
    with cols[1]:
        sqft_lot = st.number_input("sqft_lot", min_value=100, value=5000)
        floors = st.number_input("floors", min_value=1.0, value=1.0, step=0.5)
        sqft_above = st.number_input("sqft_above", min_value=0, value=1000)
    with cols[2]:
        sqft_basement = st.number_input("sqft_basement", min_value=0, value=500)
        yr_built = st.number_input("yr_built", min_value=1800, max_value=2025, value=1990)
        yr_renovated = st.number_input("yr_renovated", min_value=0, value=0)
    with cols[3]:
        lat = st.number_input("lat", value=float(df["lat"].median()))
        long = st.number_input("long", value=float(df["long"].median()))
        grade = st.number_input("grade", min_value=1, max_value=13, value=7)

    if st.button("Predict price"):
        X = pd.DataFrame([{
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "yr_built": yr_built,
            "yr_renovated": yr_renovated,
            "lat": lat,
            "long": long,
            "sqft_living15": sqft_living,  # fallback
            "sqft_lot15": sqft_lot,      # fallback
            "grade": grade,
        }])
        price = pipeline.predict(X)[0]
        st.success(f"Predicted price: ${price:,.0f}")
else:
    st.info("Train the model first to enable predictions")
