import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="EV Range Predictor", layout="centered")

# ---------- load model ----------
model = joblib.load("model/ev_range_model.pkl")
info = joblib.load("model/ev_range_info.pkl")
features = info["features"]
mins = info["min"]
maxs = info["max"]

# ---------- main page ----------
st.title("EV Range Predictor")

tab1, tab2, tab3 = st.tabs(["Predict", "Model details", "About"])

# ----- Tab 1: prediction -----
with tab1:
    st.write("Enter the car's specs below to estimate its range.")

    values = {}
    col1, col2 = st.columns(2)  # two columns so the page isn't too long
    for i, f in enumerate(features):
        low, high = float(mins[f]), float(maxs[f])
        col = col1 if i % 2 == 0 else col2
        values[f] = col.number_input(
            f.replace("_", " "),
            min_value=low,
            max_value=high,
            value=(low + high) / 2,
            help=f"Range in dataset: {low:.0f} to {high:.0f}",
        )

    if st.button("Predict range", type="primary"):
        inputs = pd.DataFrame([values], columns=features)
        prediction = model.predict(inputs)[0]
        st.metric("Estimated range", f"{prediction:.0f} km")
        st.caption("This is an estimate from a simple linear model, not an exact figure.")

# ----- Tab 2: model details -----
with tab2:
    st.subheader("About the model")
    st.write("**Algorithm:** Linear Regression")
    st.write("**Dataset:** EV specifications from ev-database.org")
    st.write("**Test R² score:**  0.978")         
    st.write("**Cross-validation R²:**  0.977")    

    st.subheader("What each feature does")
    try:
        coef_table = pd.DataFrame({
            "Feature": features,
            "Coefficient": model.coef_,
        })
        st.dataframe(coef_table, hide_index=True)
        st.caption("A positive coefficient means a higher value tends to increase the predicted range.")
    except AttributeError:
        st.write("Coefficients are not available for this model.")

    st.subheader("Allowed input ranges")
    ranges = pd.DataFrame({"Min": mins[features], "Max": maxs[features]})
    st.dataframe(ranges)

# ----- Tab 3: about -----
with tab3:
    st.subheader("Project summary")
    st.write(
        "This project predicts the driving range of electric vehicles from their "
        "technical specifications. It uses a linear regression model, trained and "
        "evaluated in Google Colab, and this app was built with Streamlit."
    )

    st.subheader("Limitations")
    st.write(
        "- The dataset is small, so predictions are approximate.\n"
        "- Inputs outside the training range are not allowed.\n"
        "- A linear model cannot capture complex relationships."
    )

    st.subheader("Source code")
    st.write("Built with Python, scikit-learn and Streamlit.")
    st.link_button("View on GitHub", "https://github.com/krutikajadala-bit/EV-Range-Prediction")

    st.subheader("Team")
    col1, col2, _ = st.columns([1, 1, 2], gap="small")

    with col1:
        st.write("Krutika Jadala")
        st.write("Yug Mistry")

    with col2:
        st.write("Chinmay Patel")
        st.write("Yashraj Rajpurohit")
