import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ML Prediction App")

# Sidebar navigation
page = st.sidebar.selectbox("Choose Task", ["Income Prediction (Adult Census)", "Housing Price Prediction (California)"])

# 1. Adult Census Income Prediction
if page == "Income Prediction (Adult Census)":
    st.title(" Employee Income Prediction")
    st.write("Predict whether an individual earns more than **$50,000/year** based on census demographic features.")

    # Load model
    model = joblib.load("models/income/final_pipeline.joblib")

    st.subheader("Enter Applicant Details:")
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 17, 90, 35)
        workclass = st.selectbox(
            "Workclass",
            ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov", "State-gov", "Without-pay", "Never-worked", "Unknown"]
        )
        education_num = st.slider(
            "Education Level (Years)", 
            1, 16, 10,
            help="9: High School, 10: Some College, 13: Bachelors, 14: Masters, 16: Doctorate"
        )
        marital_status = st.selectbox(
            "Marital Status",
            ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"]
        )
        occupation = st.selectbox(
            "Occupation",
            ["Exec-managerial", "Prof-specialty", "Tech-support", "Sales", "Adm-clerical", "Craft-repair", "Other-service", "Handlers-cleaners", "Machine-op-inspct", "Farming-fishing", "Transport-moving", "Protective-serv", "Priv-house-serv", "Armed-Forces", "Unknown"]
        )
        relationship = st.selectbox(
            "Relationship",
            ["Husband", "Wife", "Not-in-family", "Own-child", "Unmarried", "Other-relative"]
        )

    with col2:
        race = st.selectbox(
            "Race",
            ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]
        )
        sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
        hours_per_week = st.slider("Hours per Week", 1, 99, 40)
        capital_gain = st.number_input("Capital Gain ($)", value=0, min_value=0)
        capital_loss = st.number_input("Capital Loss ($)", value=0, min_value=0)
        native_country = st.selectbox(
            "Native Country",
            ["United-States", "Mexico", "Philippines", "Germany", "Canada", "India", "England", "Other"]
        )

    if st.button("Predict Income", type="primary"):
        input_data = pd.DataFrame([{
            "age": age,
            "workclass": workclass,
            "education_num": education_num,
            "marital_status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "sex": sex,
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "hours_per_week": hours_per_week,
            "native_country": native_country
        }])

        prob = float(model.predict_proba(input_data)[0][1])

        st.write("---")
        st.subheader("Prediction Result:")
        if prob >= 0.5:
            st.success(f" **High Income (> $50,000 / year)** — Probability: **{prob * 100:.1f}%**")
        else:
            st.info(f" **Standard Income (<= $50,000 / year)** — Probability: **{(1 - prob) * 100:.1f}%**")

# 2. California Housing Price Prediction

else:
    st.title(" California Housing Price Prediction")
    st.write("Predict median house values for California districts based on housing and demographic metrics.")

    housing_model = joblib.load("models/housing/best_regressor.joblib")

    st.subheader("Enter District Information:")
    col1, col2 = st.columns(2)

    with col1:
        medinc = st.slider("Median Income (in $10k)", 0.5, 15.0, 3.8, 0.1)
        house_age = st.slider("House Age (years)", 1.0, 52.0, 28.0)
        ave_rooms = st.slider("Average Rooms", 1.0, 12.0, 5.4, 0.1)
        ave_bedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.0, 0.1)

    with col2:
        population = st.number_input("District Population", value=1425.0, min_value=100.0)
        ave_occup = st.slider("Average Household Occupants", 1.0, 8.0, 3.0, 0.1)
        latitude = st.number_input("Latitude", value=34.2)
        longitude = st.number_input("Longitude", value=-118.3)

    if st.button("Estimate House Price", type="primary"):
        h_input = pd.DataFrame([{
            "MedInc": medinc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude
        }])

        pred_price = float(housing_model.predict(h_input)[0]) * 100000.0

        st.write("---")
        st.subheader("Valuation Result:")
        st.success(f"Estimated Median House Price: **${pred_price:,.0f}**")
