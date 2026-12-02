import streamlit as st
import pandas as pd
import pickle


with open('churn_prediction_model.pkl', 'rb') as file:
    model = pickle.load(file)


with open('selected_features.pkl', 'rb') as file:
    selected_features = pickle.load(file)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Telecom Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer is likely to leave "
    "the service using a Machine Learning model."
)

st.divider()

st.subheader("Customer Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=8684.8,
            value=1000.0
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check"
            ]
        )

        cltv = st.number_input(
            "Customer Lifetime Value (CLTV)",
            min_value=2003,
            max_value=6500,
            value=4000
        )

    with col2:
        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            ["Yes", "No"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    submitted = st.form_submit_button("Predict Churn")

if submitted:

    customer_data = {
        'Tenure Months': tenure,
        'Dependents': 1 if dependents == "Yes" else 0,
        'Total Charges': total_charges,
        'Internet Service': internet_service,
        'Contract': contract,
        'Payment Method': payment_method,
        'Partner': 1 if partner == "Yes" else 0,
        'Senior Citizen': 1 if senior_citizen == "Yes" else 0,
        'Paperless Billing': 1 if paperless_billing == "Yes" else 0,
        'Phone Service': 1 if phone_service == "Yes" else 0,
        'Multiple Lines': multiple_lines,
        'Online Security': online_security,
        'Online Backup': online_backup,
        'Tech Support': tech_support,
        'Streaming TV': streaming_tv,
        'Streaming Movies': streaming_movies,
        'CLTV': cltv
    }

    encoded_data = {}

    for feature in selected_features:

        if feature in customer_data:
            encoded_data[feature] = customer_data[feature]

        else:
            original_column, category = feature.split('_', 1)

            encoded_data[feature] = int(
                customer_data[original_column] == category
            )

    input_df = pd.DataFrame([encoded_data])

    input_df = input_df.reindex(
        columns=selected_features,
        fill_value=0
    )

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][
        list(model.classes_).index(1)
    ]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to churn.")
    else:
        st.success("✅ Customer is likely to stay.")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )