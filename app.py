
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load trained model
model = joblib.load("models/churniq_model.pkl")

# Load dataset
df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

# Sidebar
st.sidebar.title("ChurnIQ")
st.sidebar.caption("Customer Churn Intelligence")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Customer Prediction", "Model Performance"]
)

# Main heading
st.title("ChurnIQ")
st.caption("Customer Churn Prediction & Retention Analytics")

if page == "Overview":

    st.subheader("Business Overview")

    total_customers = len(df)
    churned_customers = (df["Churn"] == "Yes").sum()
    churn_rate = churned_customers / total_customers * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_customers:,}")
    col3.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.subheader("Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    st.bar_chart(churn_counts)

    st.subheader("Churn by Contract Type")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    st.bar_chart(contract_churn)


elif page == "Customer Prediction":

    st.subheader("Customer Churn Prediction")
    st.write("Enter customer details to predict churn risk.")

    with st.form("customer_prediction_form"):

        st.markdown("### Customer Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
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

            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=150.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk",
            use_container_width=True
        )

    if submitted:

        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        prediction = model.predict(customer_data)[0]

        probabilities = model.predict_proba(customer_data)[0]

        yes_index = list(model.classes_).index("Yes")

        churn_probability = probabilities[yes_index] * 100

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Churn Probability",
            f"{churn_probability:.2f}%"
        )

        st.progress(float(churn_probability / 100))

        if prediction == "Yes":
            st.error("Customer is classified as Churn Risk.")
        else:
            st.success("Customer is classified as Not Churn Risk.")






elif page == "Model Performance":

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix
    )

    st.title("Model Performance")
    st.caption("Metrics calculated from trained models and held-out test data")

    # Load actual evaluation artifacts
    artifacts = joblib.load(
        "reports/model_evaluation.pkl"
    )

    trained_models = artifacts["models"]
    X_eval = artifacts["X_test"]
    y_eval = artifacts["y_test"]

    # Calculate metrics dynamically
    results = []

    predictions = {}

    for name, trained_model in trained_models.items():

        predicted = trained_model.predict(X_eval)

        predictions[name] = predicted

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(
                y_eval, predicted
            ),
            "Precision": precision_score(
                y_eval, predicted,
                pos_label="Yes",
                zero_division=0
            ),
            "Recall": recall_score(
                y_eval, predicted,
                pos_label="Yes",
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_eval, predicted,
                pos_label="Yes",
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    st.subheader("Model Comparison")

    st.dataframe(
        results_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Selected model
    selected_name = "Balanced Logistic Regression"

    selected_metrics = results_df[
        results_df["Model"] == selected_name
    ].iloc[0]

    st.subheader("Selected Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{selected_metrics['Accuracy']:.2%}"
    )

    col2.metric(
        "Churn Recall",
        f"{selected_metrics['Recall']:.2%}"
    )

    col3.metric(
        "Churn F1 Score",
        f"{selected_metrics['F1 Score']:.2%}"
    )

    st.subheader("Performance Comparison Chart")

    chart_data = results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ]

    st.bar_chart(
        chart_data,
        stack=False
    )

    # Dynamic confusion matrix
    st.subheader("Confusion Matrix")

    selected_predictions = predictions[selected_name]

    cm = confusion_matrix(
        y_eval,
        selected_predictions,
        labels=["No", "Yes"]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.caption(
        "All evaluation metrics are calculated dynamically "
        "using the saved trained models and held-out test dataset."
    )
