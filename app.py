import streamlit as st
import pandas as pd
import pickle


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.write(
    "Enter customer details below to predict whether the customer "
    "is likely to churn."
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():
    return pd.read_csv("first_telc.csv")


@st.cache_resource
def load_model():
    with open("churn_model.sav", "rb") as file:
        return pickle.load(file)


df_1 = load_data()
model = load_model()


# =========================================================
# CLEAN ORIGINAL DATA
# =========================================================

# Convert numerical columns safely
df_1["MonthlyCharges"] = pd.to_numeric(
    df_1["MonthlyCharges"],
    errors="coerce"
)

df_1["TotalCharges"] = pd.to_numeric(
    df_1["TotalCharges"],
    errors="coerce"
)

# Fill missing values
df_1["MonthlyCharges"] = df_1["MonthlyCharges"].fillna(0)
df_1["TotalCharges"] = df_1["TotalCharges"].fillna(0)


# =========================================================
# FORM
# =========================================================

with st.form("churn_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    # =====================================================
    # COLUMN 1
    # =====================================================

    with col1:

        SeniorCitizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        MonthlyCharges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=50.0,
            step=0.1
        )

        TotalCharges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=1000.0,
            step=0.1
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        Partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        Dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        PhoneService = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

    # =====================================================
    # COLUMN 2
    # =====================================================

    with col2:

        MultipleLines = st.selectbox(
            "Multiple Lines",
            [
                "Yes",
                "No",
                "No phone service"
            ]
        )

        InternetService = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )

        OnlineSecurity = st.selectbox(
            "Online Security",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        OnlineBackup = st.selectbox(
            "Online Backup",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        DeviceProtection = st.selectbox(
            "Device Protection",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        TechSupport = st.selectbox(
            "Tech Support",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

    # =====================================================
    # COLUMN 3
    # =====================================================

    with col3:

        StreamingTV = st.selectbox(
            "Streaming TV",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        StreamingMovies = st.selectbox(
            "Streaming Movies",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        Contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        PaperlessBilling = st.selectbox(
            "Paperless Billing",
            [
                "Yes",
                "No"
            ]
        )

        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12,
            step=1
        )

    # =====================================================
    # SUBMIT
    # =====================================================

    submitted = st.form_submit_button(
        "🔮 Predict Churn",
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

if submitted:

    # =====================================================
    # CREATE NEW CUSTOMER DATAFRAME
    # =====================================================

    data = [[
        SeniorCitizen,
        MonthlyCharges,
        TotalCharges,
        gender,
        Partner,
        Dependents,
        PhoneService,
        MultipleLines,
        InternetService,
        OnlineSecurity,
        OnlineBackup,
        DeviceProtection,
        TechSupport,
        StreamingTV,
        StreamingMovies,
        Contract,
        PaperlessBilling,
        PaymentMethod,
        tenure
    ]]

    new_df = pd.DataFrame(
        data,
        columns=[
            "SeniorCitizen",
            "MonthlyCharges",
            "TotalCharges",
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
            "tenure"
        ]
    )


    # =====================================================
    # COMBINE ORIGINAL DATA + NEW CUSTOMER
    # =====================================================

    df_2 = pd.concat(
        [df_1, new_df],
        ignore_index=True
    )


    # =====================================================
    # CLEAN NUMERICAL COLUMNS AGAIN
    # =====================================================

    df_2["MonthlyCharges"] = pd.to_numeric(
        df_2["MonthlyCharges"],
        errors="coerce"
    )

    df_2["TotalCharges"] = pd.to_numeric(
        df_2["TotalCharges"],
        errors="coerce"
    )

    df_2["MonthlyCharges"] = (
        df_2["MonthlyCharges"].fillna(0)
    )

    df_2["TotalCharges"] = (
        df_2["TotalCharges"].fillna(0)
    )


    # =====================================================
    # TENURE GROUP
    # =====================================================

    labels = [
        "{0} - {1}".format(i, i + 11)
        for i in range(1, 72, 12)
    ]

    df_2["tenure_group"] = pd.cut(
        df_2["tenure"].astype(int),
        range(1, 80, 12),
        right=False,
        labels=labels
    )


    # =====================================================
    # DROP TENURE
    # =====================================================

    df_2.drop(
        columns=["tenure"],
        inplace=True
    )


    # =====================================================
    # CATEGORICAL FEATURES
    # =====================================================

    categorical_columns = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "tenure_group"
    ]


    # =====================================================
    # ONE HOT ENCODING
    # =====================================================

    new_df_dummies = pd.get_dummies(
        df_2[categorical_columns]
    )


    # =====================================================
    # ADD NUMERICAL FEATURES
    # =====================================================

    new_df_dummies["MonthlyCharges"] = (
        df_2["MonthlyCharges"]
    )

    new_df_dummies["TotalCharges"] = (
        df_2["TotalCharges"]
    )


    # =====================================================
    # MATCH MODEL FEATURES
    # =====================================================

    try:

        expected_columns = model.feature_names_in_

    except AttributeError:

        st.error(
            "The saved model does not contain feature_names_in_. "
            "Please retrain/save the model with the same preprocessing."
        )

        st.stop()


    # =====================================================
    # ADD MISSING COLUMNS
    # =====================================================

    for col in expected_columns:

        if col not in new_df_dummies.columns:

            new_df_dummies[col] = 0


    # =====================================================
    # REMOVE EXTRA COLUMNS
    # AND KEEP EXACT MODEL ORDER
    # =====================================================

    new_df_dummies = new_df_dummies[
        expected_columns
    ]


    # =====================================================
    # GET ONLY NEW CUSTOMER
    # =====================================================

    new_customer = new_df_dummies.tail(1)


    # =====================================================
    # MODEL PREDICTION
    # =====================================================

    try:

        prediction = model.predict(
            new_customer
        )

        probability = model.predict_proba(
            new_customer
        )

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )

        st.stop()


    # =====================================================
    # RESULT
    # =====================================================

    prediction = int(prediction[0])

    churn_probability = (
        probability[0][1] * 100
    )

    continue_probability = (
        probability[0][0] * 100
    )


    # =====================================================
    # DISPLAY RESULT
    # =====================================================

    st.divider()

    st.subheader("Prediction Result")


    if prediction == 1:

        st.error(
            "⚠️ This customer is likely to churn!"
        )

    else:

        st.success(
            "✅ This customer is likely to continue!"
        )


    # =====================================================
    # PROBABILITIES
    # =====================================================

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Churn Probability",
            f"{churn_probability:.2f}%"
        )

    with col2:

        st.metric(
            "Continue Probability",
            f"{continue_probability:.2f}%"
        )
    # =====================================================
    # CHURN RISK BAR
    # =====================================================

    st.write("### Churn Risk")

    st.progress(
        min(int(churn_probability), 100)
    )


    # =====================================================
    # CHURN REASONS
    # =====================================================

    churn_reasons = []

    if Contract == "Month-to-month":
        churn_reasons.append(
            "Month-to-month contract"
        )

    if MonthlyCharges >= 70:
        churn_reasons.append(
            "High monthly charges"
        )

    if tenure <= 12:
        churn_reasons.append(
            "Short customer tenure"
        )

    if InternetService == "Fiber optic":
        churn_reasons.append(
            "Fiber optic internet service"
        )

    if OnlineSecurity == "No":
        churn_reasons.append(
            "No online security"
        )

    if OnlineBackup == "No":
        churn_reasons.append(
            "No online backup"
        )

    if DeviceProtection == "No":
        churn_reasons.append(
            "No device protection"
        )

    if TechSupport == "No":
        churn_reasons.append(
            "No technical support"
        )

    if PaymentMethod == "Electronic check":
        churn_reasons.append(
            "Electronic check payment method"
        )

    if PaperlessBilling == "Yes":
        churn_reasons.append(
            "Paperless billing"
        )

    if Partner == "No":
        churn_reasons.append(
            "No partner"
        )

    if Dependents == "No":
        churn_reasons.append(
            "No dependents"
        )

    # =====================================================
    # CHURN REASONS
    # =====================================================

    churn_reasons = []

    if Contract == "Month-to-month":
        churn_reasons.append("Month-to-month contract")

    if MonthlyCharges >= 70:
        churn_reasons.append("High monthly charges")

    if tenure <= 12:
        churn_reasons.append("Short customer tenure")

    if InternetService == "Fiber optic":
        churn_reasons.append("Fiber optic internet service")

    if OnlineSecurity == "No":
        churn_reasons.append("No online security")

    if OnlineBackup == "No":
        churn_reasons.append("No online backup")

    if DeviceProtection == "No":
        churn_reasons.append("No device protection")

    if TechSupport == "No":
        churn_reasons.append("No technical support")

    if PaymentMethod == "Electronic check":
        churn_reasons.append("Electronic check payment method")

    if PaperlessBilling == "Yes":
        churn_reasons.append("Paperless billing")

    # =====================================================
    # DISPLAY REASONS
    # =====================================================

    if prediction == 1:

        st.write("### 🔍 Possible Reasons for Churn")

        if churn_reasons:
            for reason in churn_reasons:
                st.warning(f"• {reason}")
        else:
            st.info("No obvious risk factors were identified.")

    else:

        st.write("### 💚 Positive Customer Factors")

        positive_factors = []

        if Contract in ["One year", "Two year"]:
            positive_factors.append(
                f"{Contract} contract"
            )

        if tenure >= 24:
            positive_factors.append(
                "Long customer tenure"
            )

        if MonthlyCharges < 70:
            positive_factors.append(
                "Relatively low monthly charges"
            )

        if OnlineSecurity == "Yes":
            positive_factors.append(
                "Online security enabled"
            )

        if TechSupport == "Yes":
            positive_factors.append(
                "Technical support enabled"
            )

        if positive_factors:
            for factor in positive_factors:
                st.success(f"• {factor}")
        else:
            st.info("No major positive factors identified.")

    # =====================================================
    # CUSTOMER DETAILS
    # =====================================================

    st.write("### Customer Details")

    customer_details = pd.DataFrame({

        "Feature": [
            "Senior Citizen",
            "Monthly Charges",
            "Total Charges",
            "Gender",
            "Partner",
            "Dependents",
            "Phone Service",
            "Multiple Lines",
            "Internet Service",
            "Online Security",
            "Online Backup",
            "Device Protection",
            "Tech Support",
            "Streaming TV",
            "Streaming Movies",
            "Contract",
            "Paperless Billing",
            "Payment Method",
            "Tenure"
        ],

        "Value": [
            SeniorCitizen,
            MonthlyCharges,
            TotalCharges,
            gender,
            Partner,
            Dependents,
            PhoneService,
            MultipleLines,
            InternetService,
            OnlineSecurity,
            OnlineBackup,
            DeviceProtection,
            TechSupport,
            StreamingTV,
            StreamingMovies,
            Contract,
            PaperlessBilling,
            PaymentMethod,
            tenure
        ]
    })

    st.dataframe(
        customer_details,
        use_container_width=True,
        hide_index=True
    )