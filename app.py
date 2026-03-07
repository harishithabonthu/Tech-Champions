import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="ClaimWatch AI", layout="wide")

st.title(" ClaimWatch AI - Insurance Fraud Detection")

# -----------------------------
# Upload Dataset
# -----------------------------

uploaded_file = st.file_uploader("Upload Insurance Dataset (CSV)", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # -----------------------------
    # Data Cleaning
    # -----------------------------

    df = df.dropna()
    

    le = LabelEncoder()

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = le.fit_transform(df[col])

    # -----------------------------
    # Feature / Target
    # -----------------------------

    if "fraud" not in df.columns:
        st.error("Dataset must contain 'fraud' column")
        st.stop()

    X = df.drop("fraud", axis=1)
    y = df["fraud"]

    # -----------------------------
    # Train Model
    # -----------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    st.success(f"Model Accuracy: {acc:.2f}")

    # -----------------------------
    # Prediction UI
    # -----------------------------

    st.subheader("🔍 Check New Claim")

    user_input = {}

    for col in X.columns:
        value = st.number_input(f"Enter {col}", value=0.0)
        user_input[col] = value

    if st.button("Predict Fraud"):

        input_df = pd.DataFrame([user_input])

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0][1]

        if prediction == 1:
            st.error(f"⚠ Fraud Detected (Risk Score: {probability:.2f})")
        else:
            st.success(f"✅ Legitimate Claim (Risk Score: {probability:.2f})")

else:
    st.info("Upload dataset to start model training")
    